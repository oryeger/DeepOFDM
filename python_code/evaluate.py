import os
import glob
import hashlib
import re
from pathlib import Path
import time
from python_code.detectors.escnn.escnn_trainer import ESCNNTrainer
from python_code.detectors.deepsice2e.deepsice2e_trainer import DeepSICe2eTrainer
from python_code.detectors.deeprx.deeprx_trainer import DeepRxTrainer
from python_code.detectors.deepsic.deepsic_trainer import DeepSICTrainer
from python_code.detectors.deepsicmb.deepsicmb_trainer import DeepSICMBTrainer
from python_code.detectors.deepstag.deepstag_trainer import DeepSTAGTrainer
from python_code.detectors.mhsa.mhsa_trainer import MHSATrainer
from python_code.detectors.tdcnn.tdcnn_trainer import TDCNNTrainer
from python_code.detectors.tdfdcnn.tdfdcnn_trainer import TDFDCNNTrainer
from python_code.detectors.jointllr.jointllr_trainer import JointLLRTrainer
from python_code import DEVICE


from typing import List

import torch
from python_code import conf
from python_code.utils.metrics import calculate_ber
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from python_code.utils.probs_utils import relevant_indices
from python_code.utils.probs_utils import skip_indices

from python_code.utils.constants import (TRAIN_PERCENTAGE, GENIE_CFO, DMRS_NUM_PAYLOAD_SYMB,
                                         FFT_size, FIRST_CP, CP, NUM_SYMB_PER_SLOT, NUM_SAMPLES_PER_SLOT)
from python_code.coding.dmrs_pilots import lmmse_equalize_with_H, lmmse_equalize_mmse, genie_ici_noise_var
from python_code.detectors.mici.mici_equalizer import mici_equalize

import pandas as pd

from python_code.channel.channel_dataset import ChannelModelDataset
from scipy.stats import entropy
from scipy.interpolate import interp1d
from scipy.special import expit as _sigmoid

from python_code.detectors.sphere.sphere_decoder import SphereDecoder
from python_code.detectors.sphere.sphere_16qam_evenbits import Sphere16qamEvenbits
from python_code.detectors.sphere.sphere_64qam_0235 import Sphere64qam0235
from python_code.detectors.sphere.sphere_64QAM_0134 import Sphere64qam0134
from python_code.detectors.sphere.sphere_64QAM_1245 import Sphere64qam1245
from python_code.detectors.sphere.cbsd import CBSD64qam, SPHERE_FAST_RADIUS, SPHERE_FAST_KW
from python_code.detectors.sphere.sphere_256qam_fourbits import Sphere256qamFourbits
from python_code.detectors.lmmse.lmmse_equalizer import LmmseEqualize, LmmseDemod, ChannelEstimate, LMMSE_MAXLOG_LLR_SCALE

from datetime import datetime
from scipy.io import savemat
import h5py

import argparse

from python_code.coding.mcs_table import get_mcs

from python_code.coding.ldpc_wrapper import LDPC5GCodec
from python_code.coding.crc_wrapper import CRC5GCodec

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

path = Path(__file__).resolve()
projects_root = path.parents[2]
base_dir = projects_root / "Scratchpad"
base_dir.mkdir(parents=True, exist_ok=True)
pass


import numpy as np


def entropy_with_bin_width(data, bin_width):
    """Estimate entropy using histogram binning with a specified bin width."""
    data = np.clip(data, -50.0, 50.0)  # LLRs beyond ±50 are effectively ±inf
    min_x, max_x = np.min(data), np.max(data)
    bins = np.arange(min_x, max_x + bin_width, bin_width)  # Define bin edges
    hist, _ = np.histogram(data, bins=bins, density=True)  # Compute histogram
    hist = hist[hist > 0]  # Remove zero probabilities
    return entropy(hist, base=2)  # Compute entropy


def crc_fail_mask(decodedwords: np.ndarray, crc_out) -> np.ndarray:
    """Per-row block-error mask (True = block failed).

    An all-zero LDPC decode is a trivial fixed point of belief-propagation
    decoding (it satisfies every parity check with no evidence needed) and its
    CRC field is also all-zero, so CRC(0) == 0 always matches: a genuinely
    undecodable block (e.g. a near-zero-MI UE) can pass CRC purely by
    collapsing to this trivial word, silently reporting BLER=0 while BER is
    ~0.5. The transmitted payload is random data ~150-200+ bits long, so the
    chance it is legitimately all-zero is ~2^-150 or smaller — negligible next
    to any other source of error — so we always count an all-zero decode as a
    block failure regardless of what CRC reports.
    """
    all_zero = ~np.asarray(decodedwords).any(axis=1)
    crc_fail = ~np.asarray(crc_out).reshape(-1).astype(bool)
    return crc_fail | all_zero


def _mi_from_flat(llr_flat: np.ndarray, bit_flat: np.ndarray) -> float:
    """Core MI estimator over flat (LLR, true bit) arrays, dispatched by conf.mi_estimator.

    'histogram' (default): empirical differential-entropy estimate via binned
      histograms (entropy_with_bin_width). Makes no assumption about the LLR
      distribution's shape, but needs enough samples per bin to be stable -
      thin per-slot sample counts make it noisy.
    'gmi': closed-form genie-aided generalized mutual information (Arnold/ten
      Brink soft-decision GMI). A plain sample mean of a smooth function of
      each LLR against its true bit - no histogram/binning, so it stays
      well-behaved even with few samples. Uses this project's logit LLR
      convention L = log(p(b=1)/p(b=0)), L>0 => bit=1 (see syndrome_loss.py):
          s = 2*bit - 1
          I = 1 - mean(log2(1 + exp(-s*L)))
      Unlike the blind calc_gfmi (which only sees |L| and so overestimates MI
      for confidently-wrong LLRs), this uses the true bit and is exact under
      no consistency assumption.
    """
    estimator = getattr(conf, 'mi_estimator', 'histogram')
    if estimator == 'gmi':
        l = np.asarray(llr_flat, dtype=np.float64)
        s = 2.0 * np.asarray(bit_flat, dtype=np.float64) - 1.0
        term = np.logaddexp(0.0, -s * l) / np.log(2.0)
        return float(np.clip(1.0 - np.mean(term), 0.0, 1.0))
    H_y = entropy_with_bin_width(llr_flat, 0.1)
    zero_idx = np.where(bit_flat == 0)[0]
    one_idx = np.where(bit_flat == 1)[0]
    H_y_x_0 = entropy_with_bin_width(llr_flat[zero_idx], 0.1)
    H_y_x_1 = entropy_with_bin_width(llr_flat[one_idx], 0.1)
    H_y_x = 0.5 * H_y_x_0 + 0.5 * H_y_x_1
    return float(max(H_y - H_y_x, 0))


def calc_mi(tx_data: np.ndarray, llrs_mat: np.ndarray, num_bits_data: int, n_users: int, num_res: int,
            user_idx: int = None) -> np.ndarray:
    # When make_64QAM_16QAM_percentage=50, the network outputs num_bits_pilot=6 LLRs/symbol
    # while tx_data is num_bits_data=4 (16-QAM). Mirror the BER-path slicing in
    # evaluate.py:969-979 / 1199-1205 so the reshape below sees num_bits_data columns.
    if conf.make_64QAM_16QAM_percentage == 50:
        num_bits_pilot = llrs_mat.shape[1] // n_users
        pilot_data_ratio = num_bits_pilot / num_bits_data
        if pilot_data_ratio > 1:
            idx = relevant_indices(llrs_mat.shape[1], pilot_data_ratio)
            llrs_mat = llrs_mat[:, idx, :, :].clone()
            if pilot_data_ratio == 1.5:
                llrs_mat[:, 1::2, :, :] *= -1

    llr_1 = llrs_mat[:, :, :, :].squeeze(-1)
    llr_2 = llr_1.reshape(int(tx_data.shape[0] / num_bits_data), n_users, num_bits_data, num_res)
    llr_3 = llr_2.swapaxes(1, 2)
    llr_4 = llr_3.reshape(tx_data.shape[0], n_users, num_res)
    if user_idx is not None:
        # tx_data already has user on axis 1, same as llr_4 (tx_length == n_users,
        # see mimo_channel_dataset.py), so both slice identically before flattening.
        llr_for_mi = llr_4[:, user_idx, :].flatten()
        tx_data_for_mi = tx_data[:, user_idx, :].flatten()
    else:
        llr_for_mi = llr_4.flatten()
        tx_data_for_mi = tx_data.flatten()

    if (llr_for_mi.shape[0] > 50000) & (tx_data_for_mi.shape[0] > 50000):
        # Evenly-spaced subsample across the whole flattened (bit_time, user, re)
        # range, not a contiguous prefix — a prefix here only covers the first
        # ~1-5% of the block in time (bit_time is the outer/slowest axis).
        idx = np.linspace(0, tx_data_for_mi.shape[0] - 1, 50000).round().astype(np.int64)
        tx_data_for_mi = tx_data_for_mi[idx]
        llr_for_mi = llr_for_mi[idx]

    return _mi_from_flat(llr_for_mi.numpy(), tx_data_for_mi.numpy())


def calc_mi_from_ldpc(tx_aligned: np.ndarray, llr_aligned: np.ndarray, user_idx: int = None) -> float:
    """Compute MI from LDPC-decoder-input LLRs and matching tx bits.

    Both inputs have shape (n_users, total_bits) and use the bit ordering that
    the LDPC decoder consumes — so any per-detector slice/flip must already be
    applied at the call site (it is, because that's how llr_all_res_* are built).
    Pure entropy estimation here, no convention surgery.

    user_idx, when given, restricts the estimate to that single user (axis 0,
    the outer axis of both inputs).
    """
    if user_idx is not None:
        tx_aligned = tx_aligned[user_idx:user_idx + 1]
        llr_aligned = llr_aligned[user_idx:user_idx + 1]
    llr_flat = np.asarray(llr_aligned).flatten()
    tx_flat = np.asarray(tx_aligned).flatten()

    if llr_flat.shape[0] > 50000:
        # Evenly-spaced subsample across the whole flattened (user, bit) range,
        # not a contiguous prefix — tx_aligned/llr_aligned are (n_users, total_bits)
        # with user as the OUTER axis, so a prefix here only ever covers user 0.
        idx = np.linspace(0, tx_flat.shape[0] - 1, 50000).round().astype(np.int64)
        llr_flat = llr_flat[idx]
        tx_flat = tx_flat[idx]

    return _mi_from_flat(llr_flat, tx_flat)


ECE_NUM_BINS = 15


def calc_ece_from_ldpc(tx_aligned: np.ndarray, llr_aligned: np.ndarray, user_idx: int = None) -> float:
    """Expected calibration error (ECE) of LDPC-decoder-input LLRs, same inputs as calc_mi_from_ldpc.

    Guo et al. (ICML 2017) / Naeini et al. (AAAI 2015), applied per bit. Project LLR convention
    L = log(p(b=1)/p(b=0)), L>0 => bit=1. With p = sigmoid(L), the confidence of the hard
    decision is c = max(p, 1-p) = sigmoid(|L|), in [0.5, 1]. c is split into ECE_NUM_BINS
    equal-width bins on [0.5, 1] and
        ECE = sum_m (|B_m|/N) * |acc(B_m) - conf(B_m)| = sum_m |sum_acc_m - sum_conf_m| / N.
    Returned as a fraction (not %).

    Unlike calc_mi_from_ldpc there is no 50000-bit subsample: ECE is driven by the rare
    low-confidence bins, which a subsample would thin out further, and it is O(N) anyway.

    user_idx, when given, restricts the estimate to that single user (axis 0).
    """
    if user_idx is not None:
        tx_aligned = tx_aligned[user_idx:user_idx + 1]
        llr_aligned = llr_aligned[user_idx:user_idx + 1]
    l = np.asarray(llr_aligned, dtype=np.float64).flatten()
    b = np.asarray(tx_aligned).flatten()
    finite = np.isfinite(l)
    l = np.where(finite, l, np.sign(np.nan_to_num(l)) * 1e30)  # +-inf -> huge finite, nan -> 0
    c = 1.0 / (1.0 + np.exp(-np.abs(l)))  # exp(-|L|) <= 1, no overflow
    correct = ((l > 0) == (b == 1)).astype(np.float64)
    bin_idx = np.minimum(((c - 0.5) * 2.0 * ECE_NUM_BINS).astype(np.int64), ECE_NUM_BINS - 1)
    sum_conf = np.bincount(bin_idx, weights=c, minlength=ECE_NUM_BINS)
    sum_acc = np.bincount(bin_idx, weights=correct, minlength=ECE_NUM_BINS)
    return float(np.sum(np.abs(sum_acc - sum_conf)) / max(l.size, 1))


def calc_gfmi(llrs_mat) -> float:
    """Blind (genie-free) per-bit MI estimator from LLRs alone.

    Uses the EXIT-chart identity (ten Brink / Hagenauer): under the consistency
    assumption p(L|b=1) = e^L * p(L|b=0), the MI equals

        I = 1 - (1/N) * sum_n [ log2(1 + exp(-|L_n|))
                                + (|L_n| / ln2) * sigmoid(-|L_n|) ]

    Requires only the LLRs — no knowledge of transmitted bits.

    CAVEAT (consistency assumption): the metric never checks LLR signs, so it
    overestimates MI for confidently-wrong (miscalibrated) detectors.
    """
    if hasattr(llrs_mat, 'cpu'):
        llrs_mat = llrs_mat.cpu()
    a = np.abs(np.asarray(llrs_mat).flatten().astype(np.float64))

    finite_mask = np.isfinite(a)
    n_bad = int(np.sum(~finite_mask))
    if n_bad:
        import warnings
        warnings.warn(f'calc_gfmi: ignoring {n_bad} non-finite LLR(s)', RuntimeWarning, stacklevel=2)
        a = a[finite_mask]

    if a.size == 0:
        return 0.0

    # log2(1 + exp(-a)) — numerically safe via log1p; for large a this → 0
    term1 = np.log1p(np.exp(-a)) / np.log(2)
    # (a / ln2) * sigmoid(-a) = (a / ln2) / (1 + exp(a))
    term2 = (a / np.log(2)) * _sigmoid(-a)

    return float(np.clip(1.0 - np.mean(term1 + term2), 0.0, 1.0))


def calc_llr_nll(llrs_mat, fixed_mu=None) -> dict:
    """Compute NLL under a symmetric 2-component Gaussian mixture.

    llr_nll_mode encodes both the σ² handling and the μ source:
      'none'                  - disabled
      'fitted_data'           - σ² free, μ estimated from batch (E[|ℓ|])
      'fitted_postsinr'       - σ² free, μ from postEqSINR
      'fitted_genie'          - σ² free, μ from genie SNR × array gain
      'consistent_data'       - σ²=2μ, μ estimated from batch
      'consistent_postsinr'   - σ²=2μ, μ from postEqSINR
      'consistent_genie'      - σ²=2μ, μ from genie SNR × array gain

    fixed_mu: pre-computed μ (postEqSINR or genie) passed in by the caller.
    Returns a dict with keys 'consistent' and/or 'fitted'.
    """
    mode = getattr(conf, 'llr_nll_mode', 'none') or 'none'
    if mode == 'none':
        return {}

    if mode == 'gfmi':
        return {'gfmi': calc_gfmi(llrs_mat)}

    # Strip μ-source suffix to get the σ² mode
    sigma_mode = mode.replace('_genie', '').replace('_postsinr', '')  # 'fitted' or 'consistent'

    if hasattr(llrs_mat, 'cpu'):
        llrs_mat = llrs_mat.cpu()
    llrs = np.asarray(llrs_mat).flatten().astype(np.float64)
    mu = float(fixed_mu) if fixed_mu is not None else float(np.mean(np.abs(llrs)))

    results = {}

    if sigma_mode == 'consistent':
        sigma2 = 2.0 * mu
        sigma = np.sqrt(max(sigma2, 1e-6))
        log_p = np.log(0.5 * (np.exp(-0.5 * ((llrs - mu) / sigma) ** 2) +
                               np.exp(-0.5 * ((llrs + mu) / sigma) ** 2)) / (sigma * np.sqrt(2 * np.pi)) + 1e-300)
        results['consistent'] = float(-np.mean(log_p))

    if sigma_mode == 'fitted':
        sigma2 = max(float(np.var(llrs)) - mu ** 2, 1e-6)
        sigma = np.sqrt(sigma2)
        log_p = np.log(0.5 * (np.exp(-0.5 * ((llrs - mu) / sigma) ** 2) +
                               np.exp(-0.5 * ((llrs + mu) / sigma) ** 2)) / (sigma * np.sqrt(2 * np.pi)) + 1e-300)
        results['fitted'] = float(-np.mean(log_p))

    return results


def get_next_divisible(num, divisor):
    return (num + divisor - 1) // divisor * divisor


def plot_loss_and_LLRs(train_loss_vect, val_loss_vect, llrs_mat, snr_cur, detector, kernel_size, train_samples,
                       val_samples, mod_text, cfo_str, ber, ber_lmmse, iteration, nll_vals=None, n_users=None):
    num_res = conf.num_res
    p_len = conf.epochs * (iteration + 1)
    if detector == 'ESCNN' or detector == 'MHSA' or detector == 'FILM' or detector == 'TDFDCNN':
        iters_txt = ', #iterations=' + str(conf.iterations)
    elif detector == 'DeepSICe2e':
        iters_txt = ', #iters_e2e=' + str(conf.iters_e2e)
    else:
        iters_txt = ''

    # train_loss_vect/val_loss_vect: either a flat per-epoch list (one curve,
    # every non-ESCNN detector) or a list of n_users per-epoch lists (ESCNN/FILM,
    # whose trainer keeps a separate network+loss history per UE).
    per_user_loss = (isinstance(train_loss_vect, (list, tuple)) and len(train_loss_vect) > 0
                      and isinstance(train_loss_vect[0], (list, tuple)))
    # Per-UE LLR histogram grid, only when the caller tells us how many UEs are
    # packed into llrs_mat's channel dim (ESCNN/FILM only).
    per_user_llr = bool(n_users) and n_users > 1 and llrs_mat.shape[1] % n_users == 0

    llr_cols = min(n_users, 4) if per_user_llr else 1
    llr_rows = -(-n_users // llr_cols) if per_user_llr else 1  # ceil division

    fig = plt.figure(figsize=(6.4, 4.8 + (llr_rows - 1) * 1.6))
    gs = fig.add_gridspec(1 + llr_rows, llr_cols)
    ax_loss = fig.add_subplot(gs[0, :])

    if per_user_loss:
        colors = plt.cm.tab10.colors
        for u, (tl, vl) in enumerate(zip(train_loss_vect, val_loss_vect)):
            epochs_vect = list(range(1, len(tl) + 1))
            c = colors[u % len(colors)]
            ax_loss.plot(epochs_vect[:p_len], tl[:p_len], linestyle='-', color=c, label=f'UE{u} train')
            ax_loss.plot(epochs_vect[:p_len], vl[:p_len], linestyle='--', color=c, label=f'UE{u} val')
        ax_loss.legend(fontsize=6, ncol=2)
    else:
        epochs_vect = list(range(1, len(train_loss_vect) + 1))
        ax_loss.plot(epochs_vect[:p_len], train_loss_vect[:p_len], linestyle='-', color='b',
                     label='Training Loss')
        ax_loss.plot(epochs_vect[:p_len], val_loss_vect[:p_len], linestyle='-', color='r',
                     label='Validation Loss')
        ax_loss.legend()
    ax_loss.set_xlabel('Epochs')
    ax_loss.set_ylabel('Loss')
    title_string = (detector + ', ' + mod_text + ', #TRAIN=' + str(train_samples) + ', #VAL=' + str(
        val_samples) + ', SNR=' + str(
        snr_cur) + ", #REs=" + str(num_res) + ', #UEs=' + str(
        conf.n_users) + '\n ' +
                    cfo_str + ', Epochs=' + str(conf.epochs) + iters_txt + ', CNN kernel size=' + str(kernel_size))

    ax_loss.set_title(title_string, fontsize=8)
    ax_loss.grid()

    llr_xlabel = ('LLRs iteration ' + str(iteration + 1)
                  if detector in ('ESCNN', 'DeepSICe2e', 'MHSA', 'TDFDCNN') else 'LLRs')
    if per_user_llr:
        per_user_width = llrs_mat.shape[1] // n_users
        for u in range(n_users):
            ax = fig.add_subplot(gs[1 + u // llr_cols, u % llr_cols])
            user_llrs = llrs_mat[:, u * per_user_width:(u + 1) * per_user_width, ...]  # 4-D (ESCNN) or 3-D (DeepSIC)
            ax.hist(user_llrs.cpu().flatten(), bins=30, color='blue', edgecolor='black', alpha=0.7)
            ax.set_title(f'UE{u}', fontsize=7)
            ax.set_xlabel(llr_xlabel, fontsize=6)
            ax.set_ylabel('#Values', fontsize=6)
            ax.tick_params(labelsize=6)
            ax.grid()
    else:
        ax = fig.add_subplot(gs[1:, :])
        ax.hist(llrs_mat.cpu().flatten(), bins=30, color='blue', edgecolor='black', alpha=0.7)
        ax.set_xlabel(llr_xlabel)
        ax.set_ylabel('#Values')
        ax.grid()

    if nll_vals:
        parts = []
        if 'consistent' in nll_vals:
            parts.append(f"NLL(σ²=2μ): {nll_vals['consistent']:.3f}")
        if 'fitted' in nll_vals:
            parts.append(f"NLL(fitted): {nll_vals['fitted']:.3f}")
        text = '  '.join(parts)
    else:
        text = 'BER ' + detector + ':' + str(f"{ber:.4f}") + '  BER lmmse:' + str(f"{ber_lmmse:.4f}")
    fig.text(0.15, 0.02, text, ha="left", va="center", fontsize=8)
    plt.tight_layout()
    plt.show()
    return fig


# Shared by _build_escnn_filename_suffix (encodes which_augment into a saved filename),
# resolve_auto_escnn_weights_tag and check_weights_augment_match (both decode it back out to
# verify a loaded checkpoint matches the current run's which_augment - ESCNN/DeepSIC/DeepRx
# weights are augment-specific, not just shape-compatible).
AUGMENT_SHORT_MAP = {'AUGMENT_LMMSE': 'aLMMSE', 'AUGMENT_SPHERE': 'aSPHERE', 'AUGMENT_DEEPSIC': 'aDEEPSIC',
                     'AUGMENT_DEEPRX': 'aDEEPRX', 'NO_AUGMENT': 'NOAUG', 'ONLY_DEEPSIC': 'DSONLY'}


def resolve_load_weights_primary() -> str:
    """The which_augment a loaded ESCNN checkpoint must have been trained under.
    conf.load_escnn_weights_primary = '' (default) -> this run's own which_augment (matched
    train/test primary, the original behavior). Set to another which_augment value (e.g.
    'AUGMENT_SPHERE') for a cross-primary transferability test: load the ESCNN trained with that
    primary and run it with this run's which_augment as the primary. Used by both the 'auto' tag
    lookup (resolve_auto_escnn_weights_tag) and the explicit-tag check (check_weights_augment_match)."""
    primary = str(getattr(conf, 'load_escnn_weights_primary', '') or '').strip()
    if not primary:
        return conf.which_augment
    if primary not in AUGMENT_SHORT_MAP:
        raise ValueError(f"load_escnn_weights_primary={primary!r} is not a which_augment value - "
                         f"use '' or one of {list(AUGMENT_SHORT_MAP)}")
    if primary != conf.which_augment:
        print(f"[ESCNN] cross-primary load: ESCNN trained with {primary}, "
              f"running with primary {conf.which_augment}", flush=True)
    return primary


def escnn_two_layers_mode() -> bool:
    """True when this run's ESCNN is the 2-layer one (escnn_load_freeze='escnn_two_layers'). Its
    checkpoints carry a _frz=2l token (so also their own tag), since the state_dict shapes are those of the
    3-layer network and a mixed-up load would not fail by itself."""
    return getattr(conf, 'escnn_load_freeze', 'none') == 'escnn_two_layers' and conf.which_augment != 'ONLY_DEEPSIC'


def _escnn_arch_tokens() -> str:
    """Checkpoint-name tokens of a non-default ESCNN architecture: _frz=2l (2 layers), _noSc (scale_input=False),
    _cSc (complex_scale=True).
    '' for the default one, so existing names and tags are unchanged. Result names carry the same _noSc,
    but the 2 layers as frz=2l."""
    return ('_frz=2l' if escnn_two_layers_mode() else '') + escnn_no_scale_token() + trp_token()


def trp_token() -> str:
    """'_trp' when the EKF's starting P is saved in / read from the weights file (conf.escnn_ekf_trp), else ''."""
    return '_trp' if getattr(conf, 'escnn_ekf_trp', False) else ''


def escnn_no_scale_token() -> str:
    """'_noSc' when ESCNN runs without its element-wise scale (scale_input=False), '_cSc' when that scale is
    complex on the rx samples (complex_scale=True), else ''. Used in the checkpoint names and in
    evaluate.py's / ekf.py's result names. The complex scale has the same parameter shape as the real one, so
    a mixed-up load would not fail by itself - the name is what tells them apart."""
    if conf.which_augment == 'ONLY_DEEPSIC':
        return ''
    if not conf.scale_input:
        return '_noSc'
    return '_cSc' if getattr(conf, 'complex_scale', False) else ''


def _build_escnn_filename_suffix(chan_text, mod_text, train_samples, n_users, epochs, iterations,
                                  code_rate, pilot_data_ratio, corr_level) -> str:
    """
    Builds the descriptive part of the ESCNN weights/CSV filename from the current run's
    parameters (everything the CSV filename has, minus the date/time prefix, channel_seed and
    SNR). Used both to save ESCNN weights (save_escnn_weights) and to name the CSV itself, so
    the two stay in sync by construction. channel_seed/SNR are appended by callers afterwards
    (SNR is also deliberately excluded from the hash tag, so the same tag is produced
    regardless of which SNR a model was trained at).
    """
    _cdi = getattr(conf, 'channel_drift_base_index', 0)
    title_string = (chan_text + f'_sp={conf.speed}_cdi={_cdi}' + ', ' + mod_text + ', #TRN=' + str(train_samples) + ", #RE=" + str(
        conf.num_res) + ', #UEs=' + str(n_users) + '\n ' +
                    'cfo=' + str(conf.cfo) + ' scs' + ', Ep=' + str(epochs) + ', it=' + str(
                iterations) + ', kr=' + str(conf.kernel_size) + ', Clp=' + str(
                conf.clip_percentage_in_tx))

    title_string = title_string.replace("\n", "")
    title_string = title_string.replace(",", "")
    title_string = title_string.replace(" ", "_")
    title_string = title_string.replace("_scs", "")
    title_string = title_string.replace("ONV_False", "ONV_0")
    title_string = title_string.replace("ONV_True", "ONV_1")
    corr_map = {'none': 'No', 'low': 'Lo', 'medium': 'Med', 'medium_a': 'MedA', 'high': 'Hi', 'custom': 'Cust'}
    title_string = title_string + '_C=' + corr_map.get(corr_level, 'No')
    title_string = title_string + '_#an=' + str(conf.n_ants)
    title_string = title_string + '_' + AUGMENT_SHORT_MAP.get(conf.which_augment, conf.which_augment)
    if conf.mcs > -1:
        title_string = title_string + f'_R={code_rate:.2f}'
    title_string = title_string + '_PDR_' + str(pilot_data_ratio)
    title_string = title_string + '_%_' + str(conf.make_64QAM_16QAM_percentage)
    title_string = title_string + '_ip_' + str(int(conf.increase_prime_modulation))
    title_string = title_string + '_b' + str(conf.batch_size)
    title_string = title_string + '_bf=' + str(conf.block_length_factor)
    title_string = title_string + '_lr=' + f"{conf.learning_rate:.0e}".replace('e-0', 'e-').replace('e+0', 'e+')
    title_string = title_string + '_dr=' + str(getattr(conf, 'escnn_dropout', 0.0))
    title_string = title_string + '_wd=' + str(getattr(conf, 'escnn_weight_decay', 0.0))
    title_string = title_string + '_iqg=' + str(getattr(conf, 'iqmm_gain', 0))
    title_string = title_string + '_iqp=' + str(getattr(conf, 'iqmm_phase', 0))
    return title_string + _escnn_arch_tokens()


def _escnn_weights_tag(suffix: str) -> str:
    """Short deterministic fingerprint of an ESCNN filename suffix, for easy reference when loading."""
    return hashlib.sha1(suffix.encode()).hexdigest()[:6]


# Suffixes run_evaluate appends to the results title; the longest one bounds the filename length.
_OUTPUT_SUFFIXES = (".csv", "_bler.csv", "_mi.csv", "_ece.csv")
_MAX_FILENAME_BYTES = 255   # Linux NAME_MAX (ext4 etc.) - a longer name fails to open for writing


def _build_results_title(chan_text, mod_text, train_samples, n_users, epochs, iterations, code_rate,
                         pilot_data_ratio, weights_tag, formatted_date) -> str:
    """Name (without suffix) of the result CSVs run_evaluate writes. Starts from the same
    _build_escnn_filename_suffix as the saved weights, but drops _iqg=0_iqp=0 when IQ mismatch is
    off (as ekf.py does since 2026-10-13) - result names only: the weights suffix, its w= hash and
    the auto-loader's _iqg=/_iqp= matching stay unchanged. Names written before 2026-11-12 always
    carry _iqg=0_iqp=0."""
    corr_level = getattr(conf, 'spatial_correlation', 'none')
    title_string = _build_escnn_filename_suffix(chan_text, mod_text, train_samples, n_users, epochs, iterations,
                                                 code_rate if conf.mcs > -1 else None, pilot_data_ratio, corr_level)
    title_string = title_string.removesuffix(_escnn_arch_tokens())   # _noSc is added after frz= below, 2 layers = frz=2l
    _iqg, _iqp = getattr(conf, 'iqmm_gain', 0), getattr(conf, 'iqmm_phase', 0)
    if _iqg == 0 and _iqp == 0:
        title_string = title_string.replace('_iqg=' + str(_iqg) + '_iqp=' + str(_iqp), '', 1)
    freeze_codes = {'none': 'n', 'scale': 'sc', 'first_conv': 'fc1', 'second_conv': 'fc2', 'last_conv': 'fc3',
                    'scale_only': 'so', 'last_conv_only': 'lco', 'first_conv_only': 'fco',
                    'first_conv_and_scale_only': 'f', 'escnn_two_layers': '2l', 'all': 'a'}
    if conf.load_escnn_weights_tag:
        title_string = title_string + '_r=' + conf.load_escnn_weights_tag
        # Cross-primary load (load_escnn_weights_primary): record the primary the loaded
        # weights were trained with. Plain short names on purpose - not the aLMMSE/aSPHERE
        # tokens, which plot_multiple_csvs.detect_aug_type reads as the inference primary.
        _wp = str(getattr(conf, 'load_escnn_weights_primary', '') or '').strip()
        if _wp and _wp != conf.which_augment:
            _wp_short = {'AUGMENT_LMMSE': 'LMMSE', 'AUGMENT_SPHERE': 'SPH', 'AUGMENT_DEEPSIC': 'DSIC',
                         'AUGMENT_DEEPRX': 'DRX', 'NO_AUGMENT': 'NOAUG'}
            title_string = title_string + '_wp=' + _wp_short.get(_wp, _wp)
    title_string = title_string + '_frz=' + freeze_codes.get(conf.escnn_load_freeze, conf.escnn_load_freeze)
    title_string = title_string + escnn_no_scale_token() + trp_token()
    if conf.save_escnn_weights and weights_tag:
        title_string = title_string + '_w=' + weights_tag
    _tl_short = {'gfmi': 'gf', 'bce': 'bce', 'tent': 'tent', 'tsyn': 'tsyn'}
    _tl_tag = _tl_short.get(getattr(conf, 'training_loss', 'bce'), 'bce')
    title_string = title_string + '_tl=' + _tl_tag
    _beta = getattr(conf, 'beta_balance', 0.0)
    title_string = title_string + '_bb=' + str(_beta)
    _tw = getattr(conf, 'tw', 0.5)
    title_string = title_string + '_tw=' + str(_tw)
    _tsyn_fb = getattr(conf, 'tsyn_fallback_iters', 0)
    title_string = title_string + '_tf=' + str(_tsyn_fb)
    title_string = title_string + '_' + conf.cur_str
    title_string = title_string + '_s=' + str(conf.channel_seed) + '_SNR=' + str(conf.snr)
    return formatted_date + title_string


def _check_output_name_lengths(chan_text, mod_text, train_samples, n_users, epochs, iterations, code_rate,
                               pilot_data_ratio, formatted_date):
    """Fail before detection/training (not after the whole run) if any result file name would
    exceed NAME_MAX - that used to silently lose the _bler/_mi CSVs of the longest-named runs
    (tbl3 cross-primary loads with wp=), since the BER CSV is written first and the job died on
    the next one. Mirrors ekf.py's _check_output_name_lengths. The w= tag is not known yet, so a
    6-char placeholder stands in when weights will be saved."""
    name = _build_results_title(chan_text, mod_text, train_samples, n_users, epochs, iterations, code_rate,
                                pilot_data_ratio, '0' * 6 if conf.save_escnn_weights else None, formatted_date)
    longest = name + max(_OUTPUT_SUFFIXES, key=len)
    n = len(longest.encode('utf-8'))
    if n > _MAX_FILENAME_BYTES:
        raise ValueError(f"Output file name would be {n} chars (> {_MAX_FILENAME_BYTES}): {longest}\n"
                         f"Shorten _build_results_title (or cur_str) before running.")


def _long_path(p: str) -> str:
    """Bypass Windows' 260-char MAX_PATH limit for absolute paths (the long descriptive ESCNN
    filenames routinely exceed it)."""
    return ("\\\\?\\" + p) if os.name == 'nt' else p


def _find_augment_in_filename(name: str) -> str:
    """Returns the which_augment key (e.g. 'AUGMENT_DEEPSIC') encoded in a saved weights
    filename, matching either its short token (AUGMENT_SHORT_MAP's value) or the raw
    which_augment string itself. Returns None if no known augment token is found (e.g. a
    filename saved before which_augment was encoded into it at all)."""
    for key, short in AUGMENT_SHORT_MAP.items():
        pat = re.compile(r'(?:^|_)(' + re.escape(short) + '|' + re.escape(key) + r')(?:_|$)')
        if pat.search(name):
            return key
    return None


def check_weights_augment_match(path: str, which_augment: str):
    """Raise if the checkpoint at path wasn't saved under the given which_augment. ESCNN's (and
    DeepSIC's/DeepRx's) weights have identical shapes across which_augment values but aren't
    interchangeable - the prior distribution each network was trained against differs by
    which_augment, so a mismatched load would otherwise silently run with the wrong function
    instead of failing loudly. resolve_auto_escnn_weights_tag (below) already guards this for
    load_escnn_weights_tag='auto' (its own augment_tokens/augment_re); this covers the
    explicit-tag path (evaluate.py's own load block, and ekf.py's load_pretrained_weights),
    which bypasses that check entirely. A filename with no recognizable augment token at all
    (saved before which_augment was encoded into filenames) is let through unchecked - nothing
    to compare against."""
    name = os.path.basename(path)
    found = _find_augment_in_filename(name)
    if found is not None and found != which_augment:
        raise ValueError(
            f"Checkpoint {name!r} was saved under which_augment={found!r} but this run has "
            f"which_augment={which_augment!r} - ESCNN/DeepSIC/DeepRx weights are augment-specific "
            f"(the prior distribution they were trained against differs), refusing to load a "
            f"mismatched checkpoint.")
    if ('_frz=2l_' in name) != escnn_two_layers_mode():
        raise ValueError(
            f"Checkpoint {name!r} is a {'2' if '_frz=2l_' in name else '3'}-layer ESCNN but this run has "
            f"escnn_load_freeze={conf.escnn_load_freeze!r} - use 'escnn_two_layers' with 2-layer (_frz=2l) "
            f"checkpoints, and only with them.")
    if ('_cSc_' in name) != (escnn_no_scale_token() == '_cSc'):
        raise ValueError(
            f"Checkpoint {name!r} was trained {'with' if '_cSc_' in name else 'without'} the complex scale but this "
            f"run has scale_input={conf.scale_input}, complex_scale={getattr(conf, 'complex_scale', False)} - the "
            f"parameter shapes are the same, so it would load silently and run the wrong function.")


def _find_clip_in_filename(name: str):
    """Returns the clip_percentage_in_tx encoded in a saved weights filename (current '_Clp=<v>'
    or older '_Clip=<v>' spelling) as a float, or None if absent/unparseable."""
    m = re.search(r'_Cl(?:i)?p=([^_]+)', name)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def warn_weights_clip_mismatch(path: str, clip_percentage_in_tx):
    """Explicit-tag loads only: print a warning (not an error - loading a checkpoint trained at one
    clip level and testing it at another is a legitimate transfer experiment) when the
    checkpoint's filename-encoded clip level differs from this run's. 'auto' filters on it instead
    (resolve_auto_escnn_weights_tag)."""
    name = os.path.basename(path)
    file_clip = _find_clip_in_filename(name)
    if file_clip is not None and file_clip != float(clip_percentage_in_tx):
        print(f"[ESCNN] WARNING: checkpoint {name!r} was trained at Clp={file_clip:g} but this run has "
              f"clip_percentage_in_tx={clip_percentage_in_tx} - loading anyway (cross-clip transfer).",
              flush=True)


# cfo=1 is a sentinel that requests modulation-aware effective cfo (higher-order constellations
# are more sensitive to phase noise). Any other cfo value is used as-is (no scaling). Shared by
# resolve_effective_cfo() below so run_evaluate()'s actual per-run cfo and
# resolve_auto_escnn_weights_tag()'s weights-matching check can never disagree on what the
# sentinel resolves to.
CFO_PER_QM = {2: 0.3, 4: 0.15, 6: 0.075, 8: 0.03}


def resolve_effective_cfo(cfo_value, num_bits_data, verbose=False):
    """Resolves the cfo=1 sentinel to its modulation-aware value via CFO_PER_QM; any other
    cfo_value is returned unchanged. See CFO_PER_QM's comment above."""
    if cfo_value != 1:
        return cfo_value
    if num_bits_data not in CFO_PER_QM:
        return cfo_value
    resolved = CFO_PER_QM[num_bits_data]
    if verbose:
        print(f"[cfo] cfo=1 sentinel: effective cfo={resolved} for num_bits_data={num_bits_data}")
    return resolved


def _near_miss_report(rejected, n=5):
    """Closest rejected checkpoints (fewest failing checks) and what each one differs in."""
    if not rejected:
        return "No .pt files in the weights dir at all."
    lines = [f"Closest of {len(rejected)} checkpoint file(s) (field=value in the file):"]
    for _, failed, name in sorted(rejected, key=lambda r: r[0])[:n]:
        diff = ", ".join(f"{f}={v}" if v is not None else f for f, v in failed)
        lines.append(f"  differs in [{diff}]: {name}")
    return "\n".join(lines)


def resolve_load_weights_snr():
    """The SNR whose checkpoint a weights load uses: load_escnn_weights_snr_override if set, else
    min(conf.snr, load_escnn_weights_snr_max_override) if that is set, else conf.snr. One rule shared
    by resolve_auto_escnn_weights_tag (which picks the tag) and the load blocks in run_evaluate and
    ekf.py's load_pretrained_weights (which pick the file inside it), so the two steps can never
    look for different SNRs."""
    snr_override = getattr(conf, 'load_escnn_weights_snr_override', None)
    snr_max_override = getattr(conf, 'load_escnn_weights_snr_max_override', None)
    if snr_override is not None:
        return snr_override
    if snr_max_override is not None:
        return min(conf.snr, snr_max_override)
    return conf.snr


def resolve_auto_escnn_weights_tag():
    """
    If conf.load_escnn_weights_tag == 'auto' (or 'auto100', see below), search ../Scratchpad/weights for a saved ESCNN
    checkpoint matching the current channel_model, channel_seed, which_augment, n_users,
    n_ants, num_res, modulation (mod_pilot's modulation if set - the network's own architecture
    width - else mcs if set, else mod_data), iqmm_gain/iqmm_phase, cfo, and clip_percentage_in_tx
    (the filename's _Clp=/_Clip= token; a filename without one never matches), and set
    conf.load_escnn_weights_tag to its tag (so the caller doesn't have to hand-copy a hash out
    of the filename every time the config changes). n_ants (like n_users/num_res) affects
    ESCNNDetector's fc1 input width (conv_num_channels = num_bits*n_users + n_ants*2, see
    escnn_detector.py), so a mismatch there is a silent architecture mismatch, not just a
    different-but-loadable checkpoint - caught here as a state_dict size-mismatch error instead
    if this check is ever removed.

    The cfo comparison is against the configured cfo for this run (conf.cfo, resolved through
    the cfo=1 modulation-aware sentinel via resolve_effective_cfo() -- see its comment), not
    against any per-block value a CFO drift model may have walked away from it during a prior
    run: a saved checkpoint's filename only ever records the static cfo it was trained at.

    Filenames have changed format over time (abbreviation spelling, presence of sp=/cdi=,
    which_augment written raw vs mapped to its short code, #REs=/_#ant= shortened to #RE=/_#an=),
    so this matches on the handful of tag=value substrings that have stayed stable across every
    observed format (the leading channel-model text, #UEs=, #REs?=, _s=<seed>_SNR=, the augment
    token, and _iqg=/_iqp=; the RE/ant patterns use an optional trailing letter so both the old
    and current spelling match) rather than reconstructing the exact current filename suffix and
    requiring an exact match. A filename missing _iqg=/_iqp= (saved before this field existed)
    never matches - rename such files to include the tags for the gain/phase they were actually
    trained at if they should still be auto-discoverable.

    Must be called after conf.reload_config() and before anything reads
    conf.load_escnn_weights_tag (in particular before ESCNNTrainer/ESCNN network construction,
    which reads it in __init__).
    """
    load_mode = str(getattr(conf, 'load_escnn_weights_tag', '')).strip().lower()
    if load_mode not in ('auto', 'auto100'):
        return
    # 'auto100': same lookup as 'auto', but only for _%_100 checkpoints (every pilot a lower
    # modulation, e.g. QPSK, inside a mod_pilot-sized network), run on this run's own data (e.g.
    # 64QAM). Such a file is named by its lower training modulation, so the modulation check is
    # skipped. A wrong network width still fails loudly at load_state_dict. 'auto' is unchanged.
    auto100 = load_mode == 'auto100'
    if auto100 and conf.save_escnn_weights:
        # The save would name the file by this run's pct and modulation, so a model trained at
        # _%_100 would later be picked up by 'auto' as a native one.
        raise ValueError("load_escnn_weights_tag='auto100' with save_escnn_weights=True would save "
                         "under the wrong pct/modulation - set save_escnn_weights: False.")

    weights_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad', 'weights'))
    all_pt_files = glob.glob(os.path.join(weights_dir, '*.pt'))

    if conf.channel_model[0] == 'N':
        chan_ok = lambda name: name.startswith('Flat')
    elif conf.channel_model[0] in ('A', 'B', 'C'):
        # include the delay spread (same format as chan_text below), so e.g. a TDL-C-10 run never
        # picks up TDL-C-300 weights now that the delay spread is selectable (channel_model 'C10')
        chan_prefix = f'TDL-{conf.channel_model}-{int(round(float(conf.delay_spread) * 1e9))}_'
        chan_ok = lambda name: name.startswith(chan_prefix)
    else:
        chan_ok = lambda name: name.startswith(conf.channel_model)

    load_primary = resolve_load_weights_primary()
    augment_tokens = {load_primary, AUGMENT_SHORT_MAP.get(load_primary, load_primary)}
    augment_re = re.compile(r'(?:^|_)(' + '|'.join(re.escape(t) for t in augment_tokens) + r')(?:_|$)')

    # Modulation to search for: a saved checkpoint's filename always encodes the modulation it
    # was actually *trained* at (mod_text in run_evaluate(), evaluate.py:588-594 - derived from
    # mcs/mod_data at save time, mod_pilot plays no part in saving). But when mod_pilot is set at
    # *load* time (running a checkpoint trained at a higher constellation against smaller real
    # data - see mod_pilot's config.yaml comment), the network - and so the checkpoint that must
    # match it - is sized by mod_pilot, not by the current run's mcs. So search by mod_pilot's
    # modulation when set, falling back to mcs/mod_data (run_evaluate()'s own fallback) otherwise.
    if conf.mcs > -1:
        _qm, _ = get_mcs(conf.mcs)
        num_bits_data = int(_qm)
    else:
        num_bits_data = int(np.log2(conf.mod_data))
    if conf.mod_pilot > 0:
        num_bits_pilot = int(np.log2(conf.mod_pilot))
    else:
        num_bits_pilot = num_bits_data
    mod_order = int(2 ** num_bits_pilot)
    if mod_order == 2:
        mod_text = 'BPSK'
    elif mod_order == 4:
        mod_text = 'QPSK'
    else:
        mod_text = f'{mod_order}Q'
    mod_re = re.compile(r'(?:^|_)' + re.escape(mod_text) + r'(?:_|$)')

    cur_iqmm_gain = float(getattr(conf, 'iqmm_gain', 0))
    cur_iqmm_phase = float(getattr(conf, 'iqmm_phase', 0))
    # The *configured* cfo (post cfo=1 sentinel resolution), not whatever a drift model has
    # walked it to mid-run -- a checkpoint's filename only ever records the cfo it was trained
    # at, which is this static per-run value. See resolve_effective_cfo()'s comment.
    cur_effective_cfo = resolve_effective_cfo(conf.cfo, num_bits_data)
    cur_clip = float(conf.clip_percentage_in_tx)
    load_pct = 100 if auto100 else int(conf.make_64QAM_16QAM_percentage)

    matches = []
    # first failing check per rejected file, for the error message's near-miss report
    rejected = []

    def _num(pattern, name, cast=int):
        m = re.search(pattern, name)
        if not m:
            return None
        try:
            return cast(m.group(1))
        except ValueError:
            return None

    for path in all_pt_files:
        name = os.path.basename(path)
        file_clip = _find_clip_in_filename(name)
        tag_m = re.search(r'_([0-9a-fA-F]{6})\.pt$', name)
        checks = [
            ('channel', chan_ok(name), name.split('_', 1)[0]),
            ('seed', _num(r'_s=(\d+)_SNR=', name) == conf.channel_seed, _num(r'_s=(\d+)_SNR=', name)),
            ('n_users', _num(r'#UEs=(\d+)', name) == conf.n_users, _num(r'#UEs=(\d+)', name)),
            ('n_ants', _num(r'_#ant?=(\d+)', name) == conf.n_ants, _num(r'_#ant?=(\d+)', name)),
            ('num_res', _num(r'#REs?=(\d+)', name) == conf.num_res, _num(r'#REs?=(\d+)', name)),
            ('augment', bool(augment_re.search(name)), None),
            ('modulation', auto100 or bool(mod_re.search(name)), None),
            ('iqmm_gain', _num(r'_iqg=([^_]+)', name, float) == cur_iqmm_gain, _num(r'_iqg=([^_]+)', name, float)),
            ('iqmm_phase', _num(r'_iqp=([^_]+)', name, float) == cur_iqmm_phase, _num(r'_iqp=([^_]+)', name, float)),
            ('cfo', _num(r'_cfo=([^_]+)_', name, float) == cur_effective_cfo, _num(r'_cfo=([^_]+)_', name, float)),
            ('clip', file_clip is not None and file_clip == cur_clip, file_clip),
            ('two_layers', ('_frz=2l_' in name) == escnn_two_layers_mode(), '_frz=2l_' in name),
            ('no_scale', ('_noSc_' in name) == ('_noSc' in _escnn_arch_tokens()), '_noSc_' in name),
            ('complex_scale', ('_cSc_' in name) == ('_cSc' in _escnn_arch_tokens()), '_cSc_' in name),
            ('trp', ('_trp_' in name) == bool(trp_token()), '_trp_' in name),
            # make_64QAM_16QAM_percentage (the filename's _%_ token) must match this run's, so e.g. a 0%
            # run never picks up weights from a 100% run (trained on a lower modulation only, inside a
            # mod_pilot-sized network). A file without a _%_ token is treated as 0%. load_pct is this
            # run's own pct, or 100 for 'auto100'.
            ('pct', (_num(r'_%_(\d+)_', name) if _num(r'_%_(\d+)_', name) is not None else 0)
                    == load_pct,
             _num(r'_%_(\d+)_', name)),
            ('tag', bool(tag_m), None),
        ]
        failed = [(field, val) for field, ok, val in checks if not ok]
        if failed:
            rejected.append((len(failed), failed, name))
            continue
        matches.append((path, tag_m.group(1)))

    # Keep only checkpoints saved at the SNR the load will actually look for (resolve_load_weights_snr,
    # the same rule the load blocks use), so 'most recent' below is picked per SNR. Without this, a
    # newer tag covering only part of the SNR range (e.g. a low-SNR extension run) would win for
    # every SNR and the load would then fail at the SNRs that tag lacks.
    if matches:
        load_snr = resolve_load_weights_snr()
        snr_matches = [(p, t) for p, t in matches
                       if _num(r'_SNR=(-?\d+)_', os.path.basename(p)) == int(load_snr)]
        if not snr_matches:
            tag_snrs = {}
            for p, t in matches:
                tag_snrs.setdefault(t, set()).add(_num(r'_SNR=(-?\d+)_', os.path.basename(p)))
            raise AssertionError(
                f"load_escnn_weights_tag: {load_mode!r} found checkpoints matching this configuration, but none "
                f"saved at SNR={load_snr} (the SNR the load uses - see resolve_load_weights_snr). "
                f"Tags and their SNRs: "
                + "; ".join(f"{t}: {sorted(s for s in snrs if s is not None)}" for t, snrs in tag_snrs.items())
                + ". Set load_escnn_weights_snr_override / load_escnn_weights_snr_max_override, or an explicit tag.")
        matches = snr_matches

    if not matches:
        raise AssertionError(
            f"load_escnn_weights_tag: {load_mode!r} requested but no saved ESCNN weights in {weights_dir} "
            f"match channel_model={conf.channel_model!r}, channel_seed={conf.channel_seed}, "
            f"which_augment={load_primary!r}, n_users={conf.n_users}, n_ants={conf.n_ants}, "
            f"num_res={conf.num_res}, modulation={mod_text}, iqmm_gain={cur_iqmm_gain}, "
            f"iqmm_phase={cur_iqmm_phase}, cfo={cur_effective_cfo}, clip={cur_clip:g}. "
            f"Train+save weights for this configuration first (save_escnn_weights: True), or set "
            f"load_escnn_weights_tag to an explicit tag.\n" + _near_miss_report(rejected))

    # Multiple SNRs of the same trained checkpoint share one tag across several files, so
    # dedupe to distinct tags (keeping each tag's most recent mtime) before ranking/printing.
    tag_mtimes = {}
    for path, tag in matches:
        mtime = os.path.getmtime(_long_path(path))
        tag_mtimes[tag] = max(tag_mtimes.get(tag, mtime), mtime)
    distinct_tags = sorted(tag_mtimes, key=tag_mtimes.get, reverse=True)
    resolved_tag = distinct_tags[0]
    if len(distinct_tags) > 1:
        print(f"[ESCNN] load_escnn_weights_tag={load_mode!r} matched {len(distinct_tags)} distinct "
              f"checkpoints for channel_model={conf.channel_model} channel_seed={conf.channel_seed} "
              f"which_augment={load_primary} n_users={conf.n_users} n_ants={conf.n_ants} "
              f"num_res={conf.num_res} modulation={mod_text} iqmm_gain={cur_iqmm_gain} "
              f"iqmm_phase={cur_iqmm_phase} cfo={cur_effective_cfo} clip={cur_clip:g}: "
              f"{', '.join(distinct_tags)}; using most recently saved: {resolved_tag}", flush=True)
    else:
        print(f"[ESCNN] load_escnn_weights_tag={load_mode!r} resolved to '{resolved_tag}'", flush=True)
    conf.set_value('load_escnn_weights_tag', resolved_tag)


def run_evaluate(escnn_trainer, deepsice2e_trainer, deeprx_trainer, deepsic_trainer, deepsicmb_trainer,
                 deepstag_trainer, mhsa_trainer, tdcnn_trainer, tdfdcnn_trainer, jointllr_trainer) -> List[float]:
    """
    The online evaluation run. Main function for running the experiments of sequential transmission of pilots and
    data blocks for the paper.
    :return: list of ber per timestep
    """

    fig_nums = plt.get_fignums()  # Get a list of all figure numbers
    for fig_num in fig_nums[:-1]:  # Exclude the last figure
        plt.close(fig_num)
    plt.close('all')

    num_res = conf.num_res

    if conf.plot_channel:
        conf.set_value('separate_pilots', False)

    # which_augment='ONLY_DEEPSIC': no ESCNN at all (not trained, run, scored, plotted or saved) -
    # DeepSIC is trained on the pilots and scored against LMMSE (BER/BLER/MI, LDPC+CRC coded like every
    # other detector here), and with save_escnn_weights its weights alone are saved to
    # Scratchpad/weights (a 'deepsic' entry, the file named with the DSONLY augment token) for
    # ekf.py's ONLY_DEEPSIC mode.
    deepsic_only = conf.which_augment == 'ONLY_DEEPSIC'
    if deepsic_only:
        if conf.load_escnn_weights_tag:
            raise ValueError("which_augment=ONLY_DEEPSIC trains DeepSIC from scratch here - "
                             "load_escnn_weights_tag must be empty (loading is ekf.py's ONLY_DEEPSIC).")
        if conf.run_tdcnn or conf.run_tdfdcnn or conf.use_film:
            raise ValueError("which_augment=ONLY_DEEPSIC: run_tdcnn/run_tdfdcnn/use_film read ESCNN's "
                             "outputs - set them off.")
        if conf.mcs <= -1 and not hasattr(conf, 'mod_data'):
            raise ValueError("which_augment=ONLY_DEEPSIC with mcs=-1 needs mod_data set.")

    if conf.mcs > -1:
        qm, code_rate = get_mcs(conf.mcs)
        num_bits_data = int(qm)
        mod_data = int(2 ** qm)
        ldpc_n = int(conf.num_res * NUM_SYMB_PER_SLOT * qm)
        ldpc_k = int(ldpc_n * code_rate)
        # code_rate is the Shannon (LDPC-decodable) MI floor; in practice good BLER needs a
        # margin above it (finite blocklength, imperfect LLR calibration) - mi_healthy_margin
        # is that empirical margin, tunable per setup. E.g. MCS2 has code_rate=0.30, so with
        # the default margin (0.2) MI needs to clear ~0.50 for BLER to be expected to be good.
        mi_healthy_margin = getattr(conf, 'mi_healthy_margin', 0.2)
        mi_healthy_threshold = code_rate + mi_healthy_margin
    else:
        mod_data = conf.mod_data
        num_bits_data = int(np.log2(mod_data))
        ldpc_n = 0
        ldpc_k = 0
        mi_healthy_threshold = None

    # See resolve_effective_cfo()'s comment for the cfo=1 sentinel -- also used by
    # resolve_auto_escnn_weights_tag() so the two can never disagree on what it resolves to.
    resolved_cfo = resolve_effective_cfo(conf.cfo, num_bits_data, verbose=True)
    if resolved_cfo != conf.cfo:
        conf.set_value('cfo', resolved_cfo)

    n_users = conf.n_users
    n_ants = conf.n_ants
    iterations = conf.iterations
    iters_e2e = conf.iters_e2e
    epochs = conf.epochs
    half_kernel = int(np.ceil(conf.kernel_size / 2))

    if mod_data == 2:
        mod_text = 'BPSK'
    elif mod_data == 4:
        mod_text = 'QPSK'
    else:
        mod_text = [str(mod_data) + 'Q']
        mod_text = mod_text[0]

    if conf.channel_model[0] == 'N':
        chan_text = 'Flat'
    elif conf.channel_model[0] in ('A', 'B', 'C'):
        chan_text = 'TDL-' + conf.channel_model + '-' + str(int(round(float(conf.delay_spread) * 1e9)))
    else:
        chan_text = conf.channel_model

    now = datetime.now()
    formatted_date = now.strftime("%Y%m%d_%H%M_")

    if conf.full_e2e:
        iters_e2e_disp = 1
    else:
        iters_e2e_disp = iters_e2e

    total_ber_list = [[] for _ in range(iterations)]
    total_nll_list = [[] for _ in range(iterations)]
    total_bler_list = [[] for _ in range(iterations)]
    total_ber_e2e_list = [[] for _ in range(iters_e2e_disp)]
    total_ber_deepsic_list = [[] for _ in range(iterations)]
    total_bler_deepsic_list = [[] for _ in range(iterations)]
    total_ber_tdfdcnn_list = [[] for _ in range(iterations)]
    total_bler_tdfdcnn_list = [[] for _ in range(iterations)]
    total_ber_deepsicmb_list = [[] for _ in range(iterations)]
    total_ber_deepstag_list = [[] for _ in range(iterations * 2)]
    total_ber_mhsa_list = [[] for _ in range(iterations)]
    total_bler_mhsa_list = [[] for _ in range(iterations)]
    total_ber_jointllr_list = [[] for _ in range(iterations)]
    total_bler_jointllr_list = [[] for _ in range(iterations)]
    total_ber_deeprx = []
    total_ber_lmmse = []
    total_bler_lmmse = []
    total_ber_sphere = []
    total_bler_sphere = []
    total_bler_deeprx = []
    total_nll_lmmse = []
    total_nll_deeprx = []
    total_nll_sphere = []
    # per-user BER/BLER (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere)
    total_ber_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_bler_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_ber_deepsic_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_bler_deepsic_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_ber_lmmse_user = [[] for _ in range(n_users)]
    total_bler_lmmse_user = [[] for _ in range(n_users)]
    total_ber_deeprx_user = [[] for _ in range(n_users)]
    total_bler_deeprx_user = [[] for _ in range(n_users)]
    total_ber_sphere_user = [[] for _ in range(n_users)]
    total_bler_sphere_user = [[] for _ in range(n_users)]
    total_nll_deepsic_list = [[] for _ in range(iterations)]
    total_nll_deepsicmb_list = [[] for _ in range(iterations)]
    total_nll_deepstag_list = [[] for _ in range(iterations * 2)]
    total_nll_mhsa_list = [[] for _ in range(iterations)]
    total_nll_jointllr_list = [[] for _ in range(iterations)]
    total_nll_e2e_list = [[] for _ in range(iters_e2e_disp)]


    SNR_range = list(range(conf.snr, conf.snr + conf.num_snrs, conf.snr_step))
    total_mi_list = [[] for _ in range(iterations)]
    total_mi_e2e_list = [[] for _ in range(iters_e2e_disp)]
    total_mi_deeprx = []
    total_mi_lmmse = []
    total_mi_sphere = []
    total_mi_deepsic_list = [[] for _ in range(iterations)]
    # per-user MI (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere)
    total_mi_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_mi_deepsic_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_mi_lmmse_user = [[] for _ in range(n_users)]
    total_mi_deeprx_user = [[] for _ in range(n_users)]
    total_mi_sphere_user = [[] for _ in range(n_users)]
    # ECE (mcs > -1 only, same LLRs as the LDPC decoder / MI), mirrors the MI lists above
    total_ece_list = [[] for _ in range(iterations)]
    total_ece_deeprx = []
    total_ece_lmmse = []
    total_ece_sphere = []
    total_ece_deepsic_list = [[] for _ in range(iterations)]
    total_ece_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_ece_deepsic_user_lists = [[[] for _ in range(iterations)] for _ in range(n_users)]
    total_ece_lmmse_user = [[] for _ in range(n_users)]
    total_ece_deeprx_user = [[] for _ in range(n_users)]
    total_ece_sphere_user = [[] for _ in range(n_users)]
    Final_SNR = conf.snr + conf.num_snrs - 1

    if mod_data == 2:
        constellation_factor = 1
    elif mod_data == 4:
        constellation_factor = 2
    elif mod_data == 16:
        constellation_factor = 10
    elif mod_data == 64:
        constellation_factor = 42
    elif mod_data == 256:
        constellation_factor = 170

    if conf.run_sphere or conf.which_augment == 'AUGMENT_SPHERE':
        run_sphere = True
    else:
        run_sphere = False

    if conf.run_deepsic or conf.which_augment in ('AUGMENT_DEEPSIC', 'ONLY_DEEPSIC'):
        run_deepsic = True
    else:
        run_deepsic = False

    if conf.run_mhsa or conf.which_augment == 'AUGMENT_MHSA':
        run_mhsa = True
    else:
        run_mhsa = False

    if conf.run_deeprx or conf.which_augment == 'AUGMENT_DEEPRX':
        run_deeprx = True
    else:
        run_deeprx = False

    if conf.save_llrs:
        llr_h5_path = base_dir / f"llrs_tmp_{conf.cur_str}.h5"
        llr_h5_file = h5py.File(llr_h5_path, "w")

    _saved_weights_tag = None  # captured when save_escnn_weights=True; returned to caller

    for snr_cur in SNR_range:
        _tl_banner = getattr(conf, 'training_loss', 'bce')
        _banner_loss_tag = f" | tl={_tl_banner}"
        if _tl_banner == 'tsyn':
            _banner_loss_tag += f" tw={getattr(conf, 'tw', 0.5)}"
        if _tl_banner in ('gfmi', 'tent', 'tsyn'):
            _banner_loss_tag += f" bb={getattr(conf, 'beta_balance', 0.0)}"
        print(f"[{datetime.now().strftime('%H:%M:%S')}] ===== SNR={snr_cur}dB | channel={conf.channel_model} | corr={getattr(conf, 'spatial_correlation', 'none')} | n_ants={conf.n_ants} n_users={conf.n_users} | mcs={conf.mcs} | cfo={conf.cfo} | aug={conf.which_augment}{_banner_loss_tag} | chanestmode={getattr(conf, 'chanestmode', 'legacy')} =====", flush=True)
        ber_sum = np.zeros(iterations)
        post_eq_sinr_sum = 0.0
        post_eq_sinr_count = 0
        ber_sum_e2e = np.zeros(iters_e2e_disp)
        ber_sum_tdfdcnn = np.zeros(iterations)
        ber_sum_deeprx = 0
        ber_sum_lmmse = 0
        ber_sum_sphere = 0
        ber_sum_deepsic = np.zeros(iterations)
        ber_sum_deepsicmb = np.zeros(iterations)
        ber_sum_deepstag = np.zeros(iterations * 2)
        ber_sum_mhsa = np.zeros(iterations)
        ber_sum_jointllr = np.zeros(iterations)
        # per-user BER (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere)
        ber_sum_user = [np.zeros(iterations) for _ in range(n_users)]
        ber_sum_deepsic_user = [np.zeros(iterations) for _ in range(n_users)]
        ber_sum_lmmse_user = [0] * n_users
        ber_sum_deeprx_user = [0] * n_users
        ber_sum_sphere_user = [0] * n_users

        if conf.mod_pilot> 0:
            num_bits_pilot = int(np.log2(conf.mod_pilot))
        else:
            num_bits_pilot = num_bits_data



        pilot_data_ratio = num_bits_pilot/num_bits_data

        escnn_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)  # For reseting the weights
        if conf.load_escnn_weights_tag:
            weights_load_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad', 'weights'))
            all_tag_matches = glob.glob(os.path.join(weights_load_dir, f'*_{conf.load_escnn_weights_tag}.pt'))
            if not all_tag_matches:
                raise FileNotFoundError(f"No saved ESCNN weights found for tag '{conf.load_escnn_weights_tag}' in {weights_load_dir}")
            desired_snr = resolve_load_weights_snr()
            weights_matches = [p for p in all_tag_matches if f'_SNR={desired_snr}_' in os.path.basename(p)]
            if not weights_matches:
                available_snrs = sorted({
                    os.path.basename(p).split('_SNR=')[1].split('_')[0]
                    for p in all_tag_matches if '_SNR=' in os.path.basename(p)})
                raise FileNotFoundError(
                    f"No saved ESCNN weights for tag '{conf.load_escnn_weights_tag}' at SNR={desired_snr}. "
                    f"Available SNRs for this tag: {available_snrs}. Set load_escnn_weights_snr_override to pick one explicitly.")
            best_weights_path = max(weights_matches, key=lambda p: os.path.getmtime(_long_path(p)))
            load_primary = resolve_load_weights_primary()
            if load_primary != conf.which_augment and conf.save_escnn_weights:
                # The save below names the file by this run's which_augment, so a cross-primary
                # model would later be picked up by 'auto' as if it were trained with that primary.
                raise ValueError(f"save_escnn_weights=True with a cross-primary load "
                                 f"(load_escnn_weights_primary={load_primary}, which_augment="
                                 f"{conf.which_augment}) would save under the wrong primary - "
                                 f"set save_escnn_weights: False for transferability runs.")
            check_weights_augment_match(best_weights_path, load_primary)
            warn_weights_clip_mismatch(best_weights_path, conf.clip_percentage_in_tx)
            escnn_trainer.load_weights(_long_path(best_weights_path))
            escnn_trainer.set_load_freeze(conf.escnn_load_freeze)
        if conf.run_tdfdcnn:
            tdfdcnn_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)  # For reseting the weights
        deepsice2e_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)
        deeprx_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)
        if run_deepsic:
            deepsic_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)

        if conf.run_deepsicmb:
            deepsicmb_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)

        if conf.run_deepstag:
            deepstag_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)

        if run_mhsa:
            mhsa_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)

        if conf.run_tdcnn:
            tdcnn_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)  # For reseting the weights

        if conf.run_tdfdcnn:
            tdfdcnn_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)  # For reseting the weights

        if conf.run_jointllr:
            jointllr_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)

        # chanestmode='dmrs' only carries real payload on DMRS_NUM_PAYLOAD_SYMB (12) of every
        # NUM_SYMB_PER_SLOT (14) slot symbols (2 go to the embedded DMRS - see
        # mimo_channel_dataset.py/coding/dmrs_pilots.py), so pilot_size/data_size must round to a
        # whole number of DMRS_NUM_PAYLOAD_SYMB-symbol slots instead of NUM_SYMB_PER_SLOT-symbol
        # ones, or MIMOChannel._transmit's interleave step raises. Same bit budget therefore spans
        # more slots (and more wall-clock-equivalent symbols) than an equal-sized legacy run.
        chanestmode = getattr(conf, 'chanestmode', 'legacy')
        payload_symb_per_slot = DMRS_NUM_PAYLOAD_SYMB if chanestmode == 'dmrs' else NUM_SYMB_PER_SLOT
        # mici_k: number of subcarriers MICI (detectors/mici) combines per detected symbol.
        # 1 = regular per-RE LMMSE. > 1 (odd) = MICI replaces LMMSE (chanestmode='dmrs' only: the
        # legacy LS-residual noise_var already contains the ICI, which MICI models explicitly).
        mici_k = int(getattr(conf, 'mici_k', 1))
        if mici_k > 1:
            if chanestmode != 'dmrs':
                raise ValueError(f"mici_k={mici_k} requires chanestmode='dmrs' (got '{chanestmode}')")
            if mici_k % 2 == 0:
                raise ValueError(f"mici_k={mici_k} must be odd (K = 2Q+1 subcarriers centered on the detected one)")
            print(f"[mici] MICI replaces LMMSE: K={mici_k} subcarriers per detected symbol, genie cfo={conf.cfo}",
                  flush=True)
        pilot_size = get_next_divisible(conf.pilot_size, num_bits_pilot * payload_symb_per_slot * 3) # The 3 is for the possible 64QAM->16QAM->QPSK
        pilot_chunk = int(pilot_size / num_bits_pilot)

        if getattr(conf, 'data_size', -1) > 0:
            data_size = get_next_divisible(conf.data_size, num_bits_data * payload_symb_per_slot * 3)
        else:
            data_size = get_next_divisible(conf.pilot_size*(conf.block_length_factor-1), num_bits_data * payload_symb_per_slot * 3)


        noise_var = 10 ** (-0.1 * snr_cur) * constellation_factor

        channel_dataset = ChannelModelDataset(block_length=conf.block_length,
                                              pilot_length=pilot_size,
                                              data_length=data_size,
                                              blocks_num=conf.blocks_num,
                                              num_res=conf.num_res,
                                              clip_percentage_in_tx=conf.clip_percentage_in_tx,
                                              cfo_and_iqmm_in_rx=conf.cfo_and_iqmm_in_rx,
                                              kernel_size=conf.kernel_size,
                                              n_users=n_users)

        (transmitted_words, received_words, received_words_ce, hs, s_orig_words, received_words_clean,
         h_est_words, noise_var_est_words, noise_var_thermal_words) = channel_dataset.__getitem__(
            noise_var_list=[noise_var], num_bits_pilot=num_bits_pilot, num_bits_data=num_bits_data, n_users
            =n_users, mod_data=mod_data, ldpc_k=ldpc_k, ldpc_n=ldpc_n)

        train_samples = int(pilot_size * TRAIN_PERCENTAGE / 100)
        val_samples = pilot_size - train_samples
        _check_output_name_lengths(chan_text, mod_text, train_samples, n_users, epochs, iterations,
                                   code_rate if conf.mcs > -1 else None, pilot_data_ratio, formatted_date)

        # detect sequentially
        for block_ind in range(conf.blocks_num):
            print('*' * 20)
            # get current word and channel
            tx, h, rx, rx_ce, s_orig, rx_clean = transmitted_words[block_ind], hs[block_ind], received_words[block_ind], \
                received_words_ce[block_ind], s_orig_words[block_ind], received_words_clean[block_ind]
            # chanestmode='dmrs' only: this block's per-symbol DMRS-derived H/noise_var (already
            # broadcast to rx's own symbol length - see MIMOChannel._transmit). None in legacy mode.
            H_dmrs_est = h_est_words[block_ind] if h_est_words is not None else None
            noise_var_dmrs_est = noise_var_est_words[block_ind] if noise_var_est_words is not None else None
            # Thermal-only sigma^2 (no genie ICI term) - MICI's noise variance (conf.mici_k > 1)
            noise_var_dmrs_thermal = noise_var_thermal_words[block_ind] if noise_var_thermal_words is not None else None

            NUM_SLOTS = int(s_orig.shape[0] / NUM_SYMB_PER_SLOT)
            # chanestmode='dmrs': this compensation already happened inside MIMOChannel._transmit,
            # on the full interleaved grid before DMRS rows were stripped (this block's own
            # per-symbol CP-relative indexing assumes a contiguous NUM_SYMB_PER_SLOT-per-slot
            # layout, which rx/s_orig no longer have once DMRS rows are gone - see
            # mimo_channel_dataset.py). Applying it again here would be both redundant and wrong.
            if conf.cfo != 0 and chanestmode != 'dmrs':
                # Compensate for CFO linear phase
                pointer = 0
                n = np.arange(int(NUM_SLOTS * NUM_SAMPLES_PER_SLOT))
                if GENIE_CFO:
                    cfo_est = conf.cfo
                    if block_ind == 0:
                        print(f"[cfo-comp] GENIE_CFO: using cfo_est=conf.cfo={cfo_est} (matches channel value)")
                else:
                    cfo_est_vect = np.zeros(n_users)
                    for user in range(n_users):
                        grad_sum = 0
                        for re in range(conf.num_res):
                            s_orig_pilot = s_orig[:pilot_chunk, user, re]
                            rx_pilot_ce_cur = rx_ce[user, :pilot_chunk, :, re]
                            cur_ce = 1 / s_orig_pilot.shape[0] * (s_orig_pilot[:, None].conj() / (
                                    torch.abs(s_orig_pilot[:, None]) ** 2) * rx_pilot_ce_cur)
                            cur_ce = cur_ce.cpu().numpy()
                            grad_sum = grad_sum + np.sum(np.sum(cur_ce[:-1, :] * np.conj(cur_ce[1:, :]), axis=0))
                        cfo_est_vect[user] = -np.angle(grad_sum) * FFT_size / (2 * np.pi * (FFT_size + CP))
                    cfo_est = np.mean(cfo_est_vect)

                cfo_phase = -2 * np.pi * cfo_est * n / FFT_size  # CFO phase shift
                cfo_comp_vect = np.array([])
                cp_length = FIRST_CP
                for ofdm_symbol in range(NUM_SYMB_PER_SLOT):
                    pointer += (cp_length + int(FFT_size / 2))
                    cfo_comp_vect = np.concatenate(
                        (cfo_comp_vect, np.array([np.exp(1j * cfo_phase[pointer])])))
                    pointer += int(FFT_size / 2)
                    cp_length = CP
                cfo_comp_vect = np.tile(cfo_comp_vect, NUM_SLOTS)

                for i in range(s_orig.shape[0]):
                    rx[i, :, :] = rx[i, :, :] * cfo_comp_vect[i]
                    rx_ce[:, i, :, :] = rx_ce[:, i, :, :] * cfo_comp_vect[i]

            if conf.plot_channel:
                colors = ['g', 'r', 'k', 'b', 'c', 'm', 'orange', 'purple']
                rx_np = rx.detach().cpu().numpy()             # [symbols, n_ants, REs]
                symbols_to_plot = [0, 1, 2, 3]
                fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6.4, 4.8))
                # Divide out user 0's transmitted symbols to recover clean H per RE
                rx_ce_np = rx_ce[0].detach().cpu().numpy()   # [symbols, n_ants, REs]
                s_orig_np = s_orig.detach().cpu().numpy()     # [symbols, users, REs]
                s0 = s_orig_np[:, 0, :]                      # [symbols, REs]
                h_np = rx_ce_np / s0[:, np.newaxis, :]       # [symbols, n_ants, REs]
                n_ants_plot = h_np.shape[1]
                for ant in range(n_ants_plot):
                    axes[0].plot(20 * np.log10(np.abs(h_np[0, ant, :])), '-',
                                 color=colors[ant % len(colors)], label=f'Ant {ant}')
                axes[0].set_xlabel('Subcarrier')
                axes[0].set_ylabel('Amp (dB)')
                axes[0].set_title(chan_text, fontsize=10)
                axes[0].legend(fontsize=7)
                axes[0].grid()

                for ant in range(n_ants_plot):
                    axes[1].plot(np.unwrap(np.angle(h_np[0, ant, :])), '-',
                                 color=colors[ant % len(colors)], label=f'Ant {ant}')
                axes[1].set_xlabel('Subcarrier')
                axes[1].set_ylabel('Phase (Rad)')
                axes[1].set_title(chan_text, fontsize=10)
                axes[1].legend(fontsize=7)
                axes[1].grid()
                fig.tight_layout()
                plt.show()

                # === Real part ===
                fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6.4, 4.8))
                axes[0].plot(np.real(rx_np[symbols_to_plot[0], 0, :]), '-o', color='g',
                             label=f'Symbol {symbols_to_plot[0]}')
                axes[0].plot(np.real(rx_np[symbols_to_plot[1], 0, :]), '-o', color='r',
                             label=f'Symbol {symbols_to_plot[1]}')
                axes[0].plot(np.real(rx_np[symbols_to_plot[2], 0, :]), '-o', color='k',
                             label=f'Symbol {symbols_to_plot[2]}')
                axes[0].plot(np.real(rx_np[symbols_to_plot[3], 0, :]), '-o', color='b',
                             label=f'Symbol {symbols_to_plot[3]}')
                axes[0].set_xlabel('Subcarrier')
                axes[0].set_ylabel('Real Part')
                axes[0].set_title(chan_text, fontsize=10)
                axes[0].legend()
                axes[0].grid()

                # === Imaginary part ===
                axes[1].plot(np.imag(rx_np[symbols_to_plot[0], 0, :]), '-o', color='g',
                             label=f'Symbol {symbols_to_plot[0]}')
                axes[1].plot(np.imag(rx_np[symbols_to_plot[1], 0, :]), '-o', color='r',
                             label=f'Symbol {symbols_to_plot[1]}')
                axes[1].plot(np.imag(rx_np[symbols_to_plot[2], 0, :]), '-o', color='k',
                             label=f'Symbol {symbols_to_plot[2]}')
                axes[1].plot(np.imag(rx_np[symbols_to_plot[3], 0, :]), '-o', color='b',
                             label=f'Symbol {symbols_to_plot[3]}')
                axes[1].set_xlabel('Subcarrier')
                axes[1].set_ylabel('Imaginary Part')
                axes[1].set_title(chan_text, fontsize=10)
                axes[1].legend()
                axes[1].grid()

                fig.tight_layout()
                plt.show()

                # === Signal diagnostics (frequency domain, after channel) ===
                rx_power = np.mean(np.abs(rx_np) ** 2)
                rx_std   = np.std(np.abs(rx_np))
                rx_mean  = np.mean(np.abs(rx_np))
                rx_power_db = 10 * np.log10(rx_power + 1e-12)
                print(f"[plot_channel] RX signal stats (freq domain, all symbols & ants & REs):")
                print(f"  channel_model = {conf.channel_model}")
                print(f"  SNR config    = {conf.snr} dB")
                print(f"  mean |rx|     = {rx_mean:.4f}")
                print(f"  std  |rx|     = {rx_std:.4f}")
                print(f"  power |rx|^2  = {rx_power:.4f}  ({rx_power_db:.2f} dB)")
                per_ant_powers = [np.mean(np.abs(rx_np[:, ant, :]) ** 2) for ant in range(rx_np.shape[1])]
                for ant, p in enumerate(per_ant_powers):
                    print(f"  Ant {ant}: power = {p:.4f}  ({10*np.log10(p+1e-12):.2f} dB)")
                avg_ant_power = np.mean(per_ant_powers)
                print(f"  Avg across ants: power = {avg_ant_power:.4f}  ({10*np.log10(avg_ant_power+1e-12):.2f} dB)")

            # Time domain processing:
            if conf.run_tdcnn:
                s_t_matrix = torch.zeros((NUM_SLOTS, 2 * conf.n_ants, FFT_size, NUM_SYMB_PER_SLOT), dtype=torch.float32)
                s_t_matrix_clean = torch.zeros_like(s_t_matrix)
                for ant in range(conf.n_ants):
                    for slot_num in range(NUM_SLOTS):
                        for ofdm_symbol in range(NUM_SYMB_PER_SLOT):
                            cur_index = slot_num * NUM_SYMB_PER_SLOT + ofdm_symbol
                            s_t = torch.fft.ifft(rx[cur_index, ant, :], n=FFT_size)
                            s_t_matrix[slot_num, 2*ant, :, ofdm_symbol] = torch.real(s_t)
                            s_t_matrix[slot_num, 2*ant+1, :, ofdm_symbol] = torch.imag(s_t)
                            s_t_clean = torch.fft.ifft(rx_clean[cur_index, ant, :], n=FFT_size)
                            s_t_matrix_clean[slot_num, 2*ant, :, ofdm_symbol] = torch.real(s_t_clean)
                            s_t_matrix_clean[slot_num, 2*ant+1, :, ofdm_symbol] = torch.imag(s_t_clean)

                if tdcnn_trainer.is_online_training:
                    s_t_matrix = s_t_matrix.to(DEVICE)
                    s_t_matrix_clean = s_t_matrix_clean.to(DEVICE)
                    train_loss_vect_tdcnn, val_loss_vect_tdcnn = tdcnn_trainer._online_training(
                        s_t_matrix_clean[:NUM_SLOTS//5], s_t_matrix[:NUM_SLOTS//5], num_bits_data, n_users, iterations, epochs, False, torch.empty(0))
                    with torch.no_grad():
                        s_t_matrix, _ = tdcnn_trainer._forward(s_t_matrix, num_bits_data,
                                                             n_users,
                                                             iterations,
                                                             torch.empty(0))

                for ant in range(conf.n_ants):
                    index = 0
                    for slot_num in range(NUM_SLOTS):
                        for ofdm_symbol in range(NUM_SYMB_PER_SLOT):
                            rx_t = s_t_matrix[slot_num, 2*ant, :, ofdm_symbol] + 1j * s_t_matrix[slot_num, 2*ant+1, :, ofdm_symbol]
                            rx_f = torch.fft.fft(rx_t, n=FFT_size)
                            rx[index, ant, :] = rx_f[:num_res]
                            index += 1


            # Interleave real and imaginary parts of Rx into a real tensor
            real_part = rx.real
            imag_part = rx.imag
            rx_real = torch.empty((rx.shape[0], rx.shape[1] * 2, rx.shape[2]), dtype=torch.float32)
            rx_real[:, 0::2, :] = real_part  # Real parts in even rows
            rx_real[:, 1::2, :] = imag_part  # Imaginary parts in odd rows

            # split words into data and pilot part
            tx_pilot, tx_data = tx[:pilot_size], tx[pilot_size:]
            rx_pilot, rx_data = rx_real[:pilot_chunk], rx_real[pilot_chunk:]

            rx_c = rx.cpu()  # rx_c is the rx in CPU
            llrs_mat_lmmse_for_aug = np.zeros((rx_c.shape[0], num_bits_pilot * n_users, num_res, 1))
            llrs_mat_sphere_for_aug = np.zeros((rx_c.shape[0], num_bits_pilot * n_users, num_res, 1))
            detected_word_lmmse_for_aug = np.zeros((int(rx_c.shape[0] * num_bits_pilot), n_users, num_res))
            detected_word_sphere_for_aug = np.zeros((int(rx_c.shape[0] * num_bits_pilot), n_users, num_res))
            time_ce = 0
            time_lmmse = 0
            time_sphere = 0

            # For JointLLR: collect channel estimates for all REs
            if conf.run_jointllr:
                H_all_res = torch.zeros((rx_c.shape[0], 2 * conf.n_ants * conf.n_users, num_res), dtype=torch.float32)

            # Per-user post-MRC SNR accumulator across REs (from LMMSE channel + noise estimates)
            total_snr_per_user_lin = np.zeros(conf.n_users, dtype=np.float64)

            # When escnn_use_primary_val_only is on, ESCNN trains only on the second half of pilots.
            # Skip LMMSE/Sphere LLR computation on the first half of pilots; the LLR arrays stay zero
            # there (already zero-initialised) and ESCNN's internal pvo filter discards them anyway.
            pvo_skip = bool(getattr(conf, 'escnn_use_primary_val_only', False))
            pilot_first_half = (pilot_chunk // 2) if pvo_skip else 0          # in OFDM symbols
            pilot_first_half_bits = pilot_first_half * num_bits_pilot         # in bits

            # TEMPORARY genie ICI variance, legacy CE path. Only with override_noise_var=True (genie
            # sigma^2, blind to ICI). With override_noise_var=False, LmmseEqualize's LS residual is
            # taken over random-data pilot symbols, so it already contains the ICI - adding it
            # again would double-count. (The dmrs path adds it in mimo_channel_dataset.py.)
            legacy_ext_nv = noise_var
            if chanestmode != 'dmrs' and conf.cfo != 0:
                if conf.override_noise_var:
                    H_all_ici = torch.stack([ChannelEstimate(rx_ce, s_orig, rx_ce.shape[1], re_i)
                                             for re_i in range(conf.num_res)], dim=0)
                    ici_nv_legacy = genie_ici_noise_var(H_all_ici, mod_data)
                    # Explicit genie sigma^2 as base: noise_var itself gets overwritten by
                    # LmmseEqualize's return below, so reusing it would re-add ICI on block 2+.
                    base_nv = 10 ** (-0.1 * snr_cur) * constellation_factor
                    legacy_ext_nv = base_nv + ici_nv_legacy
                    print(f"[genie-ici-nv] legacy SNR={snr_cur} cfo={conf.cfo} base_nv={base_nv:.4e} "
                          f"ici_nv={ici_nv_legacy:.4e} (ratio {ici_nv_legacy / max(base_nv, 1e-30):.2f})",
                          flush=True)
                else:
                    print(f"[genie-ici-nv] legacy SNR={snr_cur}: override_noise_var=False -> LS-residual "
                          f"noise_var already includes ICI, nothing added", flush=True)

            # for re in range(conf.num_res):
            for re in range(conf.num_res):
                if chanestmode == 'dmrs':
                    # Per-group DMRS CE, already broadcast to per-symbol shape by
                    # MIMOChannel._transmit (see coding/dmrs_pilots.py's lmmse_equalize_with_H
                    # per-symbol branch) - feeds LMMSE's reported metrics and ESCNN's
                    # augmentation input directly, no group-boundary loop needed here.
                    H_re = H_dmrs_est[:, re, :, :]
                    if mici_k > 1:
                        # MICI (windowed MMSE ICI suppression, detectors/mici) replaces LMMSE: same
                        # outputs, so everything downstream is unchanged. Thermal sigma^2 only - it
                        # models the ICI itself, the genie ICI term in noise_var_dmrs_est would double-count it.
                        equalized, postEqSINR = mici_equalize(H_dmrs_est, rx_c, noise_var_dmrs_thermal, re,
                                                              mod_data, mici_k)
                    else:
                        # MMSE-correct regularizer (sigma^2/Es) - see lmmse_equalize_mmse.
                        equalized, postEqSINR = lmmse_equalize_mmse(H_re, rx_c, noise_var_dmrs_est, re, mod_data)
                    H = H_re[0]                    # representative single matrix (constant within
                    noise_var = noise_var_dmrs_est[0]  # group 0) for Sphere/accumulator/debug below
                else:
                    H = torch.zeros((conf.n_ants, conf.n_users), dtype=rx_ce.dtype, device=rx_ce.device)
                    # Regular CE
                    equalized, postEqSINR, noise_var = LmmseEqualize(rx_ce, rx_c, s_orig, legacy_ext_nv, pilot_chunk, re, H)
                post_eq_sinr_sum += float(postEqSINR.mean().item())
                post_eq_sinr_count += 1
                # postEqSINR is per-user (legacy LmmseEqualize) or per-symbol (chanestmode='dmrs')
                # - slice it to match whichever equalized[...] slice each call gets, same as
                # LmmseDemod's own _sinr_multiplier does; a no-op slice in the legacy 1D case.
                postEqSINR_pilot = postEqSINR[pilot_first_half:pilot_chunk] if postEqSINR.dim() > 1 else postEqSINR
                postEqSINR_data = postEqSINR[pilot_chunk:] if postEqSINR.dim() > 1 else postEqSINR
                # Max-log LLR calibration (see LMMSE_MAXLOG_LLR_SCALE) - DMRS CE path only; the
                # legacy CE path keeps its original scaling.
                lmmse_llr_scale = LMMSE_MAXLOG_LLR_SCALE if chanestmode == 'dmrs' else 1.0
                LmmseDemod(equalized[pilot_first_half:pilot_chunk], postEqSINR_pilot, num_bits_pilot, re, llrs_mat_lmmse_for_aug[pilot_first_half:pilot_chunk, :, :, :],
                           detected_word_lmmse_for_aug[pilot_first_half_bits:pilot_size, :, :], 1, llr_scale=lmmse_llr_scale)
                LmmseDemod(equalized[pilot_chunk:], postEqSINR_data, num_bits_data, re, llrs_mat_lmmse_for_aug[pilot_chunk:, :, :, :],
                           detected_word_lmmse_for_aug[pilot_size:, :, :], pilot_data_ratio, llr_scale=lmmse_llr_scale)

                # Accumulate per-user post-MRC SNR for this RE:
                #   signal power = sum_ant |H[ant, user]|^2 ,  noise power = noise_var (per antenna)
                h_pwr_per_user = torch.sum(torch.abs(H) ** 2, dim=0).cpu().numpy()  # [n_users]
                nv = noise_var.item() if hasattr(noise_var, 'item') else float(noise_var)
                total_snr_per_user_lin += h_pwr_per_user / max(nv, 1e-30)

                # Per-RE LMMSE debug dump, gated to conf.save_loss_plot_snr (same whitelist used
                # elsewhere to keep this off the by-default full SNR sweep): at high SNR, additive
                # noise should be negligible, so |H| and the LS noise_var estimate here should
                # directly show whether a num_res-dependent issue is in the channel/estimate itself
                # (h_pwr_per_user or nv looking wrong/inconsistent across RE index) rather than in
                # detection/LDPC downstream.
                if snr_cur in getattr(conf, 'save_loss_plot_snr', []):
                    sinr_db = 10.0 * np.log10(max(float(postEqSINR.mean().item()), 1e-30))
                    print(f"[LMMSE-perRE] SNR={snr_cur} RE={re}/{conf.num_res} "
                          f"|H|^2={h_pwr_per_user.tolist()} noise_var_est={nv:.6g} "
                          f"postEqSINR_dB={sinr_db:.2f}", flush=True)

                # Store H for JointLLR detector (convert complex to real/imag interleaved).
                # JointLLR always gets the legacy genie CE, even under chanestmode='dmrs' (see
                # config.yaml) - recompute it separately here rather than reusing the dmrs H above.
                if conf.run_jointllr:
                    if chanestmode == 'dmrs':
                        H_jointllr = torch.zeros((conf.n_ants, conf.n_users), dtype=rx_ce.dtype, device=rx_ce.device)
                        LmmseEqualize(rx_ce, rx_c, s_orig, noise_var, pilot_chunk, re, H_jointllr)
                    else:
                        H_jointllr = H
                    H_cpu = H_jointllr.cpu()
                    # H is (n_ants, n_users) complex, convert to (2*n_ants*n_users) real
                    # Interleave real/imag: [Re(H[0,0]), Im(H[0,0]), Re(H[1,0]), Im(H[1,0]), ...]
                    H_real = torch.zeros(2 * conf.n_ants * conf.n_users, dtype=torch.float32)
                    for user in range(conf.n_users):
                        for ant in range(conf.n_ants):
                            idx = user * conf.n_ants * 2 + ant * 2
                            H_real[idx] = H_cpu[ant, user].real
                            H_real[idx + 1] = H_cpu[ant, user].imag
                    # Broadcast H to all symbols for this RE
                    H_all_res[:, :, re] = H_real.unsqueeze(0).expand(rx_c.shape[0], -1)

                if run_sphere and not (num_bits_pilot == 8 and conf.increase_prime_modulation == 0):
                    # Sphere's decoder does one QR decomposition for a whole call and reuses it
                    # across every symbol passed in - it has no per-symbol-H notion the way
                    # lmmse_equalize_with_H now does. Under chanestmode='dmrs', H already holds
                    # group 0's own DMRS estimate here (H_re[0], set above) - used for the whole
                    # block rather than restructuring every QAM-order Sphere variant below into a
                    # per-group loop.
                    H = H.cpu().numpy()
                    # When pvo_skip is on, sphere skips the first half of pilots; results go into the
                    # tail of the full-size output arrays, leaving zeros (initial value) up to pilot_first_half_bits.
                    sphere_rx = rx_c[pilot_first_half:, :, re].numpy()
                    # Full-size llr_out (zeros in skipped region, filled below with actual values for the rest)
                    llr_out = np.zeros((rx_c.shape[0] * num_bits_pilot, n_users))

                    if (not(conf.increase_prime_modulation) or (conf.which_augment == 'AUGMENT_LMMSE') or (num_bits_pilot == 2)) and conf.make_64QAM_16QAM_percentage != 50 \
                            and not (num_bits_pilot == 6 and not getattr(conf, 'sphere_full_64qam', False)):
                        # Standard sphere decoder - all bits
                        sphere_llr, detected_word_sphere_for_aug[pilot_first_half_bits:, :, re] = SphereDecoder(
                            H, sphere_rx, noise_var, conf.sphere_radius
                        )
                        llr_out[pilot_first_half_bits:, :] = sphere_llr
                    elif num_bits_pilot == 4:

                        # QPSK→16QAM: 2 bits → 4 bits
                        detected_word_sphere_for_aug[pilot_first_half_bits+1::2, :, re] = 0.5
                        llr_out_red, detected_word_sphere_for_aug[pilot_first_half_bits::2, :, re] = Sphere16qamEvenbits(
                            H,
                            sphere_rx,
                            noise_var=noise_var,
                            keep_bits=(0, 2),
                            init_expand=conf.sphere_radius  # OR whatever parameter you intended
                        )
                        llr_out[pilot_first_half_bits::2, :] = llr_out_red
                    elif num_bits_pilot == 6:
                        # 16QAM→64QAM: 4 bits → 6 bits
                        # Select sphere decoder based on sphere_64qam_mode
                        mode_64 = getattr(conf, 'sphere_64qam_mode', '0235')
                        # Sphere64qam* uses np.clip internally on values derived from
                        # noise_var, which fails if it's a CUDA tensor.
                        noise_var_f = float(noise_var)
                        # CBSD path (completion below). sphere_fast applies only here: reduced RBSD
                        # search (detectors/sphere/cbsd.py SPHERE_FAST_KW). The RBSD path
                        # (increase_prime_modulation=1) keeps the full search.
                        use_cbsd = (not(conf.increase_prime_modulation) or (conf.which_augment == 'AUGMENT_LMMSE')) \
                            and conf.make_64QAM_16QAM_percentage != 50
                        if use_cbsd and getattr(conf, 'sphere_fast', False):
                            rbsd_radius, rbsd_kw = SPHERE_FAST_RADIUS, SPHERE_FAST_KW
                        else:
                            rbsd_radius, rbsd_kw = conf.sphere_radius, {}
                        if mode_64 == '0134':
                            llr_out_4bits, hard_bits_4 = Sphere64qam0134(
                                H, sphere_rx, noise_var_f, rbsd_radius, **rbsd_kw
                            )
                            keep_bits = [0, 1, 3, 4]
                        elif mode_64 == '1245':
                            llr_out_4bits, hard_bits_4 = Sphere64qam1245(
                                H, sphere_rx, noise_var_f, rbsd_radius, **rbsd_kw
                            )
                            keep_bits = [1, 2, 4, 5]
                        else:
                            llr_out_4bits, hard_bits_4 = Sphere64qam0235(
                                H, sphere_rx, noise_var_f, rbsd_radius, **rbsd_kw
                            )
                            keep_bits = [0, 2, 3, 5]

                        # Expand from 4 bits to 6 bits per symbol (only over the sphere_rx symbols)
                        num_symbols_sub = llr_out_4bits.shape[0] // 4
                        llr_out_sub = np.zeros((num_symbols_sub * 6, n_users))
                        hard_out_sub = np.zeros((num_symbols_sub * 6, n_users))

                        for sym in range(num_symbols_sub):
                            i4_base = sym * 4
                            i6_base = sym * 6
                            # Set all 6 bits to unknown defaults
                            for b in range(6):
                                llr_out_sub[i6_base + b, :] = 0
                                hard_out_sub[i6_base + b, :] = 0.5
                            # Fill in the 4 decoded bits
                            for j, bit_idx in enumerate(keep_bits):
                                llr_out_sub[i6_base + bit_idx, :] = llr_out_4bits[i4_base + j, :]
                                hard_out_sub[i6_base + bit_idx, :] = hard_bits_4[i4_base + j, :]

                        if use_cbsd:
                            # 64QAM cases that used the full sphere before sphere_full_64qam (which is False here):
                            # CBSD = RBSD's 4 LLRs above, unchanged, plus classical max-log completion
                            # of the 2 dropped bits (detectors/sphere/cbsd.py)
                            llr_out_sub, hard_out_sub, _, _ = CBSD64qam(
                                H, sphere_rx, noise_var_f, conf.sphere_radius, mode=mode_64,
                                rbsd_out=(llr_out_4bits, hard_bits_4)
                            )
                        llr_out[pilot_first_half_bits:, :] = llr_out_sub
                        detected_word_sphere_for_aug[pilot_first_half_bits:, :, re] = hard_out_sub
                    elif num_bits_pilot == 8:
                        # 16QAM→256QAM: 4 bits → 8 bits
                        # Use Sphere256qamFourbits to calculate bits 0, 3, 4, 7
                        llr_out_4bits, hard_bits_4 = Sphere256qamFourbits(
                            H, sphere_rx, noise_var, conf.sphere_radius
                        )

                        # Expand from 4 bits to 8 bits per symbol (only over the sphere_rx symbols)
                        # fourbits output order: [b0, b3, b4, b7] per symbol
                        # 256QAM order:          [b0, b1, b2, b3, b4, b5, b6, b7] per symbol
                        num_symbols_sub = llr_out_4bits.shape[0] // 4
                        llr_out_sub = np.zeros((num_symbols_sub * 8, n_users), dtype=float)
                        hard_out_sub = np.zeros((num_symbols_sub * 8, n_users), dtype=float)

                        for sym in range(num_symbols_sub):
                            i4_base = sym * 4
                            i8_base = sym * 8

                            # Bit 0: from fourbits[0]
                            llr_out_sub[i8_base + 0, :] = llr_out_4bits[i4_base + 0, :]
                            hard_out_sub[i8_base + 0, :] = hard_bits_4[i4_base + 0, :]

                            # Bit 1: unknown
                            llr_out_sub[i8_base + 1, :] = 0.0
                            hard_out_sub[i8_base + 1, :] = 0.5

                            # Bit 2: unknown
                            llr_out_sub[i8_base + 2, :] = 0.0
                            hard_out_sub[i8_base + 2, :] = 0.5

                            # Bit 3: from fourbits[1]
                            llr_out_sub[i8_base + 3, :] = llr_out_4bits[i4_base + 1, :]
                            hard_out_sub[i8_base + 3, :] = hard_bits_4[i4_base + 1, :]

                            # Bit 4: from fourbits[2]
                            llr_out_sub[i8_base + 4, :] = llr_out_4bits[i4_base + 2, :]
                            hard_out_sub[i8_base + 4, :] = hard_bits_4[i4_base + 2, :]

                            # Bit 5: unknown
                            llr_out_sub[i8_base + 5, :] = 0.0
                            hard_out_sub[i8_base + 5, :] = 0.5

                            # Bit 6: unknown
                            llr_out_sub[i8_base + 6, :] = 0.0
                            hard_out_sub[i8_base + 6, :] = 0.5

                            # Bit 7: from fourbits[3]
                            llr_out_sub[i8_base + 7, :] = llr_out_4bits[i4_base + 3, :]
                            hard_out_sub[i8_base + 7, :] = hard_bits_4[i4_base + 3, :]

                        llr_out[pilot_first_half_bits:, :] = llr_out_sub
                        detected_word_sphere_for_aug[pilot_first_half_bits:, :, re] = hard_out_sub

                    else:
                        # Fallback for other bit configurations
                        sphere_llr, detected_word_sphere_for_aug[pilot_first_half_bits:, :, re] = SphereDecoder(
                            H, sphere_rx, noise_var, conf.sphere_radius
                        )
                        llr_out[pilot_first_half_bits:, :] = sphere_llr


                else:
                    llr_out = np.zeros((rx_c.shape[0] * num_bits_pilot, n_users))
                    detected_word_sphere_for_aug[:, :, re] = np.zeros((rx_c.shape[0] * num_bits_pilot, n_users))

                for user in range(n_users):
                    llrs_mat_sphere_for_aug[:, (user * num_bits_pilot):((user + 1) * num_bits_pilot), re, :] = -llr_out[:,
                                                                                                    user].reshape(
                        int(llr_out[:, user].shape[0] / num_bits_pilot), num_bits_pilot, 1)

                print(f"[{datetime.now().strftime('%H:%M:%S')}] [LMMSE] RE {re + 1}/{conf.num_res} done", flush=True)
                if run_sphere and not (num_bits_pilot == 8 and conf.increase_prime_modulation == 0):
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] [Sphere] RE {re + 1}/{conf.num_res} done", flush=True)

            # LMMSE post-MRC SNR per user (averaged over REs), from estimated H and noise_var
            avg_snr_per_user_lin = total_snr_per_user_lin / max(conf.num_res, 1)
            avg_snr_per_user_db = 10.0 * np.log10(np.maximum(avg_snr_per_user_lin, 1e-30))
            ts = datetime.now().strftime('%H:%M:%S')
            print(f"[{ts}] [LMMSE-SNR] post-MRC SNR per user (avg over {conf.num_res} REs):", flush=True)
            for _u in range(conf.n_users):
                print(f"[{ts}] [LMMSE-SNR]   user {_u}: {avg_snr_per_user_db[_u]:.2f} dB", flush=True)

            # Time measurements - currently not used
            # time_ce = time_ce / (conf.num_res-1) * conf.num_res
            # time_lmmse = time_lmmse / (conf.num_res-1) * conf.num_res
            # time_sphere = time_sphere / (conf.num_res-1) * conf.num_res

            llrs_mat_lmmse = llrs_mat_lmmse_for_aug[pilot_chunk:, :, :, :]
            llrs_mat_sphere = llrs_mat_sphere_for_aug[pilot_chunk:, :, :, :]
            if conf.which_augment == 'AUGMENT_SPHERE':
                probs_for_aug = torch.sigmoid(torch.tensor(llrs_mat_sphere_for_aug, dtype=torch.float32))
            elif conf.which_augment == 'AUGMENT_LMMSE':
                llrs_mat_lmmse_for_aug_c = llrs_mat_lmmse_for_aug.copy()
                if pilot_data_ratio == 1.5:
                    llrs_mat_lmmse_for_aug_c[pilot_chunk:, 2::3, :, :] *= -1

                probs_for_aug = torch.sigmoid(torch.tensor(llrs_mat_lmmse_for_aug_c, dtype=torch.float32))
            else:
                probs_for_aug = torch.tensor([], dtype=torch.float32)


            if run_deepsic:
                if deepsic_trainer.is_online_training:
                    train_loss_vect_deepsic, val_loss_vect_deepsic = deepsic_trainer._online_training(
                        tx_pilot, rx_pilot, num_bits_pilot, n_users, iterations, epochs, False, torch.empty(0))
                    detected_word_deepsic_list, llrs_mat_deepsic_list = deepsic_trainer._forward(rx_data, num_bits_pilot,
                                                                                                 n_users,
                                                                                                 iterations,
                                                                                                 torch.empty(0))
                    if conf.which_augment == 'AUGMENT_DEEPSIC':
                        _, llrs_mat_deepsic_pilot_list = deepsic_trainer._forward(rx_pilot, num_bits_pilot, n_users,
                                                                                  iterations, torch.empty(0))
                        probs_for_aug = torch.cat(
                            (torch.sigmoid(llrs_mat_deepsic_pilot_list[0]), torch.sigmoid(llrs_mat_deepsic_list[0])),
                            dim=0).cpu()
                        probs_for_aug = probs_for_aug.unsqueeze(-1)

            if run_deeprx:
                if deeprx_trainer.is_online_training:
                    train_loss_vect_deeprx, val_loss_vect_deeprx = deeprx_trainer._online_training(tx_pilot, rx_pilot,
                                                                                                   num_bits_pilot, n_users,
                                                                                                   iterations, epochs,
                                                                                                   False,
                                                                                                   torch.empty(0))
                    detected_word_deeprx, llrs_mat_deeprx = deeprx_trainer._forward(rx_data, num_bits_pilot, n_users,
                                                                                    iterations, torch.empty(0))
                    if conf.which_augment == 'AUGMENT_DEEPRX':
                        _, llrs_mat_deeprx_pilot = deeprx_trainer._forward(rx_pilot, num_bits_pilot, n_users, iterations,
                                                                           torch.empty(0))
                        probs_for_aug = torch.cat(
                            (torch.sigmoid(llrs_mat_deeprx_pilot), torch.sigmoid(llrs_mat_deeprx)), dim=0).cpu()

            tx_data_for_ber = tx_data
            weights_tag = None

            if deepsic_only and conf.save_escnn_weights:
                # DeepSIC-only checkpoint: same naming/tag scheme as ESCNN's below (the DSONLY augment
                # token comes from AUGMENT_SHORT_MAP), with only a 'deepsic' entry - what ekf.py's
                # load_frozen_augment_weights reads.
                corr_level = getattr(conf, 'spatial_correlation', 'none')
                weights_suffix = _build_escnn_filename_suffix(chan_text, mod_text, train_samples, n_users, epochs,
                                                               iterations, code_rate if conf.mcs > -1 else None,
                                                               pilot_data_ratio, corr_level)
                weights_tag = _escnn_weights_tag(weights_suffix + '_s=' + str(conf.channel_seed))
                _saved_weights_tag = weights_tag
                weights_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad', 'weights'))
                os.makedirs(_long_path(weights_dir), exist_ok=True)
                weights_filename = f"{weights_suffix}_s={conf.channel_seed}_SNR={conf.snr}_{weights_tag}.pt"
                weights_path = os.path.join(weights_dir, weights_filename)
                torch.save({'deepsic': deepsic_trainer.state_dict_for_save()}, _long_path(weights_path))
                print(f"[DeepSIC] saved weights (ONLY_DEEPSIC), tag={weights_tag} -> {weights_path}", flush=True)

            # online training main function
            if escnn_trainer.is_online_training and not deepsic_only:

                if conf.make_64QAM_16QAM_percentage == 50 and num_bits_pilot == 6:  # 64QAM special case
                    # Divide pilot_chunk into three equal parts
                    third_size = pilot_chunk // 3

                    # First third: skip_indices with ratio 3
                    indexes_first = skip_indices(int(num_bits_pilot*conf.n_users), 3)
                    probs_for_aug[:third_size, indexes_first, :, :] = 0.5

                    # Second third: skip_indices with ratio 1.5
                    indexes_second = skip_indices(int(num_bits_pilot*conf.n_users), 1.5)
                    probs_for_aug[third_size:2*third_size, indexes_second, :, :] = 0.5

                    # Third part: unchanged (full 64QAM), no modification needed

                elif not(conf.make_64QAM_16QAM_percentage == 50) and conf.make_64QAM_16QAM_percentage>0:
                    # Original logic for other percentages
                    indexes = skip_indices(int(num_bits_pilot*conf.n_users), pilot_data_ratio)
                    probs_for_aug[:int(pilot_chunk*conf.make_64QAM_16QAM_percentage/100), indexes, :, :] = 0.5

                escnn_frozen = bool(conf.load_escnn_weights_tag) and conf.escnn_load_freeze == "all"
                if not escnn_frozen:
                    # make_64QAM_16QAM_percentage == 100: every pilot is a lower-modulation pilot (QPSK
                    # for pilot_data_ratio 3, 16QAM for 1.5) inside the num_bits_pilot-bit structure, with
                    # the bits it doesn't carry forced to 1 in mimo_channel_dataset.py. Exclude those bits
                    # from the loss (no gradient), as pilot_third_bit_mask does for the 50% mix, so the
                    # network is trained only on the lower modulation. None (0%, 50%, other %) = unchanged.
                    real_bit_idx_pct = (relevant_indices(num_bits_pilot, pilot_data_ratio)
                                        if conf.make_64QAM_16QAM_percentage == 100 else None)
                    train_loss_vect, val_loss_vect = escnn_trainer._online_training(tx_pilot, rx_pilot, num_bits_pilot,
                                                                                    n_users, iterations, epochs, False,
                                                                                    probs_for_aug[:pilot_chunk], stage="base",
                                                                                    real_bit_idx=real_bit_idx_pct)
                else:
                    # Pure zero-shot transfer test: everything frozen, nothing to train
                    train_loss_vect, val_loss_vect = [], []

                if conf.use_film:
                    if not escnn_frozen:
                        train_loss_vect_film, val_loss_vect_film = escnn_trainer._online_training(tx_pilot, rx_pilot, num_bits_pilot,
                                                                                        n_users, iterations, epochs, False,
                                                                                        probs_for_aug[:pilot_chunk], stage="film")
                    else:
                        train_loss_vect_film, val_loss_vect_film = [], []

                if conf.save_escnn_weights:
                    corr_level = getattr(conf, 'spatial_correlation', 'none')
                    weights_suffix = _build_escnn_filename_suffix(chan_text, mod_text, train_samples, n_users, epochs,
                                                                   iterations, code_rate if conf.mcs > -1 else None,
                                                                   pilot_data_ratio, corr_level)
                    weights_tag = _escnn_weights_tag(weights_suffix + '_s=' + str(conf.channel_seed))
                    _saved_weights_tag = weights_tag
                    weights_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad', 'weights'))
                    os.makedirs(_long_path(weights_dir), exist_ok=True)
                    weights_filename = f"{weights_suffix}_s={conf.channel_seed}_SNR={conf.snr}_{weights_tag}.pt"
                    weights_path = os.path.join(weights_dir, weights_filename)
                    # DeepSIC/DeepRx's weights are specific to being used as the AUGMENT_DEEPSIC/
                    # AUGMENT_DEEPRX prior itself, so only bundle them in when they're the reason
                    # this checkpoint is being saved - not just because run_deepsic/run_deeprx
                    # also happen to be on for their own separately-reported baseline this run.
                    extra_state = {}
                    if run_deepsic and conf.which_augment == 'AUGMENT_DEEPSIC':
                        extra_state['deepsic'] = deepsic_trainer.state_dict_for_save()
                    if run_deeprx and conf.which_augment == 'AUGMENT_DEEPRX':
                        extra_state['deeprx'] = deeprx_trainer.state_dict_for_save()
                    # The EKF's starting P for these weights, from the symbols they were trained on (not the validation ones).
                    if getattr(conf, 'escnn_ekf_trp', False):
                        n_trn = int(pilot_chunk * TRAIN_PERCENTAGE / 100)
                        extra_state['ekf_p0'] = escnn_trainer.compute_ekf_p0(rx_pilot[:n_trn], num_bits_pilot, n_users,
                                                                             probs_for_aug[:n_trn])
                    escnn_trainer.save_weights(_long_path(weights_path), extra_state=extra_state or None)
                    extra_note = f" (+{'/'.join(extra_state)})" if extra_state else ""
                    print(f"[ESCNN] saved weights{extra_note}, tag={weights_tag} -> {weights_path}", flush=True)

                # Original behavior: inference on all data
                detected_word_list, llrs_mat_list = escnn_trainer._forward(rx_data, num_bits_pilot, n_users, iterations,
                                                                           probs_for_aug[pilot_chunk:])
                # Use full tx_data for BER calculation
                tx_data_for_ber = tx_data



            if conf.run_tdfdcnn:
                if tdfdcnn_trainer.is_online_training:

                    train_loss_vect_tdfdcnn, val_loss_vect_tdfdcnn = tdfdcnn_trainer._online_training(tx_pilot, rx_pilot, num_bits_pilot,
                                                                                    n_users, iterations, epochs, False,
                                                                                    probs_for_aug[:pilot_chunk])

                    detected_word_tdfdcnn_list, llrs_mat_tdfdcnn_list = tdfdcnn_trainer._forward(rx_data, num_bits_pilot, n_users, iterations,
                                                                           probs_for_aug[pilot_chunk:])


            if conf.run_e2e:
                if deepsice2e_trainer.is_online_training:
                    train_loss_vect_e2e, val_loss_vect_e2e = deepsice2e_trainer._online_training(tx_pilot, rx_pilot,
                                                                                                 num_bits_pilot, n_users,
                                                                                                 iters_e2e, epochs,
                                                                                                 False, torch.empty(0))
                    detected_word_e2e_list, llrs_mat_e2e_list = deepsice2e_trainer._forward(rx_data, num_bits_pilot, n_users,
                                                                                            iters_e2e, torch.empty(0))

            if conf.run_deepsicmb:
                if deepsicmb_trainer.is_online_training:
                    train_loss_vect_deepsicmb, val_loss_vect_deepsicmb = deepsicmb_trainer._online_training(
                        tx_pilot, rx_pilot, num_bits_pilot, n_users, iterations, epochs, False, torch.empty(0))
                    detected_word_deepsicmb_list, llrs_mat_deepsicmb_list = deepsicmb_trainer._forward(rx_data,
                                                                                                       num_bits_pilot,
                                                                                                       n_users,
                                                                                                       iterations,
                                                                                                       torch.empty(0))
            if conf.run_deepstag:
                if deepstag_trainer.is_online_training:
                    train_loss_vect_deepstag, val_loss_vect_deepstag = deepstag_trainer._online_training(
                        tx_pilot, rx_pilot, num_bits_pilot, n_users, iterations, epochs, False, torch.empty(0))
                    detected_word_deepstag_list, llrs_mat_deepstag_list = deepstag_trainer._forward(rx_data, num_bits_pilot,
                                                                                                    n_users,
                                                                                                    iterations,
                                                                                                    torch.empty(0))
            if run_mhsa:
                if mhsa_trainer.is_online_training:
                    train_loss_vect_mhsa, val_loss_vect_mhsa = mhsa_trainer._online_training(
                        tx_pilot, rx_pilot, num_bits_pilot, n_users, iterations, epochs, False, torch.empty(0))
                    detected_word_mhsa_list, llrs_mat_mhsa_list = mhsa_trainer._forward(rx_data, num_bits_pilot, n_users,
                                                                                        iterations, torch.empty(0))

            if conf.run_jointllr:
                if jointllr_trainer.is_online_training:
                    # Prepare H for pilot and data portions
                    H_pilot = H_all_res[:pilot_chunk]
                    H_data = H_all_res[pilot_chunk:]

                    train_loss_vect_jointllr, val_loss_vect_jointllr = jointllr_trainer._online_training(
                        tx_pilot, rx_pilot, H_pilot, num_bits_pilot, n_users, iterations, epochs, False,
                        probs_for_aug[:pilot_chunk])

                    detected_word_jointllr_list, llrs_mat_jointllr_list = jointllr_trainer._forward(
                        rx_data, H_data, num_bits_pilot, n_users, iterations, probs_for_aug[pilot_chunk:])

            # Save LLRs to HDF5
            if conf.save_llrs:
                grp = llr_h5_file.require_group(f"snr_{snr_cur}/block_{block_ind}")

                def _append_llrs(grp, name, data):
                    """Write data (numpy float16) into a resizable dataset, appending along axis 0."""
                    arr = np.asarray(data, dtype=np.float16)
                    if name not in grp:
                        grp.create_dataset(name, data=arr,
                                           maxshape=(None,) + arr.shape[1:],
                                           compression="gzip", compression_opts=4,
                                           chunks=True)
                    else:
                        ds = grp[name]
                        old = ds.shape[0]
                        ds.resize(old + arr.shape[0], axis=0)
                        ds[old:] = arr

                _append_llrs(grp, "lmmse", llrs_mat_lmmse)
                if run_sphere:
                    _append_llrs(grp, "sphere", llrs_mat_sphere)
                if run_deeprx:
                    _append_llrs(grp, "deeprx", llrs_mat_deeprx.cpu().numpy())
                for iteration in range(iterations):
                    if not deepsic_only:
                        _append_llrs(grp, f"escnn_iter{iteration}", llrs_mat_list[iteration].cpu().numpy())
                    if conf.run_tdfdcnn:
                        _append_llrs(grp, f"tdfdcnn_iter{iteration}", llrs_mat_tdfdcnn_list[iteration].cpu().numpy())
                    if run_deepsic:
                        _append_llrs(grp, f"deepsic_iter{iteration}", llrs_mat_deepsic_list[iteration].cpu().numpy())
                    if run_mhsa:
                        _append_llrs(grp, f"mhsa_iter{iteration}", llrs_mat_mhsa_list[iteration].cpu().numpy())
                    if conf.run_jointllr:
                        _append_llrs(grp, f"jointllr_iter{iteration}", llrs_mat_jointllr_list[iteration].cpu().numpy())
                llr_h5_file.flush()

            # CE Based
            rx_data_c = rx[pilot_chunk:].cpu()

            for re in range(conf.num_res):
                # Regular CE
                if pilot_data_ratio <= 1:
                    detected_word_lmmse = detected_word_lmmse_for_aug[pilot_size:, :, re]
                    detected_word_sphere = detected_word_sphere_for_aug[pilot_size:, :, re]
                else:
                    detected_word_lmmse = detected_word_lmmse_for_aug[pilot_size+relevant_indices(detected_word_lmmse_for_aug.shape[0]-pilot_size,pilot_data_ratio), :, re]
                    detected_word_sphere = detected_word_sphere_for_aug[pilot_size+relevant_indices(detected_word_sphere_for_aug.shape[0]-pilot_size,pilot_data_ratio), :, re]

                # Sphere:
                if conf.sphere_radius == 'inf':
                    radius = np.inf
                    modulator_text = 'MAP'
                else:
                    radius = float(conf.sphere_radius)
                    modulator_text = 'Sphere, Radius=' + str(conf.sphere_radius)

                # calculate accuracy
                target = tx_data_for_ber[:, :n_users, re]
                if not deepsic_only:  # ESCNN
                    for iteration in range(iterations):
                        if pilot_data_ratio <= 1:
                            detected_word_cur_re = detected_word_list[iteration][:, :, re, :]
                        else:
                            detected_word_cur_re = detected_word_list[iteration][:, relevant_indices(detected_word_list[iteration].shape[1],pilot_data_ratio), re, :]
                        detected_word_cur_re = detected_word_cur_re.squeeze(-1)
                        detected_word_cur_re = detected_word_cur_re.reshape(int(tx_data_for_ber.shape[0] / num_bits_data), n_users,
                                                                            num_bits_data).swapaxes(1, 2).reshape(
                            tx_data_for_ber.shape[0], n_users)

                        if pilot_data_ratio == 1.5:
                            detected_word_cur_re[1::2, :] = 1 - detected_word_cur_re[1::2, :]

                        if conf.ber_on_one_user >= 0:
                            ber = calculate_ber(detected_word_cur_re[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber = calculate_ber(detected_word_cur_re.cpu(), target.cpu(), num_bits_data)

                        ber_sum[iteration] += ber

                        for u in range(n_users):
                            ber_u = calculate_ber(detected_word_cur_re[:, u].unsqueeze(-1).cpu(),
                                                   target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                            ber_sum_user[u][iteration] += ber_u

                if conf.run_e2e:
                    for iteration in range(iters_e2e_disp):
                        detected_word_cur_re_e2e = detected_word_e2e_list[iteration][:, :, re]
                        detected_word_cur_re_e2e = detected_word_cur_re_e2e.squeeze(-1)
                        detected_word_cur_re_e2e = detected_word_cur_re_e2e.reshape(int(tx_data.shape[0] / num_bits_data),
                                                                                    n_users,
                                                                                    num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0],
                            n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_e2e = calculate_ber(
                                detected_word_cur_re_e2e[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_e2e = calculate_ber(detected_word_cur_re_e2e.cpu(), target.cpu(), num_bits_data)
                        ber_sum_e2e[iteration] += ber_e2e

                if conf.run_tdfdcnn:
                    for iteration in range(iterations):
                        detected_word_cur_re_tdfdcnn = detected_word_tdfdcnn_list[iteration][:, :, re]
                        detected_word_cur_re_tdfdcnn = detected_word_cur_re_tdfdcnn.squeeze(-1)
                        detected_word_cur_re_tdfdcnn = detected_word_cur_re_tdfdcnn.reshape(
                            int(tx_data.shape[0] / num_bits_data),
                            n_users,
                            num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0],
                            n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_tdfdcnn = calculate_ber(
                                detected_word_cur_re_tdfdcnn[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_tdfdcnn = calculate_ber(detected_word_cur_re_tdfdcnn.cpu(), target.cpu(), num_bits_data)
                        ber_sum_tdfdcnn[iteration] += ber_tdfdcnn


                if run_deeprx:
                    detected_word_cur_re_deeprx = detected_word_deeprx[:, :, re, :]
                    detected_word_cur_re_deeprx = detected_word_cur_re_deeprx.squeeze(-1)
                    detected_word_cur_re_deeprx = detected_word_cur_re_deeprx.reshape(int(tx_data.shape[0] / num_bits_data),
                                                                                      n_users, num_bits_data).swapaxes(1,
                                                                                                                  2).reshape(
                        tx_data.shape[0], n_users)
                    if conf.ber_on_one_user >= 0:
                        ber_deeprx = calculate_ber(
                            detected_word_cur_re_deeprx[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                            target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                    else:
                        ber_deeprx = calculate_ber(detected_word_cur_re_deeprx.cpu(), target.cpu(), num_bits_data)

                    for u in range(n_users):
                        ber_deeprx_u = calculate_ber(detected_word_cur_re_deeprx[:, u].unsqueeze(-1).cpu(),
                                                      target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                        ber_sum_deeprx_user[u] += ber_deeprx_u

                if run_deepsic:
                    for iteration in range(iterations):
                        detected_word_cur_re_deepsic = detected_word_deepsic_list[iteration][:, :, re]
                        detected_word_cur_re_deepsic = detected_word_cur_re_deepsic.squeeze(-1)
                        detected_word_cur_re_deepsic = detected_word_cur_re_deepsic.reshape(
                            int(tx_data.shape[0] / num_bits_data),
                            n_users,
                            num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0],
                            n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_deepsic = calculate_ber(
                                detected_word_cur_re_deepsic[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_deepsic = calculate_ber(detected_word_cur_re_deepsic.cpu(), target.cpu(), num_bits_data)
                        ber_sum_deepsic[iteration] += ber_deepsic

                        for u in range(n_users):
                            ber_deepsic_u = calculate_ber(detected_word_cur_re_deepsic[:, u].unsqueeze(-1).cpu(),
                                                           target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                            ber_sum_deepsic_user[u][iteration] += ber_deepsic_u

                if conf.run_deepsicmb:
                    for iteration in range(iterations):
                        detected_word_cur_re_deepsicmb = detected_word_deepsicmb_list[iteration][:, :, re]
                        detected_word_cur_re_deepsicmb = detected_word_cur_re_deepsicmb.squeeze(-1)
                        detected_word_cur_re_deepsicmb = detected_word_cur_re_deepsicmb.reshape(
                            int(tx_data.shape[0] / num_bits_data),
                            n_users, num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0], n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_deepsicmb = calculate_ber(
                                detected_word_cur_re_deepsicmb[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_deepsicmb = calculate_ber(detected_word_cur_re_deepsicmb.cpu(), target.cpu(), num_bits_data)
                        ber_sum_deepsicmb[iteration] += ber_deepsicmb

                if conf.run_deepstag:
                    for iteration in range(iterations * 2):
                        detected_word_cur_re_deepstag = detected_word_deepstag_list[iteration][:, :, re]
                        detected_word_cur_re_deepstag = detected_word_cur_re_deepstag.squeeze(-1)
                        detected_word_cur_re_deepstag = detected_word_cur_re_deepstag.reshape(
                            int(tx_data.shape[0] / num_bits_data),
                            n_users, num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0], n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_deepstag = calculate_ber(
                                detected_word_cur_re_deepstag[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_deepstag = calculate_ber(detected_word_cur_re_deepstag.cpu(), target.cpu(), num_bits_data)
                        ber_sum_deepstag[iteration] += ber_deepstag

                if run_mhsa:
                    for iteration in range(iterations):
                        detected_word_cur_re_mhsa = detected_word_mhsa_list[iteration][:, :, re]
                        detected_word_cur_re_mhsa = detected_word_cur_re_mhsa.squeeze(-1)
                        detected_word_cur_re_mhsa = detected_word_cur_re_mhsa.reshape(int(tx_data.shape[0] / num_bits_data),
                                                                                      n_users, num_bits_data).swapaxes(1,
                                                                                                                  2).reshape(
                            tx_data.shape[0], n_users)
                        if conf.ber_on_one_user >= 0:
                            ber_mhsa = calculate_ber(
                                detected_word_cur_re_mhsa[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_mhsa = calculate_ber(detected_word_cur_re_mhsa.cpu(), target.cpu(), num_bits_data)
                        ber_sum_mhsa[iteration] += ber_mhsa

                if conf.run_jointllr:
                    for iteration in range(iterations):
                        if pilot_data_ratio <= 1:
                            detected_word_cur_re_jointllr = detected_word_jointllr_list[iteration][:, :, re, :]
                        else:
                            detected_word_cur_re_jointllr = detected_word_jointllr_list[iteration][:, relevant_indices(detected_word_jointllr_list[iteration].shape[1], pilot_data_ratio), re, :]
                        detected_word_cur_re_jointllr = detected_word_cur_re_jointllr.squeeze(-1)
                        detected_word_cur_re_jointllr = detected_word_cur_re_jointllr.reshape(int(tx_data.shape[0] / num_bits_data),
                                                                                              n_users, num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0], n_users)

                        if pilot_data_ratio == 1.5:
                            detected_word_cur_re_jointllr[1::2, :] = 1 - detected_word_cur_re_jointllr[1::2, :]

                        if conf.ber_on_one_user >= 0:
                            ber_jointllr = calculate_ber(
                                detected_word_cur_re_jointllr[:, conf.ber_on_one_user].unsqueeze(-1).cpu(),
                                target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                        else:
                            ber_jointllr = calculate_ber(detected_word_cur_re_jointllr.cpu(), target.cpu(), num_bits_data)
                        ber_sum_jointllr[iteration] += ber_jointllr

                if conf.ber_on_one_user >= 0:
                    ber_lmmse = calculate_ber(
                        torch.from_numpy(detected_word_lmmse[:, conf.ber_on_one_user]).unsqueeze(-1),
                        target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                    if run_sphere:
                        ber_sphere = calculate_ber(
                            torch.from_numpy(detected_word_sphere[:, conf.ber_on_one_user]).unsqueeze(-1),
                            target[:, conf.ber_on_one_user].unsqueeze(-1).cpu(), num_bits_data)
                    ber_lmmse_user = [calculate_ber(torch.from_numpy(detected_word_lmmse[:, u]).unsqueeze(-1),
                                                     target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                                      for u in range(n_users)]
                    if run_sphere:
                        ber_sphere_user = [calculate_ber(torch.from_numpy(detected_word_sphere[:, u]).unsqueeze(-1),
                                                          target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                                           for u in range(n_users)]
                else:
                    if not(conf.increase_prime_modulation):
                        ber_lmmse = calculate_ber(torch.from_numpy(detected_word_lmmse), target.cpu(), num_bits_data)
                        if run_sphere:
                            ber_sphere = calculate_ber(torch.from_numpy(detected_word_sphere), target.cpu(), num_bits_data)
                        ber_lmmse_user = [calculate_ber(torch.from_numpy(detected_word_lmmse[:, u]).unsqueeze(-1),
                                                         target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                                          for u in range(n_users)]
                        if run_sphere:
                            ber_sphere_user = [calculate_ber(torch.from_numpy(detected_word_sphere[:, u]).unsqueeze(-1),
                                                              target[:, u].unsqueeze(-1).cpu(), num_bits_data)
                                               for u in range(n_users)]
                    else:
                        if num_bits_pilot == 4:
                            indices = relevant_indices(target.shape[0], 2)
                            num_bits_data_cur = 2
                        elif num_bits_pilot == 6:
                            mode_64 = getattr(conf, 'sphere_64qam_mode', '0235')
                            indices = relevant_indices(target.shape[0], 1.5, is_64qam=mode_64)
                            num_bits_data_cur = 4
                        elif num_bits_pilot == 8:
                            indices = relevant_indices(target.shape[0], 2, is_256qam=True)
                            num_bits_data_cur = 4
                        else:
                            # QPSK or other modulations: use all indices
                            indices = np.arange(target.shape[0])
                            num_bits_data_cur = num_bits_data

                        ber_lmmse = calculate_ber(torch.from_numpy(detected_word_lmmse[indices,:]), target[indices,:].cpu(), num_bits_data_cur)
                        if run_sphere:
                            ber_sphere = calculate_ber(torch.from_numpy(detected_word_sphere[indices,:]), target[indices,:].cpu(), num_bits_data_cur)
                        ber_lmmse_user = [calculate_ber(torch.from_numpy(detected_word_lmmse[indices, u]).unsqueeze(-1),
                                                         target[indices, u].unsqueeze(-1).cpu(), num_bits_data_cur)
                                          for u in range(n_users)]
                        if run_sphere:
                            ber_sphere_user = [calculate_ber(torch.from_numpy(detected_word_sphere[indices, u]).unsqueeze(-1),
                                                              target[indices, u].unsqueeze(-1).cpu(), num_bits_data_cur)
                                               for u in range(n_users)]

                if run_deeprx:
                    ber_sum_deeprx += ber_deeprx
                ber_sum_lmmse += ber_lmmse
                if run_sphere:
                    ber_sum_sphere += ber_sphere
                for u in range(n_users):
                    ber_sum_lmmse_user[u] += ber_lmmse_user[u]
                    if run_sphere:
                        ber_sum_sphere_user[u] += ber_sphere_user[u]

            # LDPC decoding
            bler_list = [None] * iterations
            bler_deepsic_list = [None] * iterations
            bler_tdfdcnn_list = [None] * iterations
            bler_mhsa_list = [None] * iterations
            bler_jointllr_list = [None] * iterations
            if conf.mcs > -1:
                # llrs_mat_lmmse = llrs_mat_lmmse * 0.0092
                if ldpc_k > 3824:
                    crc_length = 24
                else:
                    crc_length = 16
                codec = LDPC5GCodec(k=(ldpc_k + crc_length), n=ldpc_n)
                crc = CRC5GCodec(crc_length)
                for iteration in range(iterations):
                    llr_all_res = np.zeros((n_users, int(tx_data_for_ber.shape[0] * conf.num_res)))
                    llr_all_res_tdfdcnn = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_lmmse = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_sphere = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_deeprx = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_deepsic = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_mhsa = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    llr_all_res_jointllr = np.zeros((n_users, int(tx_data.shape[0] * conf.num_res)))
                    for re in range(conf.num_res):
                        # ESCNN
                        if not deepsic_only:
                            if pilot_data_ratio<=1:
                                llr_cur_re = llrs_mat_list[iteration][:, :, re, :]
                            else:
                                llr_cur_re = llrs_mat_list[iteration][:, relevant_indices(llrs_mat_list[iteration].shape[1],pilot_data_ratio), re, :]

                            if pilot_data_ratio == 1.5:
                                llr_cur_re[:, 1::2, :] *= -1

                            llr_cur_re = llr_cur_re.squeeze(-1)
                            llr_cur_re = llr_cur_re.reshape(int(tx_data_for_ber.shape[0] / num_bits_data), n_users,
                                                            num_bits_data).swapaxes(1, 2).reshape(
                                tx_data_for_ber.shape[0], n_users)
                            llr_all_res[:, re::conf.num_res] = llr_cur_re.swapaxes(0, 1).cpu()

                        # TDFDCNN
                        if conf.run_tdfdcnn:
                            llr_cur_re_tdfdcnn = llrs_mat_tdfdcnn_list[iteration][:, :, re, :]
                            llr_cur_re_tdfdcnn = llr_cur_re_tdfdcnn.squeeze(-1)
                            llr_cur_re_tdfdcnn = llr_cur_re_tdfdcnn.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                            num_bits_data).swapaxes(1, 2).reshape(
                                tx_data.shape[0], n_users)
                            llr_all_res_tdfdcnn[:, re::conf.num_res] = llr_cur_re_tdfdcnn.swapaxes(0, 1).cpu()

                        # lmmse
                        if pilot_data_ratio<=1:
                            llr_cur_re_lmmse = llrs_mat_lmmse[:, :, re, :]
                        else:
                            llr_cur_re_lmmse = llrs_mat_lmmse[:, relevant_indices(llrs_mat_lmmse.shape[1],pilot_data_ratio), re, :]
                        llr_cur_re_lmmse = llr_cur_re_lmmse.squeeze(-1)
                        llr_cur_re_lmmse = llr_cur_re_lmmse.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                    num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0], n_users)
                        llr_all_res_lmmse[:, re::conf.num_res] = llr_cur_re_lmmse.swapaxes(0, 1)

                        # Sphere
                        if pilot_data_ratio<=1:
                            llr_cur_re_sphere = llrs_mat_sphere[:, :, re, :]
                        else:
                            llr_cur_re_sphere = llrs_mat_sphere[:, relevant_indices(llrs_mat_sphere.shape[1],pilot_data_ratio), re, :]
                        llr_cur_re_sphere = llr_cur_re_sphere.squeeze(-1)
                        llr_cur_re_sphere = llr_cur_re_sphere.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                      num_bits_data).swapaxes(1, 2).reshape(
                            tx_data.shape[0], n_users)
                        llr_all_res_sphere[:, re::conf.num_res] = llr_cur_re_sphere.swapaxes(0, 1)

                        # DeepSIC
                        if run_deepsic:
                            llr_cur_re_deepsic = llrs_mat_deepsic_list[iteration][:, :, re]
                            llr_cur_re_deepsic = llr_cur_re_deepsic.squeeze(-1)
                            llr_cur_re_deepsic = llr_cur_re_deepsic.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                            num_bits_data).swapaxes(1, 2).reshape(
                                tx_data.shape[0], n_users)
                            llr_all_res_deepsic[:, re::conf.num_res] = llr_cur_re_deepsic.swapaxes(0, 1).cpu()

                        if run_mhsa:
                            llr_cur_re_mhsa = llrs_mat_mhsa_list[iteration][:, :, re]
                            llr_cur_re_mhsa = llr_cur_re_mhsa.squeeze(-1)
                            llr_cur_re_mhsa = llr_cur_re_mhsa.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                      num_bits_data).swapaxes(1, 2).reshape(
                                tx_data.shape[0], n_users)
                            llr_all_res_mhsa[:, re::conf.num_res] = llr_cur_re_mhsa.swapaxes(0, 1).cpu()

                        # JointLLR
                        if conf.run_jointllr:
                            if pilot_data_ratio <= 1:
                                llr_cur_re_jointllr = llrs_mat_jointllr_list[iteration][:, :, re, :]
                            else:
                                llr_cur_re_jointllr = llrs_mat_jointllr_list[iteration][:, relevant_indices(llrs_mat_jointllr_list[iteration].shape[1], pilot_data_ratio), re, :]

                            if pilot_data_ratio == 1.5:
                                llr_cur_re_jointllr[:, 1::2, :] *= -1

                            llr_cur_re_jointllr = llr_cur_re_jointllr.squeeze(-1)
                            llr_cur_re_jointllr = llr_cur_re_jointllr.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                              num_bits_data).swapaxes(1, 2).reshape(
                                tx_data.shape[0], n_users)
                            llr_all_res_jointllr[:, re::conf.num_res] = llr_cur_re_jointllr.swapaxes(0, 1).cpu()

                        # DeepRx
                        if run_deeprx:
                            llr_cur_re_deeprx = llrs_mat_deeprx[:, :, re, :]
                            llr_cur_re_deeprx = llr_cur_re_deeprx.squeeze(-1)
                            llr_cur_re_deeprx = llr_cur_re_deeprx.reshape(int(tx_data.shape[0] / num_bits_data), n_users,
                                                                          num_bits_data).swapaxes(1, 2).reshape(
                                tx_data.shape[0], n_users)
                            llr_all_res_deeprx[:, re::conf.num_res] = llr_cur_re_deeprx.swapaxes(0, 1).cpu()

                    num_slots = int(np.floor(llr_all_res.shape[1] / ldpc_n))
                    if num_slots == 0:
                        print(f"Warning: Not enough data for LDPC decoding (need {ldpc_n} bits, have {llr_all_res.shape[1]}). Skipping BLER calculation.")
                        break
                    crc_count = 0
                    crc_count_tdfdcnn = 0
                    crc_count_lmmse = 0
                    crc_count_sphere = 0
                    crc_count_deeprx = 0
                    crc_count_deepsic = 0
                    crc_count_mhsa = 0
                    crc_count_jointllr = 0
                    crc_count_user = [0] * n_users
                    crc_count_lmmse_user = [0] * n_users
                    crc_count_sphere_user = [0] * n_users
                    crc_count_deeprx_user = [0] * n_users
                    crc_count_deepsic_user = [0] * n_users
                    for slot in range(num_slots):
                        if not deepsic_only:   # ESCNN
                            decodedwords = codec.decode(llr_all_res[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out = crc.decode(decodedwords)
                            crc_fail = crc_fail_mask(decodedwords, crc_out)
                            crc_count += crc_fail.astype(int).sum()
                            for u in range(n_users):
                                crc_count_user[u] += int(crc_fail[u])
                        if conf.run_tdfdcnn:
                            decodedwords_tdfdcnn = codec.decode(llr_all_res_tdfdcnn[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_tdfdcnn = crc.decode(decodedwords_tdfdcnn)
                            crc_count_tdfdcnn += crc_fail_mask(decodedwords_tdfdcnn, crc_out_tdfdcnn).astype(int).sum()

                        decodedwords_lmmse = codec.decode(llr_all_res_lmmse[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                        crc_out_lmmse = crc.decode(decodedwords_lmmse)
                        crc_fail_lmmse = crc_fail_mask(decodedwords_lmmse, crc_out_lmmse)
                        crc_count_lmmse += crc_fail_lmmse.astype(int).sum()
                        for u in range(n_users):
                            crc_count_lmmse_user[u] += int(crc_fail_lmmse[u])
                        if run_sphere:
                            decodedwords_sphere = codec.decode(llr_all_res_sphere[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_sphere = crc.decode(decodedwords_sphere)
                            crc_fail_sphere = crc_fail_mask(decodedwords_sphere, crc_out_sphere)
                            crc_count_sphere += crc_fail_sphere.astype(int).sum()
                            for u in range(n_users):
                                crc_count_sphere_user[u] += int(crc_fail_sphere[u])
                        if run_deeprx:
                            decodedwords_deeprx = codec.decode(llr_all_res_deeprx[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_deeprx = crc.decode(decodedwords_deeprx)
                            crc_fail_deeprx = crc_fail_mask(decodedwords_deeprx, crc_out_deeprx)
                            crc_count_deeprx += crc_fail_deeprx.astype(int).sum()
                            for u in range(n_users):
                                crc_count_deeprx_user[u] += int(crc_fail_deeprx[u])
                        if run_deepsic:
                            decodedwords_deepsic = codec.decode(
                                llr_all_res_deepsic[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_deepsic = crc.decode(decodedwords_deepsic)
                            crc_fail_deepsic = crc_fail_mask(decodedwords_deepsic, crc_out_deepsic)
                            crc_count_deepsic += crc_fail_deepsic.astype(int).sum()
                            for u in range(n_users):
                                crc_count_deepsic_user[u] += int(crc_fail_deepsic[u])
                        if run_mhsa:
                            decodedwords_mhsa = codec.decode(llr_all_res_mhsa[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_mhsa = crc.decode(decodedwords_mhsa)
                            crc_count_mhsa += crc_fail_mask(decodedwords_mhsa, crc_out_mhsa).astype(int).sum()
                        if conf.run_jointllr:
                            decodedwords_jointllr = codec.decode(llr_all_res_jointllr[:, slot * ldpc_n:(slot + 1) * ldpc_n])
                            crc_out_jointllr = crc.decode(decodedwords_jointllr)
                            crc_count_jointllr += crc_fail_mask(decodedwords_jointllr, crc_out_jointllr).astype(int).sum()
                    if not deepsic_only:   # ESCNN
                        bler_list[iteration] = crc_count / (num_slots * n_users)
                        total_bler_list[iteration].append(bler_list[iteration])
                        for u in range(n_users):
                            total_bler_user_lists[u][iteration].append(crc_count_user[u] / num_slots)

                    if conf.run_tdfdcnn:
                        bler_tdfdcnn_list[iteration] = crc_count_tdfdcnn / (num_slots * n_users)
                        total_bler_tdfdcnn_list[iteration].append(bler_tdfdcnn_list[iteration])
                    else:
                        bler_tdfdcnn_list[iteration] = 0
                        total_bler_tdfdcnn_list[iteration].append(bler_tdfdcnn_list[iteration])

                    if run_deepsic:
                        bler_deepsic_list[iteration] = crc_count_deepsic / (num_slots * n_users)
                        total_bler_deepsic_list[iteration].append(bler_deepsic_list[iteration])
                        for u in range(n_users):
                            total_bler_deepsic_user_lists[u][iteration].append(crc_count_deepsic_user[u] / num_slots)
                    else:
                        bler_deepsic_list[iteration] = 0
                        total_bler_deepsic_list[iteration].append(bler_deepsic_list[iteration])
                        for u in range(n_users):
                            total_bler_deepsic_user_lists[u][iteration].append(0)

                    if run_mhsa:
                        bler_mhsa_list[iteration] = crc_count_mhsa / (num_slots * n_users)
                        total_bler_mhsa_list[iteration].append(bler_mhsa_list[iteration])
                    else:
                        bler_mhsa_list[iteration] = 0
                        total_bler_mhsa_list[iteration].append(bler_mhsa_list[iteration])

                    if conf.run_jointllr:
                        bler_jointllr_list[iteration] = crc_count_jointllr / (num_slots * n_users)
                        total_bler_jointllr_list[iteration].append(bler_jointllr_list[iteration])
                    else:
                        bler_jointllr_list[iteration] = 0
                        total_bler_jointllr_list[iteration].append(bler_jointllr_list[iteration])

                    if iteration == 0:
                        bler_lmmse = crc_count_lmmse / (num_slots * n_users)
                        total_bler_lmmse.append(bler_lmmse)
                        for u in range(n_users):
                            total_bler_lmmse_user[u].append(crc_count_lmmse_user[u] / num_slots)
                        if run_sphere:
                            bler_sphere = crc_count_sphere / (num_slots * n_users)
                            total_bler_sphere.append(bler_sphere)
                            for u in range(n_users):
                                total_bler_sphere_user[u].append(crc_count_sphere_user[u] / num_slots)
                        else:
                            bler_sphere = 0
                            total_bler_sphere.append(bler_sphere)
                            for u in range(n_users):
                                total_bler_sphere_user[u].append(0)

                        if run_deeprx:
                            bler_deeprx = crc_count_deeprx / (num_slots * n_users)
                            total_bler_deeprx.append(bler_deeprx)
                            for u in range(n_users):
                                total_bler_deeprx_user[u].append(crc_count_deeprx_user[u] / num_slots)
                        else:
                            bler_deeprx = 0
                            total_bler_deeprx.append(bler_deeprx)
                            for u in range(n_users):
                                total_bler_deeprx_user[u].append(0)

                    # MI from the same LLRs that go to the LDPC decoder.
                    # llr_all_res_* already have each detector's correct slice/flip applied.
                    if conf.calc_mi:
                        if iteration == 0:
                            tx_aligned = tx_data.cpu().numpy().transpose(1, 0, 2).reshape(n_users, -1)
                            tx_aligned_for_ber = tx_data_for_ber.cpu().numpy().transpose(1, 0, 2).reshape(n_users, -1)

                        if not deepsic_only:   # ESCNN
                            mi = calc_mi_from_ldpc(tx_aligned_for_ber, llr_all_res)
                            total_mi_list[iteration].append(mi)
                            for u in range(n_users):
                                mi_u = calc_mi_from_ldpc(tx_aligned_for_ber, llr_all_res, user_idx=u)
                                total_mi_user_lists[u][iteration].append(mi_u)

                        if run_deepsic:
                            mi_deepsic = calc_mi_from_ldpc(tx_aligned, llr_all_res_deepsic)
                            total_mi_deepsic_list[iteration].append(mi_deepsic)
                            for u in range(n_users):
                                mi_deepsic_u = calc_mi_from_ldpc(tx_aligned, llr_all_res_deepsic, user_idx=u)
                                total_mi_deepsic_user_lists[u][iteration].append(mi_deepsic_u)

                        if iteration == 0:
                            mi_lmmse = calc_mi_from_ldpc(tx_aligned, llr_all_res_lmmse)
                            total_mi_lmmse.append(mi_lmmse)
                            for u in range(n_users):
                                total_mi_lmmse_user[u].append(calc_mi_from_ldpc(tx_aligned, llr_all_res_lmmse, user_idx=u))
                            if run_sphere:
                                mi_sphere = calc_mi_from_ldpc(tx_aligned, llr_all_res_sphere)
                                for u in range(n_users):
                                    total_mi_sphere_user[u].append(calc_mi_from_ldpc(tx_aligned, llr_all_res_sphere, user_idx=u))
                            else:
                                mi_sphere = 0
                                for u in range(n_users):
                                    total_mi_sphere_user[u].append(0)
                            total_mi_sphere.append(mi_sphere)
                            if run_deeprx:
                                mi_deeprx = calc_mi_from_ldpc(tx_aligned, llr_all_res_deeprx)
                                total_mi_deeprx.append(mi_deeprx)
                                for u in range(n_users):
                                    total_mi_deeprx_user[u].append(calc_mi_from_ldpc(tx_aligned, llr_all_res_deeprx, user_idx=u))
                            else:
                                mi_deeprx = 0
                                for u in range(n_users):
                                    total_mi_deeprx_user[u].append(0)

                    # ECE from the same LLRs that go to the LDPC decoder (mirrors the MI block above).
                    if getattr(conf, 'calc_ece', False):
                        if iteration == 0:
                            tx_aligned = tx_data.cpu().numpy().transpose(1, 0, 2).reshape(n_users, -1)
                            tx_aligned_for_ber = tx_data_for_ber.cpu().numpy().transpose(1, 0, 2).reshape(n_users, -1)

                        if not deepsic_only:   # ESCNN
                            total_ece_list[iteration].append(calc_ece_from_ldpc(tx_aligned_for_ber, llr_all_res))
                            for u in range(n_users):
                                total_ece_user_lists[u][iteration].append(calc_ece_from_ldpc(tx_aligned_for_ber, llr_all_res, user_idx=u))

                        if run_deepsic:
                            total_ece_deepsic_list[iteration].append(calc_ece_from_ldpc(tx_aligned, llr_all_res_deepsic))
                            for u in range(n_users):
                                total_ece_deepsic_user_lists[u][iteration].append(calc_ece_from_ldpc(tx_aligned, llr_all_res_deepsic, user_idx=u))

                        if iteration == 0:
                            total_ece_lmmse.append(calc_ece_from_ldpc(tx_aligned, llr_all_res_lmmse))
                            for u in range(n_users):
                                total_ece_lmmse_user[u].append(calc_ece_from_ldpc(tx_aligned, llr_all_res_lmmse, user_idx=u))
                            if run_sphere:
                                total_ece_sphere.append(calc_ece_from_ldpc(tx_aligned, llr_all_res_sphere))
                                for u in range(n_users):
                                    total_ece_sphere_user[u].append(calc_ece_from_ldpc(tx_aligned, llr_all_res_sphere, user_idx=u))
                            else:
                                total_ece_sphere.append(0)
                                for u in range(n_users):
                                    total_ece_sphere_user[u].append(0)
                            if run_deeprx:
                                total_ece_deeprx.append(calc_ece_from_ldpc(tx_aligned, llr_all_res_deeprx))
                                for u in range(n_users):
                                    total_ece_deeprx_user[u].append(calc_ece_from_ldpc(tx_aligned, llr_all_res_deeprx, user_idx=u))
                            else:
                                total_ece_deeprx.append(0)
                                for u in range(n_users):
                                    total_ece_deeprx_user[u].append(0)


            else:
                for iteration in range(iterations):
                    if not deepsic_only:
                        bler_list[iteration] = 0
                        total_bler_list[iteration].append(0)
                    bler_deepsic_list[iteration] = 0
                    total_bler_deepsic_list[iteration].append(0)
                    total_bler_tdfdcnn_list[iteration].append(0)
                    total_bler_mhsa_list[iteration].append(0)
                    total_bler_jointllr_list[iteration].append(0)
                    for u in range(n_users):
                        if not deepsic_only:
                            total_bler_user_lists[u][iteration].append(0)
                        total_bler_deepsic_user_lists[u][iteration].append(0)
                bler_lmmse = 0
                total_bler_lmmse.append(0)
                total_bler_sphere.append(0)
                total_bler_deeprx.append(0)
                for u in range(n_users):
                    total_bler_lmmse_user[u].append(0)
                    total_bler_sphere_user[u].append(0)
                    total_bler_deeprx_user[u].append(0)

            if conf.calc_mi:
                if conf.mcs <= -1:
                    # No LDPC: fall back to calc_mi on raw llrs_mat_*.
                    # NB: calc_mi's internal slice+flip uses ESCNN convention,
                    # which is incorrect for LMMSE/Sphere when
                    # make_64QAM_16QAM_percentage=50 with pilot_data_ratio==1.5.
                    # The mcs > -1 path above avoids this by reading llr_all_res_*.
                    for iteration in range(iterations if not deepsic_only else 0):   # ESCNN
                        mi = calc_mi(tx_data_for_ber.cpu(), llrs_mat_list[iteration].cpu(), num_bits_data, n_users, num_res)
                        total_mi_list[iteration].append(mi)
                        for u in range(n_users):
                            mi_u = calc_mi(tx_data_for_ber.cpu(), llrs_mat_list[iteration].cpu(), num_bits_data, n_users, num_res, user_idx=u)
                            total_mi_user_lists[u][iteration].append(mi_u)
                    if run_deeprx:
                        mi_deeprx = calc_mi(tx_data.cpu(), llrs_mat_deeprx.cpu(), num_bits_data, n_users, num_res)
                        total_mi_deeprx.append(mi_deeprx)
                        for u in range(n_users):
                            total_mi_deeprx_user[u].append(calc_mi(tx_data.cpu(), llrs_mat_deeprx.cpu(), num_bits_data, n_users, num_res, user_idx=u))
                    else:
                        mi_deeprx = 0
                        for u in range(n_users):
                            total_mi_deeprx_user[u].append(0)
                    if run_deepsic:
                        for iteration in range(iterations):
                            llrs_deepsic_4d = llrs_mat_deepsic_list[iteration].cpu().unsqueeze(-1)
                            mi_deepsic = calc_mi(tx_data.cpu(), llrs_deepsic_4d, num_bits_data, n_users, num_res)
                            total_mi_deepsic_list[iteration].append(mi_deepsic)
                            for u in range(n_users):
                                mi_deepsic_u = calc_mi(tx_data.cpu(), llrs_deepsic_4d, num_bits_data, n_users, num_res, user_idx=u)
                                total_mi_deepsic_user_lists[u][iteration].append(mi_deepsic_u)
                    else:
                        mi_deepsic = 0
                    mi_lmmse = calc_mi(tx_data.cpu(), torch.tensor(llrs_mat_lmmse), num_bits_data, n_users, num_res)
                    total_mi_lmmse.append(mi_lmmse)
                    for u in range(n_users):
                        total_mi_lmmse_user[u].append(calc_mi(tx_data.cpu(), torch.tensor(llrs_mat_lmmse), num_bits_data, n_users, num_res, user_idx=u))
                    if run_sphere:
                        mi_sphere = calc_mi(tx_data.cpu(), torch.tensor(llrs_mat_sphere), num_bits_data, n_users, num_res)
                        for u in range(n_users):
                            total_mi_sphere_user[u].append(calc_mi(tx_data.cpu(), torch.tensor(llrs_mat_sphere), num_bits_data, n_users, num_res, user_idx=u))
                    else:
                        mi_sphere = 0
                        for u in range(n_users):
                            total_mi_sphere_user[u].append(0)
                    total_mi_sphere.append(mi_sphere)
                else:
                    # mcs > -1: MI for LDPC detectors was computed inside the iteration loop
                    # using the same LLRs the decoder consumes. Just set defaults for unrun ones.
                    if not run_deeprx:
                        mi_deeprx = 0
                    if not run_deepsic:
                        mi_deepsic = 0
                    if not run_sphere:
                        mi_sphere = 0
                # e2e: always uses calc_mi (no LDPC array path for it)
                for iteration in range(iters_e2e_disp):
                    if conf.run_e2e:
                        mi_e2e = calc_mi(tx_data.cpu(), llrs_mat_e2e_list[iteration].cpu(), num_bits_data, n_users, num_res)
                    else:
                        mi_e2e = 0
                    total_mi_e2e_list[iteration].append(mi_e2e)
            else:
                mi = 0
                mi_e2e = 0
                mi_deeprx = 0
                mi_deepsic = 0
                mi_lmmse = 0
                mi_sphere = 0

            ber_list = [None] * iterations
            mu_postsinr = post_eq_sinr_sum / max(post_eq_sinr_count, 1)
            mu_genie = (10 ** (snr_cur / 10.0)) * conf.n_ants
            _nll_mode = getattr(conf, 'llr_nll_mode', 'none')
            _use_genie = _nll_mode.endswith('_genie')
            _use_data = _nll_mode.endswith('_data')
            mean_sinr = None if _use_data else (mu_genie if _use_genie else mu_postsinr)
            if _nll_mode != 'none':
                mu_genie_db = 10 * np.log10(max(mu_genie, 1e-30))
                mu_postsinr_db = 10 * np.log10(max(mu_postsinr, 1e-30))
                if _use_data:
                    print(f'[NLL mu] genie={mu_genie:.2f} ({mu_genie_db:.1f}dB)  postEqSINR={mu_postsinr:.2f} ({mu_postsinr_db:.1f}dB)  using=data (estimated per detector)')
                else:
                    mean_sinr_db = 10 * np.log10(max(mean_sinr, 1e-30))
                    _mu_src = 'genie' if _use_genie else 'postsinr'
                    print(f'[NLL mu] genie={mu_genie:.2f} ({mu_genie_db:.1f}dB)  postEqSINR={mu_postsinr:.2f} ({mu_postsinr_db:.1f}dB)  using={mean_sinr:.2f} ({mean_sinr_db:.1f}dB) ({_mu_src})')
            _use_nll = _nll_mode != 'none'
            def _nll(mat):
                v = calc_llr_nll(mat, fixed_mu=mean_sinr)
                return v.get('fitted', v.get('consistent', v.get('gfmi', None))) if v else None

            nll_list = [None] * iterations
            for iteration in range(iterations if not deepsic_only else 0):   # ESCNN
                # ber_list[iteration] = ber_sum[iteration] / (num_res - 2*conf.kernel_size)
                ber_list[iteration] = ber_sum[iteration] / num_res
                total_ber_list[iteration].append(ber_list[iteration])
                for u in range(n_users):
                    total_ber_user_lists[u][iteration].append(ber_sum_user[u][iteration] / num_res)
                nll_list[iteration] = _nll(llrs_mat_list[iteration])
                total_nll_list[iteration].append(nll_list[iteration])

            ber_e2e_list = [None] * iters_e2e_disp
            for iteration in range(iters_e2e_disp):
                ber_e2e_list[iteration] = ber_sum_e2e[iteration] / num_res
                total_ber_e2e_list[iteration].append(ber_e2e_list[iteration])

            ber_lmmse = ber_sum_lmmse / num_res
            ber_sphere = ber_sum_sphere / num_res
            ber_deeprx = ber_sum_deeprx / num_res

            ber_tdfdcnn_list = [None] * iterations
            for iteration in range(iterations):
                ber_tdfdcnn_list[iteration] = ber_sum_tdfdcnn[iteration] / num_res
                total_ber_tdfdcnn_list[iteration].append(ber_tdfdcnn_list[iteration])

            ber_deepsic_list = [None] * iterations
            for iteration in range(iterations):
                # ber_deepsic_list[iteration] = ber_sum_deepsic[iteration]  / (num_res - 2*conf.kernel_size)
                ber_deepsic_list[iteration] = ber_sum_deepsic[iteration] / num_res
                total_ber_deepsic_list[iteration].append(ber_deepsic_list[iteration])
                for u in range(n_users):
                    total_ber_deepsic_user_lists[u][iteration].append(ber_sum_deepsic_user[u][iteration] / num_res)

            ber_deepsicmb_list = [None] * iterations
            for iteration in range(iterations):
                # ber_deepsicmb_list[iteration] = ber_sum_deepsicmb[iteration]  / (num_res - 2*conf.kernel_size)
                ber_deepsicmb_list[iteration] = ber_sum_deepsicmb[iteration] / num_res
                total_ber_deepsicmb_list[iteration].append(ber_deepsicmb_list[iteration])

            ber_deepstag_list = [None] * iterations * 2
            for iteration in range(iterations * 2):
                # ber_deepstag_list[iteration] = ber_sum_deepstag[iteration]  / (num_res - 2*conf.kernel_size)
                ber_deepstag_list[iteration] = ber_sum_deepstag[iteration] / num_res
                total_ber_deepstag_list[iteration].append(ber_deepstag_list[iteration])

            ber_mhsa_list = [None] * iterations
            for iteration in range(iterations):
                ber_mhsa_list[iteration] = ber_sum_mhsa[iteration] / num_res
                total_ber_mhsa_list[iteration].append(ber_mhsa_list[iteration])

            ber_jointllr_list = [None] * iterations
            for iteration in range(iterations):
                ber_jointllr_list[iteration] = ber_sum_jointllr[iteration] / num_res
                total_ber_jointllr_list[iteration].append(ber_jointllr_list[iteration])

            total_ber_deeprx.append(ber_deeprx)
            total_ber_lmmse.append(ber_lmmse)
            total_ber_sphere.append(ber_sphere)
            for u in range(n_users):
                total_ber_lmmse_user[u].append(ber_sum_lmmse_user[u] / num_res)
                if run_deeprx:
                    total_ber_deeprx_user[u].append(ber_sum_deeprx_user[u] / num_res)
                if run_sphere:
                    total_ber_sphere_user[u].append(ber_sum_sphere_user[u] / num_res)

            # --- NLL per block (for all detectors) ---
            nll_lmmse = _nll(llrs_mat_lmmse)
            nll_deeprx = _nll(llrs_mat_deeprx) if run_deeprx else None
            nll_sphere = _nll(llrs_mat_sphere) if run_sphere else None
            nll_deepsic  = [_nll(llrs_mat_deepsic_list[i])  for i in range(iterations)] if run_deepsic else []
            nll_deepsicmb= [_nll(llrs_mat_deepsicmb_list[i]) for i in range(iterations)] if conf.run_deepsicmb else []
            nll_deepstag = [_nll(llrs_mat_deepstag_list[i]) for i in range(iterations*2)] if conf.run_deepstag else []
            nll_mhsa     = [_nll(llrs_mat_mhsa_list[i])    for i in range(iterations)] if run_mhsa else []
            nll_jointllr = [_nll(llrs_mat_jointllr_list[i]) for i in range(iterations)] if conf.run_jointllr else []
            nll_e2e      = [_nll(llrs_mat_e2e_list[i])      for i in range(iters_e2e_disp)] if conf.run_e2e else []
            total_nll_lmmse.append(nll_lmmse)
            total_nll_deeprx.append(nll_deeprx)
            total_nll_sphere.append(nll_sphere)
            for i in range(iterations):
                if run_deepsic:       total_nll_deepsic_list[i].append(nll_deepsic[i])
                if conf.run_deepsicmb: total_nll_deepsicmb_list[i].append(nll_deepsicmb[i])
                if run_mhsa:          total_nll_mhsa_list[i].append(nll_mhsa[i])
                if conf.run_jointllr:  total_nll_jointllr_list[i].append(nll_jointllr[i])
            for i in range(iterations * 2):
                if conf.run_deepstag: total_nll_deepstag_list[i].append(nll_deepstag[i])
            for i in range(iters_e2e_disp):
                if conf.run_e2e:      total_nll_e2e_list[i].append(nll_e2e[i])

            def _val(nll_val, ber_val):
                return float(nll_val) if (_use_nll and nll_val is not None) else float(ber_val)

            print(f'SNR={snr_cur}dB, Final SNR={Final_SNR}dB')
            if not deepsic_only:
                print(f'current ESCNN: {block_ind, _val(nll_list[iterations - 1], ber_list[iterations - 1]), mi}')
            if conf.mcs > -1 and not deepsic_only:
                _mi_status = 'HEALTHY' if mi >= mi_healthy_threshold else 'LOW'
                print(f'current ESCNN BLER: {block_ind, float(bler_list[iterations - 1]), mi} '
                      f'[MI {_mi_status}: target={mi_healthy_threshold:.3f} (code_rate={code_rate:.3f}+margin={mi_healthy_margin:.3f})]')
            if conf.run_e2e:
                print(f'curr DeepSICe2e: {block_ind, _val(nll_e2e[iters_e2e_disp-1], ber_e2e_list[iters_e2e_disp - 1]), mi_e2e}')
            if run_deeprx:
                print(f'current DeepRx: {block_ind, _val(nll_deeprx, ber_deeprx.item()), mi_deeprx}')
                if conf.mcs > -1:
                    print(f'current DeepRx BLER: {block_ind, float(bler_deeprx), mi_deeprx}')
            if conf.run_tdfdcnn:
                print(f'current TDFDCNN: {block_ind, _val(nll_list[iterations-1], ber_tdfdcnn_list[iterations - 1])}')
                if conf.mcs > -1:
                    print(f'current DeepSIC BLER: {block_ind, float(bler_tdfdcnn_list[iterations - 1])}')
            if run_deepsic:
                print(f'current DeepSIC: {block_ind, _val(nll_deepsic[iterations-1], ber_deepsic_list[iterations - 1]), mi_deepsic}')
                if conf.mcs > -1:
                    print(f'current DeepSIC BLER: {block_ind, float(bler_deepsic_list[iterations - 1]), mi_deepsic}')
            if run_mhsa:
                print(f'current MHSA: {block_ind, _val(nll_mhsa[iterations-1], ber_mhsa_list[iterations - 1])}')
                if conf.mcs > -1:
                    print(f'current MHSA BLER: {block_ind, float(bler_mhsa_list[iterations - 1])}')
            if conf.run_jointllr:
                print(f'current JointLLR: {block_ind, _val(nll_jointllr[iterations-1], ber_jointllr_list[iterations - 1])}')
                if conf.mcs > -1:
                    print(f'current JointLLR BLER: {block_ind, float(bler_jointllr_list[iterations - 1])}')
            if conf.run_deepsicmb:
                print(f'current DeepSICMB: {block_ind, _val(nll_deepsicmb[iterations-1], ber_deepsicmb_list[iterations - 1])}')
            if conf.run_deepstag:
                print(f'current DeepSTAG: {block_ind, _val(nll_deepstag[iterations*2-1], ber_deepstag_list[iterations * 2 - 1])}')
            print(f'current lmmse: {block_ind, _val(nll_lmmse, ber_lmmse), mi_lmmse}')
            if conf.mcs > -1:
                print(f'current lmmse BLER: {block_ind, float(bler_lmmse), mi_lmmse}')
            if run_sphere:
                print(f'current sphere: {block_ind, _val(nll_sphere, ber_sphere.item()), mi_sphere}')
                if conf.mcs > -1:
                    print(f'current sphere BLER: {block_ind, float(bler_sphere), mi_sphere}')

        cfo_str = 'cfo=' + str(conf.cfo) + ' scs'
        nll_fixed_mu = None if _use_data else (mu_genie if _use_genie else mu_postsinr)

        # train_loss_vect is per-UE (list of lists) for ESCNN; these dummy zero
        # curves just need to match its epoch count, not its (now nested) length.
        _ref_loss = train_loss_vect_deepsic if deepsic_only else train_loss_vect
        _ref_epochs = (len(_ref_loss[0]) if _ref_loss and isinstance(_ref_loss[0], (list, tuple))
                       else len(_ref_loss))

        fig_lmmse = plot_loss_and_LLRs([0] * _ref_epochs, [0] * _ref_epochs,
                                       torch.from_numpy(llrs_mat_lmmse),
                                       snr_cur, "lmmse", 0, train_samples, val_samples, mod_text, cfo_str, ber_lmmse,
                                       ber_lmmse, 0, nll_vals=calc_llr_nll(llrs_mat_lmmse, fixed_mu=nll_fixed_mu),
                                       n_users=n_users)

        if run_sphere:
            fig_sphere = plot_loss_and_LLRs([0] * _ref_epochs, [0] * _ref_epochs,
                                           torch.from_numpy(llrs_mat_sphere),
                                           snr_cur, "Sphere", 0, train_samples, val_samples, mod_text, cfo_str,
                                           ber_sphere, ber_lmmse, 0, nll_vals=calc_llr_nll(llrs_mat_sphere, fixed_mu=nll_fixed_mu),
                                           n_users=n_users)

        if run_deeprx:
            fig_deeprx = plot_loss_and_LLRs(train_loss_vect_deeprx, val_loss_vect_deeprx, llrs_mat_deeprx, snr_cur,
                                            "DeepRx", 3,
                                            train_samples, val_samples, mod_text, cfo_str, ber_deeprx, ber_lmmse, 0,
                                            nll_vals=calc_llr_nll(llrs_mat_deeprx, fixed_mu=nll_fixed_mu),
                                            n_users=n_users)
        if conf.run_tdcnn:
            fig_tdcnn = plot_loss_and_LLRs(train_loss_vect_tdcnn, val_loss_vect_tdcnn, torch.zeros_like(llrs_mat_list[0]), snr_cur,
                                            "TDCNN", 3,
                                            train_samples, val_samples, mod_text, cfo_str, ber_deeprx, ber_lmmse, 0)
        if conf.run_tdfdcnn:
            for iteration in range(iterations):
                fig_tdfdcnn = plot_loss_and_LLRs(train_loss_vect_tdfdcnn, val_loss_vect_tdfdcnn, llrs_mat_list[iteration], snr_cur,
                                               "ESCNN",
                                               conf.kernel_size, train_samples, val_samples, mod_text, cfo_str,
                                               ber_list[iteration],
                                               ber_lmmse, iteration, nll_vals=calc_llr_nll(llrs_mat_list[iteration], fixed_mu=nll_fixed_mu))

        if run_deepsic:
            for iteration in range(iterations):
                fig_deepsic = plot_loss_and_LLRs(train_loss_vect_deepsic, val_loss_vect_deepsic,
                                                 llrs_mat_deepsic_list[iteration], snr_cur, "DeepSIC", 3,
                                                 train_samples, val_samples, mod_text, cfo_str,
                                                 ber_deepsic_list[iteration], ber_lmmse, conf.iterations,
                                                 nll_vals=calc_llr_nll(llrs_mat_deepsic_list[iteration], fixed_mu=nll_fixed_mu),
                                                 n_users=n_users)
        if run_mhsa:
            for iteration in range(iterations):
                fig_mhsa = plot_loss_and_LLRs(train_loss_vect_mhsa, val_loss_vect_mhsa, llrs_mat_mhsa_list[iteration],
                                              snr_cur, "MHSA", 3,
                                              train_samples, val_samples, mod_text, cfo_str, ber_mhsa_list[iteration],
                                              ber_lmmse, conf.iterations, nll_vals=calc_llr_nll(llrs_mat_mhsa_list[iteration], fixed_mu=nll_fixed_mu))

        if conf.run_jointllr:
            for iteration in range(iterations):
                fig_jointllr = plot_loss_and_LLRs(train_loss_vect_jointllr, val_loss_vect_jointllr, llrs_mat_jointllr_list[iteration],
                                              snr_cur, "JointLLR", conf.kernel_size,
                                              train_samples, val_samples, mod_text, cfo_str, ber_jointllr_list[iteration],
                                              ber_lmmse, iteration, nll_vals=calc_llr_nll(llrs_mat_jointllr_list[iteration], fixed_mu=nll_fixed_mu))

        if conf.run_deepsicmb:
            for iteration in range(iterations):
                fig_deepsicmb = plot_loss_and_LLRs(train_loss_vect_deepsicmb, val_loss_vect_deepsicmb,
                                                   llrs_mat_deepsicmb_list[iteration], snr_cur, "DeepSICMB", 3,
                                                   train_samples, val_samples, mod_text, cfo_str,
                                                   ber_deepsicmb_list[iteration], ber_lmmse, conf.iterations,
                                                   nll_vals=calc_llr_nll(llrs_mat_deepsicmb_list[iteration], fixed_mu=nll_fixed_mu))
        if conf.run_deepstag:
            for iteration in range(iterations * 2):
                fig_deepstag = plot_loss_and_LLRs(train_loss_vect_deepstag, val_loss_vect_deepstag,
                                                  llrs_mat_deepstag_list[iteration], snr_cur, "DeepSTAG", 3,
                                                  train_samples, val_samples, mod_text, cfo_str,
                                                  ber_deepstag_list[iteration], ber_lmmse, conf.iterations,
                                                  nll_vals=calc_llr_nll(llrs_mat_deepstag_list[iteration], fixed_mu=nll_fixed_mu))
        if conf.run_e2e:
            for iteration in range(iters_e2e_disp):
                fig_e2e = plot_loss_and_LLRs(train_loss_vect_e2e, val_loss_vect_e2e, llrs_mat_e2e_list[iteration],
                                             snr_cur,
                                             "DeepSICe2e", conf.kernel_size, train_samples, val_samples, mod_text,
                                             cfo_str,
                                             ber_e2e_list[iteration], ber_lmmse, iteration,
                                             nll_vals=calc_llr_nll(llrs_mat_e2e_list[iteration], fixed_mu=nll_fixed_mu))
        for iteration in range(iterations if not deepsic_only else 0):   # ESCNN
            fig_escnn = plot_loss_and_LLRs(train_loss_vect, val_loss_vect, llrs_mat_list[iteration], snr_cur, "ESCNN",
                                             conf.kernel_size, train_samples, val_samples, mod_text, cfo_str,
                                             ber_list[iteration],
                                             ber_lmmse, iteration, nll_vals=calc_llr_nll(llrs_mat_list[iteration], fixed_mu=nll_fixed_mu),
                                             n_users=n_users)
            if conf.use_film:
                fig_film = plot_loss_and_LLRs(train_loss_vect_film, val_loss_vect_film, llrs_mat_list[iteration], snr_cur,
                                               "FILM",
                                               conf.kernel_size, train_samples, val_samples, mod_text, cfo_str,
                                               ber_list[iteration],
                                               ber_lmmse, iteration, nll_vals=calc_llr_nll(llrs_mat_list[iteration], fixed_mu=nll_fixed_mu),
                                               n_users=n_users)

        _use_nll = getattr(conf, 'llr_nll_mode', 'none') != 'none'
        data = {
            "SNR_range": SNR_range[:len(total_ber_lmmse)],
            "total_ber_lmmse": total_nll_lmmse if _use_nll else total_ber_lmmse,
            "total_ber_deeprx": total_nll_deeprx if _use_nll else total_ber_deeprx,
            "total_ber_sphere": total_nll_sphere if _use_nll else total_ber_sphere,
        }
        for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
            data[f"total_ber_{i + 1}"] = total_nll_list[i] if _use_nll else total_ber_list[i]

        # per-user BER (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) — pure additions
        for u in range(n_users):
            data[f"total_ber_lmmse_user{u}"] = total_ber_lmmse_user[u]
            if run_deeprx:
                data[f"total_ber_deeprx_user{u}"] = total_ber_deeprx_user[u]
            if run_sphere:
                data[f"total_ber_sphere_user{u}"] = total_ber_sphere_user[u]
        for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
            for u in range(n_users):
                data[f"total_ber_user{u}_{i + 1}"] = total_ber_user_lists[u][i]
        if run_deepsic:
            for i in range(conf.iterations):
                for u in range(n_users):
                    data[f"total_ber_deepsic_user{u}_{i + 1}"] = total_ber_deepsic_user_lists[u][i]

        if conf.run_e2e:
            for i in range(iters_e2e_disp):
                data[f"total_ber_e2e_{i+1}"] = total_nll_e2e_list[i] if _use_nll else total_ber_e2e_list[i]

        if run_deepsic:
            for i in range(conf.iterations):
                data[f"total_ber_deepsic_{i+1}"] = total_nll_deepsic_list[i] if _use_nll else total_ber_deepsic_list[i]

        if conf.run_deepsicmb:
            for i in range(conf.iterations):
                data[f"total_ber_deepsicmb_{i+1}"] = total_nll_deepsicmb_list[i] if _use_nll else total_ber_deepsicmb_list[i]

        if conf.run_deepstag:
            for i in range(conf.iterations):
                data[f"total_ber_deepstag_{i+1}"] = total_nll_deepstag_list[i] if _use_nll else total_ber_deepstag_list[i]

        if conf.run_mhsa:
            for i in range(conf.iterations):
                data[f"total_ber_mhsa_{i+1}"] = total_nll_mhsa_list[i] if _use_nll else total_ber_mhsa_list[i]

        if conf.run_tdfdcnn:
            for i in range(conf.iterations):
                data[f"total_ber_tdfdcnn_{i + 1}"] = total_ber_tdfdcnn_list[i]

        if conf.run_jointllr:
            for i in range(conf.iterations):
                data[f"total_ber_jointllr_{i+1}"] = total_nll_jointllr_list[i] if _use_nll else total_ber_jointllr_list[i]

        df = pd.DataFrame(data)

        data_bler = {
            "SNR_range": SNR_range[:len(total_ber_lmmse)],
            "total_ber_lmmse": total_bler_lmmse,
            "total_ber_sphere": total_bler_sphere,
            "total_ber_deeprx": total_bler_deeprx,
        }

        for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
            data_bler[f"total_ber_{i + 1}"] = total_bler_list[i]

        # per-user BLER (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) — pure additions
        for u in range(n_users):
            data_bler[f"total_ber_lmmse_user{u}"] = total_bler_lmmse_user[u]
            if run_deeprx:
                data_bler[f"total_ber_deeprx_user{u}"] = total_bler_deeprx_user[u]
            if run_sphere:
                data_bler[f"total_ber_sphere_user{u}"] = total_bler_sphere_user[u]
        for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
            for u in range(n_users):
                data_bler[f"total_ber_user{u}_{i + 1}"] = total_bler_user_lists[u][i]

        if run_deepsic:
            for i in range(conf.iterations):
                data_bler[f"total_ber_deepsic_{i + 1}"] = total_bler_deepsic_list[i]
                for u in range(n_users):
                    data_bler[f"total_ber_deepsic_user{u}_{i + 1}"] = total_bler_deepsic_user_lists[u][i]

        if conf.run_tdfdcnn:
            for i in range(conf.iterations):
                data_bler[f"total_ber_tdfdcnn_{i + 1}"] = total_bler_tdfdcnn_list[i]

        if run_mhsa:
            for i in range(conf.iterations):
                data_bler[f"total_ber_mhsa_{i + 1}"] = total_bler_mhsa_list[i]

        if conf.run_jointllr:
            for i in range(conf.iterations):
                data_bler[f"total_ber_jointllr_{i + 1}"] = total_bler_jointllr_list[i]

        df_bler = pd.DataFrame(data_bler)

        # print('\n'+title_string)
        title_string = (chan_text + ', ' + mod_text + ', #TRN=' + str(train_samples) + ", #REs=" + str(
            conf.num_res) + ', #UEs=' + str(n_users) + '\n ' +
                        cfo_str + ', Epo=' + str(epochs) + ', it=' + str(
                    iterations) + ', ker=' + str(conf.kernel_size) + ', Clip=' + str(
                    conf.clip_percentage_in_tx))

        title_string = _build_results_title(chan_text, mod_text, train_samples, n_users, epochs, iterations,
                                            code_rate if conf.mcs > -1 else None, pilot_data_ratio, weights_tag,
                                            formatted_date)
        output_dir = os.path.join(os.getcwd(), '..', 'Scratchpad')
        # Windows MAX_PATH (260 chars) trips on these long titles; \\?\ prefix bypasses it.
        file_path = os.path.abspath(os.path.join(output_dir, title_string) + ".csv")
        df.to_csv(_long_path(file_path), index=False)
        print(f"[CSV] wrote {file_path}", flush=True)
        if conf.mcs > -1:
            file_path_bler = os.path.abspath(os.path.join(output_dir, title_string) + "_bler.csv")
            df_bler.to_csv(_long_path(file_path_bler), index=False)
            print(f"[CSV] wrote {file_path_bler}", flush=True)

        if conf.calc_mi:
            data_mi = {
                "SNR_range": SNR_range[:len(total_mi_lmmse)],
                "total_ber_lmmse": total_mi_lmmse,
            }
            if conf.mcs > -1:
                data_mi["mi_target"] = [mi_healthy_threshold] * len(data_mi["SNR_range"])
            if run_sphere:
                data_mi["total_ber_sphere"] = total_mi_sphere
            if run_deeprx:
                data_mi["total_ber_deeprx"] = total_mi_deeprx
            if run_deepsic:
                for i in range(conf.iterations):
                    data_mi[f"total_ber_deepsic_{i + 1}"] = total_mi_deepsic_list[i]
            for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
                data_mi[f"total_ber_{i + 1}"] = total_mi_list[i]
            if conf.run_e2e:
                for i in range(iters_e2e_disp):
                    data_mi[f"total_ber_e2e_{i + 1}"] = total_mi_e2e_list[i]

            # per-user MI (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) — pure additions
            for u in range(n_users):
                data_mi[f"total_ber_lmmse_user{u}"] = total_mi_lmmse_user[u]
                if run_sphere:
                    data_mi[f"total_ber_sphere_user{u}"] = total_mi_sphere_user[u]
                if run_deeprx:
                    data_mi[f"total_ber_deeprx_user{u}"] = total_mi_deeprx_user[u]
            for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
                for u in range(n_users):
                    data_mi[f"total_ber_user{u}_{i + 1}"] = total_mi_user_lists[u][i]
            if run_deepsic:
                for i in range(conf.iterations):
                    for u in range(n_users):
                        data_mi[f"total_ber_deepsic_user{u}_{i + 1}"] = total_mi_deepsic_user_lists[u][i]

            df_mi = pd.DataFrame(data_mi)
            file_path_mi = os.path.abspath(os.path.join(output_dir, title_string) + "_mi.csv")
            df_mi.to_csv(_long_path(file_path_mi), index=False)
            print(f"[CSV] wrote {file_path_mi}", flush=True)

        if getattr(conf, 'calc_ece', False) and conf.mcs > -1:
            # Same column naming as the _mi.csv (total_ber_* keys), values are ECE fractions.
            data_ece = {
                "SNR_range": SNR_range[:len(total_ece_lmmse)],
                "total_ber_lmmse": total_ece_lmmse,
            }
            if run_sphere:
                data_ece["total_ber_sphere"] = total_ece_sphere
            if run_deeprx:
                data_ece["total_ber_deeprx"] = total_ece_deeprx
            if run_deepsic:
                for i in range(conf.iterations):
                    data_ece[f"total_ber_deepsic_{i + 1}"] = total_ece_deepsic_list[i]
            for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
                data_ece[f"total_ber_{i + 1}"] = total_ece_list[i]
            for u in range(n_users):
                data_ece[f"total_ber_lmmse_user{u}"] = total_ece_lmmse_user[u]
                if run_sphere:
                    data_ece[f"total_ber_sphere_user{u}"] = total_ece_sphere_user[u]
                if run_deeprx:
                    data_ece[f"total_ber_deeprx_user{u}"] = total_ece_deeprx_user[u]
            for i in range(conf.iterations if not deepsic_only else 0):   # ESCNN
                for u in range(n_users):
                    data_ece[f"total_ber_user{u}_{i + 1}"] = total_ece_user_lists[u][i]
            if run_deepsic:
                for i in range(conf.iterations):
                    for u in range(n_users):
                        data_ece[f"total_ber_deepsic_user{u}_{i + 1}"] = total_ece_deepsic_user_lists[u][i]

            df_ece = pd.DataFrame(data_ece)
            file_path_ece = os.path.abspath(os.path.join(output_dir, title_string) + "_ece.csv")
            df_ece.to_csv(_long_path(file_path_ece), index=False)
            print(f"[CSV] wrote {file_path_ece}", flush=True)

        if snr_cur in conf.save_loss_plot_snr:
            print(f'[JPG] saving plots for SNR={snr_cur} to {output_dir}', flush=True)
            try:
                for _fig, _prefix in ([] if deepsic_only else [(fig_escnn, "escnn_")]) + [
                    (fig_lmmse, "lmmse_"),
                ] + ([(fig_film, "film_")] if conf.use_film else []) + (
                    [(fig_deepsic, "deepsic_")] if run_deepsic else []
                ) + (
                    [(fig_mhsa, "mhsa_")] if run_mhsa else []
                ) + (
                    [(fig_deepsicmb, "deepsicmb_")] if conf.run_deepsicmb else []
                ) + (
                    [(fig_deepstag, "deepstag_")] if conf.run_deepstag else []
                ) + (
                    [(fig_deeprx, "deeprx_")] if run_deeprx else []
                ) + (
                    [(fig_tdcnn, "tdcnn_")] if conf.run_tdcnn else []
                ) + (
                    [(fig_e2e, "e2e")] if conf.run_e2e else []
                ) + (
                    [(fig_tdfdcnn, "tdfdcnn")] if conf.run_tdfdcnn else []
                ):
                    file_path = os.path.abspath(os.path.join(output_dir, _prefix + title_string) + ".jpg")
                    print(f'[JPG] saving {_prefix}{title_string[:40]}...', flush=True)
                    _fig.savefig(_long_path(file_path))
                print(f'[JPG] all plots saved.', flush=True)
            except Exception as _e:
                print(f'[JPG] ERROR: {_e}', flush=True)

    if conf.save_llrs:
        llr_h5_file.close()
        llr_h5_final_path = base_dir / (title_string + "_llrs.h5")
        os.rename(llr_h5_path, llr_h5_final_path)
        print(f"LLRs saved to {llr_h5_final_path}")

    markers = ['o', '*', 'x', 'D', '+', 'o']
    dashes = [':', '-.', '--', '-', '-', '-']
    if conf.calc_mi:
        for iteration in range(iterations if not deepsic_only else 0):   # ESCNN
            plt.semilogy(SNR_range, total_mi_list[iteration], linestyle=dashes[iteration], marker=markers[iteration],
                         color='g', label='ESCNN' + str(iteration))
        if run_deeprx:
            plt.semilogy(SNR_range, total_mi_deeprx, '-o', color='c', label='DeepRx')
        if mod_data == 4:
            plt.semilogy(SNR_range, total_mi_lmmse, '-o', color='r', label='lmmse')
        if run_sphere:
            plt.semilogy(SNR_range, total_mi_sphere, '-x', color='m', label='sphere')
        plt.xlabel('SNR (dB)')
        plt.ylabel('MI')
        title_string = (chan_text + ', ' + mod_text + ', #TRAIN=' + str(train_samples) + ', #VAL=' + str(
            val_samples) + ", #REs=" + str(
            conf.num_res) + ', #UEs=' + str(n_users) + '\n ' +
                        cfo_str + ', Epochs=' + str(epochs) + ', #iters_e2e=' + str(
                    conf.iters_e2e) + ', CNN kernel size=' + str(conf.kernel_size))
        plt.title(title_string, fontsize=10)
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

    snr_at_target_list = np.zeros(iterations)
    snr_at_target_e2e_list = np.zeros(iters_e2e)
    snr_at_target_deepsic_list = np.zeros(iterations)
    snr_at_target_tdfdcnn_list = np.zeros(iterations)
    snr_at_target_deepsicmb_list = np.zeros(iterations)
    snr_at_target_deepstag_list = np.zeros(iterations)
    snr_at_target_mhsa_list = np.zeros(iterations)

    if len(SNR_range) > 1:
        bler_target = 0.01
        for iteration in range(iterations if not deepsic_only else 0):   # ESCNN
            interp_func = interp1d(total_ber_list[iteration], SNR_range, kind='linear', fill_value="extrapolate")
            snr_at_target_list[iteration] = np.round(interp_func(bler_target), 1)
        if conf.run_e2e:
            for iteration in range(iters_e2e_disp):
                interp_func = interp1d(total_ber_e2e_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_e2e_list[iteration] = np.round(interp_func(bler_target), 1)

        if conf.run_tdfdcnn:
            for iteration in range(iterations):
                interp_func = interp1d(total_ber_tdfdcnn_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_tdfdcnn_list[iteration] = np.round(interp_func(bler_target), 1)


        if run_deepsic:
            for iteration in range(iterations):
                interp_func = interp1d(total_ber_deepsic_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_deepsic_list[iteration] = np.round(interp_func(bler_target), 1)
        if conf.run_deepsicmb:
            for iteration in range(iterations):
                interp_func = interp1d(total_ber_deepsicmb_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_deepsicmb_list[iteration] = np.round(interp_func(bler_target), 1)
        if conf.run_deepstag:
            for iteration in range(iterations):
                interp_func = interp1d(total_ber_deepstag_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_deepstag_list[iteration] = np.round(interp_func(bler_target), 1)
        if conf.run_mhsa:
            for iteration in range(iterations):
                interp_func = interp1d(total_ber_mhsa_list[iteration], SNR_range, kind='linear',
                                       fill_value="extrapolate")
                snr_at_target_mhsa_list[iteration] = np.round(interp_func(bler_target), 1)
        if run_deeprx:
            interp_func = interp1d(total_ber_deeprx, SNR_range, kind='linear', fill_value="extrapolate")
            snr_at_target_deeprx = np.round(interp_func(bler_target), 1)
        interp_func = interp1d(total_ber_lmmse, SNR_range, kind='linear', fill_value="extrapolate")
        snr_at_target_lmmse = np.round(interp_func(bler_target), 1)
        interp_func = interp1d(total_ber_sphere, SNR_range, kind='linear', fill_value="extrapolate")
        snr_at_target_sphere = np.round(interp_func(bler_target), 1)
    else:
        for iteration in range(iterations):
            snr_at_target_list[iteration] = float('inf')
        if conf.run_e2e:
            for iteration in range(iters_e2e_disp):
                snr_at_target_e2e_list[iteration] = float('inf')
        if run_deeprx:
            snr_at_target_deeprx = float('inf')
        if conf.run_tdfdcnn:
            for iteration in range(iterations):
                snr_at_target_tdfdcnn_list[iteration] = float('inf')
        if run_deepsic:
            for iteration in range(iterations):
                snr_at_target_deepsic_list[iteration] = float('inf')
        if conf.run_deepsicmb:
            for iteration in range(iterations):
                snr_at_target_deepsicmb_list[iteration] = float('inf')
        if conf.run_deepstag:
            for iteration in range(iterations):
                snr_at_target_deepstag_list[iteration] = float('inf')
        if run_mhsa:
            for iteration in range(iterations):
                snr_at_target_mhsa_list[iteration] = float('inf')
        snr_at_target_lmmse = float('inf')
        snr_at_target_sphere = float('inf')

    if not conf.plot_only_last_iteration:
        iterations_for_plot = list(range(iterations))
    else:
        iterations_for_plot = [iterations - 1]

    for iteration in (iterations_for_plot if not deepsic_only else []):   # ESCNN
        plt.semilogy(SNR_range, total_ber_list[iteration], linestyle=dashes[iteration], marker=markers[iteration],
                     color='g',
                     label='ESCNN' + str(iteration + 1) + ', SNR @1%=' + str(snr_at_target_list[iteration]))
    if conf.run_e2e:
        if conf.no_probs:
            e2e_text = 'NoProbs'
        else:
            e2e_text = 'Deepe2e'

        for iteration in range(iters_e2e_disp):
            plt.semilogy(SNR_range, total_ber_e2e_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='m',
                         label=e2e_text + str(iteration + 1) + ', SNR @1%=' + str(snr_at_target_e2e_list[iteration]))
    if run_deepsic:
        for iteration in range(iterations):
            plt.semilogy(SNR_range, total_ber_deepsic_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='orange',
                         label='DeepSIC' + str(iteration + 1) + ', SNR @1%=' + str(
                             snr_at_target_deepsic_list[iteration]))
    if conf.run_tdfdcnn:
        for iteration in range(iterations):
            plt.semilogy(SNR_range, total_ber_tdfdcnn_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='orange',
                         label='TDFDCNN' + str(iteration + 1) + ', SNR @1%=' + str(
                             snr_at_target_deepsic_list[iteration]))
    if conf.run_deepsicmb:
        for iteration in range(iterations):
            plt.semilogy(SNR_range, total_ber_deepsicmb_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='black',
                         label='DeepSICMB' + str(iteration + 1) + ', SNR @1%=' + str(
                             snr_at_target_deepsicmb_list[iteration]))
    if conf.run_deepstag:
        for iteration in range(iterations):
            plt.semilogy(SNR_range, total_ber_deepstag_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='pink',
                         label='DeepSTAG' + str(iteration + 1) + ', SNR @1%=' + str(
                             snr_at_target_deepstag_list[iteration]))
    if run_mhsa:
        for iteration in range(iterations):
            plt.semilogy(SNR_range, total_ber_mhsa_list[iteration], linestyle=dashes[iteration],
                         marker=markers[iteration], color='orange',
                         label='MHSA' + str(iteration + 1) + ', SNR @1%=' + str(snr_at_target_mhsa_list[iteration]))
    if run_deeprx:
        plt.semilogy(SNR_range, total_ber_deeprx, '-o', color='c',
                     label='DeepRx,   SNR @1%=' + str(snr_at_target_deeprx))

    plt.semilogy(SNR_range, total_ber_lmmse, '-o', color='r', label='lmmse,    SNR @1%=' + str(snr_at_target_lmmse))
    plt.semilogy(SNR_range, total_ber_sphere, '-o', color='brown',
                 label=modulator_text + ',        SNR @1%=' + str(snr_at_target_sphere))

    plt.xlabel('SNR (dB)')
    plt.ylabel('BER')
    title_string = (chan_text + ', ' + mod_text + ', #TRAIN=' + str(train_samples) + ', #VAL=' + str(
        val_samples) + ", #REs=" + str(
        conf.num_res) + ', #UEs=' + str(n_users) + '\n ' +
                    cfo_str + ', Epochs=' + str(epochs) + ', #iterations=' + str(
                iterations) + ', CNN kernel size=' + str(conf.kernel_size) + ', Clip=' + str(
                conf.clip_percentage_in_tx) + '%')
    plt.title(title_string, fontsize=10)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Look at the weights:
    # print(escnn_trainer.detector[0][0].shared_backbone.fc.weight)
    # print(escnn_trainer.detector[1][0].instance_heads[0].fc1.weight[0])

    return (total_ber_deepsic_list if deepsic_only else total_ber_list), _saved_weights_tag


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    args = parser.parse_args()

    # Reload config singleton with the provided config file (or default)
    conf.reload_config(args.config)
    # pretrain_loss is this file's own config.yaml-facing key (ekf.py has its own separate
    # weights_track_mode instead - see its docstring); conf.training_loss is the actual internal
    # signal escnn_trainer.py's shared training code reads, so every entry point (this one,
    # run_multiple_eval.py's direct conf.set_value('training_loss', ...) sweeps, ekf.py) sets it
    # before training - forwarding it here just once keeps the rest of this file (including its
    # own banner/filename-tag prints below) reading conf.training_loss unchanged.
    conf.set_value('training_loss', getattr(conf, 'pretrain_loss', 'bce'))
    resolve_auto_escnn_weights_tag()

    # Now conf has the updated config, proceed as before
    assert not (
                conf.no_probs and conf.iters_e2e != 1 and conf.full_e2e == True), "Assert: No probs only works with 1 iteration or with full e2e"
    assert not (
                conf.no_probs and conf.iters_e2e != 1 and conf.full_e2e == True), "Assert: No probs only works with 1 iteration or with full e2e"


    start_time = time.time()
    num_bits_data, _ = get_mcs(conf.mcs)
    num_bits_data = int(num_bits_data)

    if conf.mod_pilot > 0:
        num_bits_pilot = int(np.log2(conf.mod_pilot))
    else:
        num_bits_pilot = num_bits_data

    escnn_trainer = ESCNNTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    deepsice2e_trainer = DeepSICe2eTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    deeprx_trainer = DeepRxTrainer(conf.num_res, conf.n_users, conf.n_ants)
    deepsic_trainer = DeepSICTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    deepsicmb_trainer = DeepSICMBTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    deepstag_trainer = DeepSTAGTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    mhsa_trainer = MHSATrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    tdcnn_trainer = TDCNNTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    tdfdcnn_trainer = TDFDCNNTrainer(num_bits_pilot, conf.n_users, conf.n_ants)
    jointllr_trainer = JointLLRTrainer(num_bits_pilot, conf.n_users, conf.n_ants)

    # For measuring number of parameters
    # def iter_modules(obj):
    #     """Recursively yield nn.Modules from nested lists/tuples."""
    #     import torch.nn as nn
    #     if isinstance(obj, nn.Module):
    #         yield obj
    #     elif isinstance(obj, (list, tuple)):
    #         for item in obj:
    #             yield from iter_modules(item)
    #
    #
    # detectors = escnn_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters ESCNN: {total_params}")
    #
    # detectors = deeprx_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters DeepRx: {total_params}")
    #
    # detectors = deepsic_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters DeepSIC: {total_params}")
    #
    # detectors = deepsicmb_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters DeepSICMB: {total_params}")
    #
    # detectors = deepstag_trainer.det_conv
    # total_params_conv = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # detectors = deepstag_trainer.det_re
    # total_params_re = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    #
    # print(f"Parameters DeepSTAG: {total_params_conv+total_params_re}")

    # def iter_modules(obj):
    #     """Recursively yield nn.Modules from nested lists/tuples."""
    #     import torch.nn as nn
    #     if isinstance(obj, nn.Module):
    #         yield obj
    #     elif isinstance(obj, (list, tuple)):
    #         for item in obj:
    #             yield from iter_modules(item)
    #
    #
    # detectors = escnn_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters ESCNN: {total_params}")
    #
    # detectors = mhsa_trainer.detector
    # total_params = sum(
    #     p.numel()
    #     for module in iter_modules(detectors)  # your nested structure
    #     for p in module.parameters()
    #     if p.requires_grad
    # )
    # print(f"Parameters MHSA: {total_params}")

    run_evaluate(escnn_trainer, deepsice2e_trainer, deeprx_trainer, deepsic_trainer, deepsicmb_trainer,
                 deepstag_trainer, mhsa_trainer, tdcnn_trainer, tdfdcnn_trainer, jointllr_trainer)
    end_time = time.time()
    elapsed_time = end_time - start_time
    days = int(elapsed_time // (24 * 3600))
    elapsed_time %= 24 * 3600
    hours = int(elapsed_time // 3600)
    elapsed_time %= 3600
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)
    print(f"Elapsed time: {days} days, {hours} hours, {minutes} minutes, {seconds} seconds")

#!/usr/bin/env python
"""
ekf.py -- Streaming per-group channel-drift + EKF/SGD parameter tracking.

A deliberately different loop from evaluate.py's run_evaluate(): no train/val/test
split, and the channel genuinely changes over the course of the run instead of
being fixed per block. Every group of data slots is treated as fully known (a
pilot) for BER scoring.

Channel estimation is in-band, 5G-style: every slot (both the scored data slots in
conf.slots_per_group, and - for weights_track_mode='sgdbcei'/'ekfi' only - the separate
conf.calib_slots_per_group training slots) carries its own embedded DMRS: 2 OFDM
symbols (PUSCH mapping-type-A style, comb-2 Type-1, up to 4 CDM-multiplexed ports
- see _dmrs_layout) instead of the whole slot being a known pilot. The other
NUM_SYMB_PER_SLOT-2=12 symbols of each slot carry real CRC+LDPC-coded payload
bits (scored, for the data region; trained on, for the sgdbcei calib region -
never both for the same bits, so there's still no leakage between "what a
region's own CE/training sees" and "what gets judged"). This replaces an earlier
design that spent a whole extra calibration slot per group purely on LMMSE CE.

Unit of work is a *group*: conf.slots_per_group data slots, all sharing one channel
realization (channel_drift_base_index only advances between groups, not within
one). What happens to the data slots - and to whichever params escnn_load_freeze
leaves unfrozen - depends on conf.weights_track_mode, the single knob for the
whole training mode (unlike evaluate.py, there's no separate training_loss key
here - see config.yaml's weights_track_mode comment):
  'ekf' (default) - unsupervised, syndrome-driven: the data slots get exactly one
      EKF predict() + one sequential update() per slot (see
      ESCNNTrainer.ekf_predict_update, unchanged - handing it a group's worth of
      data makes it resolve num_slots == group size on its own). There is no
      training step and no calib region at all in this mode.
  'sgdsyn' - blind tsyn loss (its L_tent/L_synd terms use no ground truth - see
      escnn_trainer._calculate_loss/_syndrome_component), trained directly on the
      group's own scored data slots - the exact same rx_real_t/tx_bits/
      probs_for_aug tensors 'ekf' mode's own ekf_predict_update uses, no separate
      calib region generated at all, and no held-out validation split (nothing to
      early-stop against - the network trains on every symbol in the group, then
      that same, now-updated network scores that same group). This makes it a
      genuine competitor to 'ekf', seeing exactly what 'ekf' sees and nothing more.
  'sgdsbp' - 'sgdsyn' with ekfbp's syndrome measurement in L_synd: all check rows, punctured
      columns from a detached BP (conf.bp_iters iterations) on the current LLRs - see
      escnn_trainer._syndrome_component_bp. Everything else as 'sgdsyn'.
  'sgdbce' - practical BCE, also trained directly on the group's own scored data
      slots like 'sgdsyn' (no calib region, no held-out validation) - but instead
      of the data slots' own (deployment-unrealistic) genie bits, it trains on the
      group's own embedded DMRS pilots instead, which genuinely are known without
      cheating. DMRS is always QPSK regardless of qm, so only 2 of a wider
      network's qm bit channels ever have a real label; see
      _build_dmrs_bce_training_data for the full recipe (per-user comb isolation,
      FD-OCC separation when ports share a comb, nearest-neighbor fill at REs
      that aren't a given user's own comb, bit masking for qm>2).
  'sgdbcei' - BCE (or any other supervised loss) trained against a separate
      conf.calib_slots_per_group-sized region's own known, CRC+LDPC-coded payload
      bits (see encode_pilots below) instead - the old ground-truth upper-bound
      baseline to compare the blind modes against, since training directly on the
      scored data with a supervised loss would just be memorizing the bits about
      to be judged. The data slots are never trained on in this mode, so it scores
      on data neither 'ekf' nor 'sgdsyn'/'sgdbce' has seen either. That calib
      region has the exact same 2-DMRS+12-payload structure as the data region,
      and gets its own CE from its own embedded DMRS too (not a
      whole-slot-known-pilot estimate); it does keep its own normal held-out
      validation split, since (unlike the other sgd_* modes) it's a real
      supervised fit with genuine unseen data to validate against.
  'ekfi' - the EKF counterpart of 'sgdbcei' ('i' = impractical, same as sgdbcei): the
      same separate calib region, but instead of epochs of BCE it gets one EKF predict per
      group and one update per calib slot, with the calib region's known bits as the
      measurement (single-step supervised CM-EKF, as in Gusakov et al., IEEE TSP 2026) - see
      ESCNNTrainer.ekf_predict_update_supervised. Uses the same escnn_ekf_* settings as 'ekf'.
      No validation split (nothing to validate/early-stop).
  'ekfit' - 'ekfi' on the scored slots themselves ('t' = this slot): no calib region; one EKF predict
      per group, then one supervised update per scored slot with that slot's own true bits (ekfi's R0
      agreement measurement, linearized at the predicted weights), and only then is the group detected
      and scored, with the updated weights. Genie reference for ekfht: same slot, exact labels on every
      slot (ekfht has them only on CRC passes). Optimistic - it updates on the noisy observation it is
      then scored on. Draws nothing extra from rng, so its data/channels match ekfht's.
  'ekfis' - 'ekfi simple', the causal genie: like 'ekfit' (the scored slots' own true bits, no calib
      region), but in ekfcrc's order - predict, detect/score with the predicted weights, then one
      supervised update per slot; the update only affects later groups (no re-detection of the slot).
      Equivalent to ekfcrc/ekfht with every label exact. Draws nothing extra from rng.
  'sgdbceit' - the SGD counterpart of 'ekfit': BCE on the scored slots' own true bits, conf.epochs,
      persistent Adam, no val split (like sgdht's BCE), before the group is scored. No calib region.
  'sgdis' - the SGD counterpart of 'ekfis' (causal genie): the same BCE on the scored slots' own true
      bits as 'sgdbceit', but run after the group is detected and scored, so the update only affects
      later groups (no re-detection of the slot). Draws nothing extra from rng.
  'ekfp' - the EKF counterpart of 'sgdbce' ('p' = pilots): the same labels as sgdbce - the group's
      own embedded DMRS pilots, built by _build_dmrs_bce_training_data - but instead of epochs of BCE
      it gets one EKF predict per group and one supervised update per slot (that slot's DMRS
      occasions), via ESCNNTrainer.ekf_predict_update_supervised with ekfi's R0 agreement
      measurement. DMRS is always QPSK, so at qm > 2 the measurement is restricted to the 2 labeled
      bit channels (real_bit_idx = relevant_indices(qm, qm/2)) - the other bits get no measurement row.
      Runs before the group is scored (the pilots are known before detection), like sgdbce. Uses
      the escnn_ekf_* settings; no validation split. The practical, pilot-supervised baseline of
      Gusakov et al. (IEEE TSP 2026) in this receiver's 5G-NR DMRS setting.
  'ekfcrc' - decision-directed ekfi on the scored slots, after scoring (causal): every (slot, user)
      whose Sionna decode of ESCNN's OR LMMSE's LLRs passes CRC is re-encoded and used as ekfi's
      labels; no update when both fail. See _ekfcrc_update.
  'ekfrb' - reliable bits, no CRC anywhere: the LDPC decoder's counterpart of 'ekfbp', in ekfbp's order. One
      EKF predict per group, ESCNN and the LDPC decoder run on each slot, one update per slot with the hard
      decisions of the decoder's output LLRs (LDPC5GCodec.decode_soft) as ekfi's labels, only at the coded bits
      with |output LLR| > escnn_ekf_rb_thr (the other bits get no measurement row), and only then is the group
      detected, decoded and scored, with the updated weights. Same R as the CRC labels. See _ekfrb_update.
  'ekfrbht' - hybrid ('ekfht' with reliable bits instead of the BP syndrome): 'ekfcrc' on the CRC-passing
      (slot, user)s, and ekfrb's measurement where no CRC passes. Those slots are then re-detected with the
      just-updated weights and decoded again, exactly as in 'ekfht' (a pass counts as a success and adds a
      label-only update).
  escnn_ekf_lmmse_crc: False makes LMMSE's CRC unavailable to every CRC-driven mode ('ekfcrc', 'ekfrbht',
      'ekfht', 'ekfhtp', 'sgdht'): only ESCNN's own decode can give labels (pilotless). Default True.
      Not in the output file names - tell such runs apart by cur_str.
  'ekfht' - hybrid: 'ekfcrc' on the CRC-passing (slot, user)s, and ekfbp's BP syndrome measurement
      (bp_iters) on those where both decodes fail - one EKF, one predict per group, one update per
      slot from whichever source it has. Then slots where both decodes fail are re-detected with the just-updated weights and decoded again (one detection <-> adaptation
      iteration); a pass counts as a success and adds a label-only update (see run_group).
  'sgdht' - the SGD counterpart of 'ekfht', same information and same re-decode: BCE on the
      re-encoded labels of CRC-passing slots, sgdsbp's loss (tsyn with tw, BP syndrome, bp_iters) on
      slots where both decodes fail, persistent Adam, conf.epochs, no val split (see _sgdht_update).
      Per (slot, user) with several users, like ekfht.
  'ekfhtp' - semi-supervised: 'ekfp' + 'ekfht' in one EKF. Per group: one predict, then ekfp's
      supervised update on each slot's DMRS pilots (before scoring - the pilots are known before
      detection, so the group is detected with the pilot-updated weights), then, after scoring,
      ekfht's update exactly as in 'ekfht' (CRC labels on CRC-passing (slot, user)s, BP syndrome
      where both decodes fail, re-decode, label-only update on re-decode passes) with no second
      predict. Sequential updates after one predict = one stacked update with block-diagonal R;
      each source keeps its own measurement noise. Reuses the ekfp and ekfht code paths unchanged.
  'ekfbpp' - semi-supervised, no CRC labels: 'ekfp' + 'ekfbp' in one EKF. Per group: one predict, then
      ekfp's supervised update on each slot's DMRS pilots, then ekfbp's BP syndrome update on each
      scored slot (no gate, no second predict), both before scoring - the group is detected with the
      updated weights, as in ekfp and ekfbp. No re-decode (nothing in it depends on a decode). Reuses
      the ekfp and ekfbp code paths unchanged (ekf_predict_update with do_predict=False).
  'notrack' - no adaptation at all: runs the loaded checkpoint statically,
      exactly as any other mode would if escnn_load_freeze were 'all' (see
      load_pretrained_weights). It overrides escnn_load_freeze to 'all'
      regardless of that setting - a dedicated static-baseline knob, more
      convenient than remembering to also flip escnn_load_freeze by hand.
      Every other mode uses escnn_load_freeze exactly as configured.
  Every sgd_* mode always runs with escnn_use_primary_val_only effectively off
  (see escnn_trainer._train_model's docstring) - that flag exists to stop ESCNN
  from training on a separately-trained primary detector's own training-fit
  data, and ekf.py's DeepSIC/DeepRx are always frozen pretrained checkpoints (see
  below), so the scenario it guards against never applies here.
Setting slots_per_group=1 makes every data slot its own group, i.e. a new
channel every slot.

which_augment: DMRS is transmitted (and its CE computed, for the LMMSE baseline
metrics always reported below) regardless of which_augment - only whether a prior
is *fed into ESCNN* is conditional, and on what. All of 'NO_AUGMENT', 'AUGMENT_LMMSE',
'AUGMENT_SPHERE', 'AUGMENT_DEEPSIC' and 'AUGMENT_DEEPRX' are supported (see main());
ESCNNTrainer's own NO_AUGMENT branch never reads probs_in, so an empty tensor is
passed there, matching evaluate.py's own convention.

AUGMENT_SPHERE needs no pretrained weights - like LMMSE, it's a stateless per-group
decode straight from that group's own DMRS channel estimate (run_group's per-RE
SphereDecoder call), so it works with nothing but load_escnn_weights_tag set (same
as AUGMENT_LMMSE).

AUGMENT_DEEPSIC/AUGMENT_DEEPRX are data-driven, so unlike LMMSE/Sphere they can't be
freshly recomputed from this run's own DMRS pilots - only ESCNN's coefficients move
under EKF tracking here; DeepSIC/DeepRx run with a **frozen** pretrained checkpoint
loaded once at startup (main(), alongside the ESCNN checkpoint) and never trained
online. That checkpoint must be the same file load_escnn_weights_tag resolves to,
and must actually contain a 'deepsic'/'deeprx' entry - i.e. it must come from an
evaluate.py run with save_escnn_weights=True under that same which_augment (see
evaluate.py's save_escnn_weights block, which now bundles DeepSIC's/DeepRx's trained
weights into the same .pt file as ESCNN's own whenever which_augment is
AUGMENT_DEEPSIC/AUGMENT_DEEPRX) - main() raises a clear error rather than silently
running with random weights if that entry is missing.

Reuses, unmodified: ESCNNTrainer (construction/weight loading/freezing/EKF/
_online_training/_forward), EkfParamTracker, SyndromeLoss, SEDChannel (channel
generation, including the TDL channel_drift_base_index machinery), LmmseDemod,
encode_pilots, the LDPC/CRC codecs. Nothing here duplicates any of that - this file
is only the orchestration loop plus the DMRS pilot mechanism those pieces don't
otherwise support.

Usage:
    python -m python_code.ekf --config path/to/config.yaml

Relevant config keys (see config.yaml for the full list/defaults):
    load_escnn_weights_tag       - required: the pretrained checkpoint to track from
    mod_pilot                     - unsupported with DMRS (must be <= 0): the payload region
                                    carries real coded bits at num_bits_pilot == qm, no padded
                                    channels for a wider network to train/score against.
    escnn_load_freeze            - which params tracking (ekf or sgd) is allowed to move
    weights_track_mode            - 'ekf' (default, unsupervised syndrome EKF), 'sgdsyn'
                                    (blind tsyn, trains on the group's own scored data),
                                    'sgdbce' (practical BCE on the group's own DMRS pilots),
                                    'ekfp' (EKF counterpart of sgdbce: supervised EKF on those
                                    same DMRS pilots),
                                    'sgdbcei' (BCE on a separate calib region), 'ekfi' (EKF
                                    measuring that same calib region's known bits), or 'notrack'
                                    (no adaptation - forces escnn_load_freeze='all') - see
                                    module docstring above
    calib_slots_per_group         - 'sgdbcei'/'ekfi' modes only: slots in the separate training-only
                                    region (2-DMRS+12-payload structure, same as the data
                                    region). Not used at all by any other mode. Default 1; raise
                                    well above 1 - a single slot's worth of bits is unlikely to
                                    move the weights via gradient descent.
    escnn_ekf_*                  - EKF dynamics/noise/chunking (same knobs as the
                                    block-based evaluate.py path); 'ekf' and 'ekfi' modes only
    epochs                        - any sgd_* mode only: epochs of full training per group
                                    (same knob evaluate.py's own pilot training uses)
    slots_per_group               - slots per group (= slots per channel realization, and per CFO value);
                                    -1 = equal to calib_slots_per_group
    channel_drift_base_index     - starting slot offset into the TDL trajectory
    cfo                           - base/starting CFO (scs); constant within a group
    cfo_drift                     - CFO drift rate (scs/sec); advances cfo by cfo_drift *
                                    elapsed-seconds at each group boundary, can be negative
    delay_spread                  - RMS delay spread (s); feeds the DMRS frequency-domain
                                    denoise/interpolation's delay-domain truncation (see
                                    _estimate_channel_from_dmrs) - already set from channel_model
                                    (config_singleton.py), no new key needed
    pilot_size                   - total data budget in bits (this script's own run length,
                                    not the regular pass's pilot_size); truncated down to a
                                    whole number of groups, see main(). Named pilot_size, not
                                    data_size, because every slot here is a pilot - there's no
                                    separate "data" region to speak of
"""
import argparse
import glob
import os
from datetime import datetime
from typing import Tuple

import commpy.modulation as commpy_mod
import h5py
import numpy as np
import pandas as pd
import tensorflow as tf
import torch

from python_code import DEVICE, conf
from python_code.channel.mimo_channels.sed_channel import SEDChannel
from python_code.channel.modulator import BPSKModulator
from python_code.channel.sionna import TLD_channel
from python_code.coding.crc_wrapper import CRC5GCodec
from python_code.coding.ldpc_wrapper import LDPC5GCodec
from python_code.coding.dmrs_pilots import (CONSTELLATION_FACTOR, build_dmrs_tx_symbols, dmrs_known_tx,
                                             dmrs_layout, dmrs_reference_values, estimate_channel_from_dmrs,
                                             genie_cfo_comp_vector, genie_ici_noise_var, interleave_group_symbols,
                                             lmmse_equalize_mmse, lmmse_equalize_with_H)
from python_code.coding.mcs_table import get_mcs
from python_code.coding.pilot_coding import encode_pilots
from python_code.detectors.deeprx.deeprx_trainer import DeepRxTrainer
from python_code.detectors.deepsic.deepsic_trainer import DeepSICTrainer
from python_code.detectors.escnn.escnn_trainer import ESCNNTrainer
from python_code.detectors.lmmse.lmmse_equalizer import LMMSE_MAXLOG_LLR_SCALE, LmmseDemod
from python_code.detectors.sphere.sphere_decoder import SphereDecoder
from python_code.evaluate import (AUGMENT_SHORT_MAP, calc_ece_from_ldpc, calc_mi_from_ldpc,
                                  check_weights_augment_match, trp_token, escnn_no_scale_token,
                                  resolve_load_weights_primary,
                                   crc_fail_mask, resolve_auto_escnn_weights_tag, resolve_load_weights_snr,
                                 warn_weights_clip_mismatch)
from python_code.utils.constants import DMRS_NUM_PAYLOAD_SYMB, DMRS_SYMBOL_LOCAL_IDX, NUM_SYMB_PER_SLOT, SLOT_LENGTH_SEC
from python_code.utils.probs_utils import relevant_indices

# --- In-slot DMRS pilots (replaces the old dedicated-calibration-slot CE mechanism for the
# scored data region, and - for weights_track_mode='sgdbcei'/'ekfi' - for the calib region too; see
# module docstring). PUSCH mapping-type-A style: 2 OFDM symbols/slot, comb-2 Type-1, up to 4
# CDM-multiplexed ports (FD-OCC). Layout/CE math itself lives in coding/dmrs_pilots.py (shared
# with evaluate.py's conf.chanestmode path); only the slot-local symbol positions are specific
# to this file's own interleaving.
_DMRS_SYMBOL_LOCAL_IDX = DMRS_SYMBOL_LOCAL_IDX          # slot-local OFDM symbol indices carrying DMRS
_DMRS_NUM_PAYLOAD_SYMB = DMRS_NUM_PAYLOAD_SYMB          # 12


def _log_ta(group_idx: int, H_est: torch.Tensor):
    """Print the [ta] line of a group and return its values, all in samples relative to the receiver's
    sampling offset (1 sample = 1/SAMPLING_RATE = 65 ns), one per user:
      strongest_tap - the channel's strongest tap (where the offset was placed until 2026-12-24)
      genie         - delay over the allocated REs, from the true channel (TLD_channel.band_delay)
      dmrs          - the same, from the DMRS channel estimate H_est (num_res, n_ants, n_users)
    Logging only, nothing is compensated. None for channels that aren't TDL."""
    if TLD_channel.last_channel_ta is None:
        return None
    ta = {'strongest_tap': TLD_channel.last_channel_ta['strongest_tap'],
          'genie': TLD_channel.last_channel_ta['delay'],
          'dmrs': TLD_channel.band_delay(H_est.detach().cpu().numpy())}
    print(f"[ta] group={group_idx} strongest_tap=" + ",".join(f"{v:d}" for v in ta['strongest_tap'])
          + " genie=" + ",".join(f"{v:.2f}" for v in ta['genie'])
          + " dmrs=" + ",".join(f"{v:.2f}" for v in ta['dmrs']), flush=True)
    return ta


def _log_ta_summary(results: list):
    """One [ta] line over all groups and users: how much the delay varies along the run."""
    tas = [r['ta'] for r in results if r['ta'] is not None]
    if not tas:
        return
    tap, genie, dmrs = (np.concatenate([t[k] for t in tas]) for k in ('strongest_tap', 'genie', 'dmrs'))
    line = f"[ta] over {len(tas)} groups: strongest_tap " + " ".join(
        f"{v}:{n}" for v, n in zip(*np.unique(tap, return_counts=True)))
    if np.isfinite(genie).all():   # nan with a single RE
        p5, p50, p95 = np.percentile(genie, [5, 50, 95])
        line += (f" | genie mean={genie.mean():.2f} std={genie.std():.2f} p5={p5:.2f} p50={p50:.2f} p95={p95:.2f}"
                 f" | dmrs-genie rms={np.sqrt(np.mean((dmrs - genie) ** 2)):.2f} (samples)")
    print(line, flush=True)


def _long_path(p: str) -> str:
    return ("\\\\?\\" + p) if os.name == 'nt' else p


# DEBUG-LADDER (remove after the ekfi -> ekf debug): weights_track_mode -> ladder step code passed to
# ESCNNTrainer.ekf_predict_update_supervised. 41 = R4s (punctured columns: TRUE sign, network-peeled
# magnitude), 42 = R4m (network-peeled sign, TRUE magnitude) - both on R4's clean rows, splitting the
# R4 -> R5 change (true -> network-peeled punctured values) into its sign and magnitude parts.
_EKFI_STEP_CODES = {'ekfi': 0, 'ekfi1': 1, 'ekfi2': 2, 'ekfi3': 3, 'ekfi4': 4, 'ekfi5': 5, 'ekfi6': 6,
                    'ekfi4s': 41, 'ekfi4m': 42,
                    'ekfibp': 50}  # RBP: all rows, punctured columns from a detached BP decoder

# Syndrome EKF on the scored slots with BP-estimated punctured values, by gate: 'ekfbp' no gate (update
# every slot), 'ekfbps' update only when the BP posterior's hard decision satisfies every parity check,
# 'ekfbpc' update only when the Sionna decode of the prior-weight LLRs passes CRC. Failed slots: predict only.
_EKFBP_GATES = {'ekfbp': 'none', 'ekfbps': 'syndrome', 'ekfbpc': 'crc'}
_BP_MODES = tuple(_EKFBP_GATES) + ('ekfibp', 'sgdsbp', 'ekfht', 'sgdht', 'ekfhtp', 'ekfbpp')   # modes that run the detached BP (bp_iters applies)
# conf.low_rate_track: the codewords sent, and everything the tracking uses (labels, CRC, syndrome, re-decode), are at this
# code rate. The MCS gives the modulation and the code rate the BLER is measured at - see _mcs_rate_fail.
_LOW_RATE_TRACK_R = 0.21
_CRC_MODES = ('ekfcrc', 'ekfrbht', 'ekfht', 'ekfhtp', 'sgdht')   # modes that take labels from CRC-passing decodes

def _fmt_count(n: int) -> str:
    """Compact tag=value form for a large integer count: whole thousands print as e.g. '20k'/'5k'
    instead of '20000'/'5000' (filenames here are already NTFS's 255-char component limit away
    from breaking - see the _bler.csv/_mi.csv write failures this shortening fixes); anything
    else (not a whole thousand, or < 1000) prints as-is."""
    if n >= 1000 and n % 1000 == 0:
        return f'{n // 1000}k'
    return str(n)


def _build_ekf_filename_suffix(chan_text: str, mod_text: str, n_users: int, code_rate) -> str:
    """Simplified analogue of evaluate.py's _build_escnn_filename_suffix: same spirit (readable
    tag=value pairs), but keeping only what this script actually uses. Deliberately drops
    train_samples, pilot_data_ratio, batch_size, block_length_factor, dropout, weight_decay,
    beta_balance, save-weights tag - none of those vary here. learning_rate is included for
    both modes (even though 'ekf' mode's tracking has no optimizer and never reads it - it's
    driven by the escnn_ekf_* noise/dynamics params already included above), so it's visible
    in the filename whenever a batch sweeps it. epochs, training_loss and tw are sgd_*-mode-only:
    'ekf' mode's tracking goes through ekf_predict_update's own syndrome measurement, never
    _calculate_loss/conf.training_loss, so they're genuinely meaningless there (no
    epoch-per-group or loss-function concept in EKF tracking)."""
    freeze_codes = {'none': 'n', 'scale': 'sc', 'first_conv': 'fc1', 'second_conv': 'fc2', 'last_conv': 'fc3',
                    'scale_only': 'so', 'last_conv_only': 'lco', 'first_conv_only': 'fco',
                    'first_conv_and_scale_only': 'f', 'escnn_two_layers': '2l', 'all': 'a'}
    corr_map = {'none': 'No', 'low': 'Lo', 'medium': 'Med', 'medium_a': 'MedA', 'high': 'Hi', 'custom': 'Cust'}
    _cfo_str = '0' if conf.cfo == 0 else f'{conf.cfo:.2f}'
    _cfod_val = getattr(conf, 'cfo_drift', 0.0)
    _cfod_str = '0' if _cfod_val == 0 else f'{_cfod_val:.2f}'
    title_string = (f"{chan_text}_sp={conf.speed}_{mod_text}_RE={conf.num_res}_UEs={n_users}"
                     f"_an={conf.n_ants}_cfo={_cfo_str}_cfod={_cfod_str}")
    # iqg/iqp only when IQ mismatch is on (dropped 2026-10-13 to keep names under Linux's 255-char
    # limit - see _check_output_name_lengths; older names always carry _iqg=0_iqp=0)
    _iqg, _iqp = getattr(conf, 'iqmm_gain', 0), getattr(conf, 'iqmm_phase', 0)
    if _iqg != 0 or _iqp != 0:
        title_string += f"_iqg={_iqg}_iqp={_iqp}"
    title_string += f"_Clp={conf.clip_percentage_in_tx}"
    title_string += '_C=' + corr_map.get(getattr(conf, 'spatial_correlation', 'none'), 'No')
    which_augment = getattr(conf, 'which_augment', 'AUGMENT_LMMSE')
    if conf.mcs > -1:
        title_string += f'_R={code_rate:.2f}'
    if conf.load_escnn_weights_tag:
        title_string += '_r=' + conf.load_escnn_weights_tag
    _snr_max_ov = getattr(conf, 'load_escnn_weights_snr_max_override', None)
    if _snr_max_ov is not None:
        title_string += '_mx=' + str(_snr_max_ov)
    title_string += '_aug=' + AUGMENT_SHORT_MAP.get(which_augment, which_augment)
    if which_augment == 'ONLY_DEEPSIC':
        # Same EKF knobs/tokens as ESCNN's names below (DeepSIC is tracked with the same filter).
        title_string += '_it=' + str(conf.iterations)
        title_string += '_dyn=' + getattr(conf, 'escnn_ekf_dynamics', 'ar1')
        title_string += '_a=' + str(getattr(conf, 'escnn_ekf_alpha', 0.99))
        title_string += '_sp0=' + str(getattr(conf, 'escnn_ekf_sigma_p0', 0.1))
        title_string += '_sq=' + str(getattr(conf, 'escnn_ekf_sigma_q', 0.01))
        title_string += '_rb=' + str(getattr(conf, 'escnn_ekf_r_floor', 0.4)) + 'x' + str(getattr(conf, 'escnn_ekf_r_scale', 1.0))
        title_string += '_spg=' + str(getattr(conf, 'slots_per_group', 1))
        title_string += '_t=' + getattr(conf, 'weights_track_mode', 'ekf')
        title_string += '_ps=' + _fmt_count(int(getattr(conf, 'pilot_size', -1)))
        title_string += '_' + conf.cur_str
        return title_string.replace(" ", "_")
    title_string += '_frz=' + freeze_codes.get(conf.escnn_load_freeze, conf.escnn_load_freeze)
    title_string += escnn_no_scale_token() + trp_token()   # _noSc when scale_input=False, _trp when escnn_ekf_trp
    if getattr(conf, 'low_rate_track', False):
        title_string += '_lrt'   # _R= is the rate of the BLER, the tracking runs at _LOW_RATE_TRACK_R
    title_string += '_tf=' + str(getattr(conf, 'tsyn_fallback_iters', 0))
    title_string += '_dyn=' + getattr(conf, 'escnn_ekf_dynamics', 'ar1')
    title_string += '_a=' + str(getattr(conf, 'escnn_ekf_alpha', 0.99))
    title_string += '_sp0=' + str(getattr(conf, 'escnn_ekf_sigma_p0', 0.1))
    title_string += '_sq=' + str(getattr(conf, 'escnn_ekf_sigma_q', 0.01))
    # Bernoulli (CM-EKF) R = r_scale * diag(max(1-h^2, r_floor)) - replaced '_sr=' (constant R) on 2026-10-13.
    title_string += '_rb=' + str(getattr(conf, 'escnn_ekf_r_floor', 0.4)) + 'x' + str(getattr(conf, 'escnn_ekf_r_scale', 1.0))
    title_string += '_spg=' + str(getattr(conf, 'slots_per_group', 1))
    track_mode = getattr(conf, 'weights_track_mode', 'ekf')
    title_string += '_t=' + track_mode  # tracking mode (was '_trk=' before 2026-10-04)
    if track_mode == 'sgdbcei' or track_mode in _EKFI_STEP_CODES:  # DEBUG-LADDER: ekfi1..ekfi6 (not ekfit: no calib)
        title_string += '_csg=' + str(getattr(conf, 'calib_slots_per_group', 1))
    if track_mode in _BP_MODES:
        _bpi = getattr(conf, 'bp_iters', None)
        title_string += '_bpi=' + str(10 if _bpi is None else int(_bpi))
    if track_mode in ('ekfrb', 'ekfrbht'):
        title_string += '_rbt=' + f"{float(getattr(conf, 'escnn_ekf_rb_thr', 5.0)):g}"
    title_string += '_lr=' + f"{getattr(conf, 'learning_rate', 5.0e-3):.0e}".replace('e-0', 'e-').replace('e+0', 'e+')
    if track_mode in ('sgdsyn', 'sgdsbp', 'sgdbce', 'sgdbcei', 'sgdbceit', 'sgdis', 'sgdht'):
        title_string += '_ep=' + str(getattr(conf, 'epochs', 100))
        _bs = int(getattr(conf, 'batch_size', -1))
        if _bs > 0:  # absent = full batch (-1), so older names stay valid
            title_string += '_bs=' + str(_bs)
        loss_mode = getattr(conf, 'training_loss', 'bce')
        if track_mode == 'sgdht':
            # BCE on CRC-pass slots, tsyn (+BP) on both-fail slots - tw applies to the tsyn part.
            title_string += '_loss=h_tw=' + str(getattr(conf, 'tw', 0.5))
        else:
            title_string += '_loss=' + loss_mode
            if loss_mode == 'tsyn':
                title_string += '_tw=' + str(getattr(conf, 'tw', 0.5))
        # Persistent Adam, betas (0.0, 0.99) - see ESCNNTrainer._deep_learning_setup. These names
        # used to carry '_po=2' (vs the 2026-09-29 po=1 runs and older untagged fresh-Adam runs);
        # dropped 2026-10-13 for name length. Newer names are still distinguishable from all of
        # those by their missing _iqg=0_iqp=0 (see above).
    title_string += '_ps=' + _fmt_count(int(getattr(conf, 'pilot_size', -1)))
    zllr = getattr(conf, 'debug_zero_llr_res', [])
    if zllr:
        title_string += '_zllr=' + '-'.join(str(r) for r in zllr)
    title_string += '_' + conf.cur_str
    return title_string.replace(" ", "_")


def _build_ekf_title_string(n_users: int, mod_data: int, code_rate, timestamp: str) -> str:
    """Full output basename (no extension): <timestamp>_<suffix>_s=<seed>_SNR=<snr>."""
    if mod_data == 2:
        mod_text = 'BPSK'
    elif mod_data == 4:
        mod_text = 'QPSK'
    else:
        mod_text = str(mod_data) + 'Q'
    if conf.channel_model[0] == 'N':
        chan_text = 'Flat'
    elif conf.channel_model[0] in ('A', 'B', 'C'):
        # 'T' + model letter (e.g. 'TA', 'TC') - default delay spread dropped, kept only to distinguish
        # TDL from the 'Flat'/env-name cases below. A non-default delay spread keeps its channel_model
        # suffix (see config_singleton): 'C10' -> 'TC10', 'C1K' -> 'TC1K'.
        chan_text = 'T' + getattr(conf, 'channel_model_tag', conf.channel_model)
    else:
        chan_text = conf.channel_model
    title_string = _build_ekf_filename_suffix(chan_text, mod_text, n_users, code_rate)
    title_string += '_s=' + str(conf.channel_seed) + '_SNR=' + str(conf.snr)
    return timestamp + title_string


# Suffixes main() appends to the title string; the longest one bounds the filename length.
_OUTPUT_SUFFIXES = (".csv", "_bler.csv", "_mi.csv", "_ece.csv", "_diag.h5")
_MAX_FILENAME_BYTES = 255   # Linux NAME_MAX (ext4 etc.) - a longer name fails to open for writing


def _check_output_name_lengths(n_users: int, mod_data: int, code_rate):
    """Fail at startup (not after the whole run) if any output file name would exceed
    NAME_MAX - that used to silently lose the _bler/_mi CSVs of the longest-named runs (sgdsbp
    with aug=aDEEPSIC), since the BER CSV is written first and the job died on the next one."""
    name = _build_ekf_title_string(n_users, mod_data, code_rate, datetime.now().strftime("%Y%m%d_%H%M_"))
    longest = name + max(_OUTPUT_SUFFIXES, key=len)
    n = len(longest.encode('utf-8'))
    if n > _MAX_FILENAME_BYTES:
        raise ValueError(f"Output file name would be {n} chars (> {_MAX_FILENAME_BYTES}): {longest}\n"
                         f"Shorten _build_ekf_filename_suffix (or cur_str) before running.")


def _ece_group_txt(llr_streams: dict) -> str:
    """' ece_escnn=... ece_lmmse=...' of one group, for its '[drift] group' log line only ('' when calc_ece
    is off). Biased upwards by the few bits per group - the CSV/plots use the pooled value instead, see
    _write_mi_ece_csvs."""
    if not getattr(conf, 'calc_ece', False):
        return ""
    return "".join(f" ece_{name}={calc_ece_from_ldpc(llr_streams['tx'], stream):.4e}"
                   for name, stream in llr_streams.items() if name != 'tx')


def _write_mi_ece_csvs(results: list, detectors: list, n_users: int, base_path: str):
    """Write <base_path>_mi.csv and, with calc_ece, <base_path>_ece.csv (ECE as a fraction).
    MI: one row per group, like the BER/BLER CSVs, so the analysis scripts can take any percentile over the
    groups next to the mean (compare_track_modes' MI panel) - a group's BLER follows its own MI, not the
    run's mean. Use mi_estimator='gmi': the histogram estimate is biased upwards by the few bits per group,
    and averaging groups does not remove that.
    ECE: one row for the whole run, over the LLR/tx streams of all groups pooled (as evaluate.py does over
    its data slots) - per group it has the same small-sample bias with no unbiased alternative.
    The value over all groups pooled is logged for both ('[MI]/[ECE] over N groups'). _mi.csv also has it,
    repeated on every row, in one mi_all_<x> column per total_ber_<x> column - the MI the analysis scripts
    draw as the run's MI (not the mean of the rows, where the GMI's clip at 0 lifts the bad groups).
    detectors: [(name in llr_streams, aggregate column, per-user column with a {u} field)]."""
    pooled = {name: np.concatenate([r['llr_streams'][name] for r in results], axis=1)
              for name in ['tx'] + [d[0] for d in detectors]}
    mi_estimator = getattr(conf, 'mi_estimator', 'histogram')
    if mi_estimator != 'gmi':
        print(f"[MI] WARNING: mi_estimator={mi_estimator!r} on {results[0]['llr_streams']['tx'].size} bits per "
              f"group - the per-group MI in _mi.csv is biased upwards, use 'gmi'", flush=True)
    metrics = [('mi', calc_mi_from_ldpc, '.4f', [r['llr_streams'] for r in results],
                [r['channel_drift_base_index'] for r in results])]
    if getattr(conf, 'calc_ece', False):
        metrics.append(('ece', calc_ece_from_ldpc, '.4e', [pooled], [results[0]['channel_drift_base_index']]))
    for metric, score_fn, fmt, rows, idx in metrics:   # rows: one stream dict per CSV row
        data = {'cdi': idx}
        for name, col, col_user in detectors:
            data[col] = [float(score_fn(s['tx'], s[name])) for s in rows]
            for u in range(n_users):
                data[col_user.format(u=u)] = [float(score_fn(s['tx'], s[name], user_idx=u)) for s in rows]
        if metric == 'mi':
            for name, col, col_user in detectors:
                data[col.replace('total_ber_', 'mi_all_', 1)] = float(score_fn(pooled['tx'], pooled[name]))
                for u in range(n_users):
                    data[col_user.format(u=u).replace('total_ber_', 'mi_all_', 1)] = float(
                        score_fn(pooled['tx'], pooled[name], user_idx=u))
        print(f"[{metric.upper()}] over {len(results)} groups: "
              + " ".join(f"{metric}_{name}={float(score_fn(pooled['tx'], pooled[name])):{fmt}}"
                         for name, _, _ in detectors), flush=True)
        file_path = f"{base_path}_{metric}.csv"
        pd.DataFrame(data).to_csv(_long_path(file_path), index=False)
        print(f"[CSV] wrote {file_path}", flush=True)


def modulate_bits(tx_bits: np.ndarray, mod_order: int, n_users: int, num_res: int) -> np.ndarray:
    """tx_bits: (pilot_length, n_users, num_res) bits -> s: (n_users, num_symbols, num_res)
    complex symbols. Mirrors MIMOChannel._transmit's modulation block exactly, just
    factored out so it can be called per group instead of once per whole block."""
    if mod_order == 2:
        return BPSKModulator.modulate(tx_bits.transpose(1, 0, 2))
    pilot_length = tx_bits.shape[0]
    num_symbols = int(pilot_length / np.log2(mod_order))
    s = np.zeros((n_users, num_symbols, num_res), dtype=complex)
    qam = commpy_mod.QAMModem(mod_order)
    for user in range(n_users):
        for re in range(num_res):
            s[user, :, re] = qam.modulate(tx_bits[:, user, re])
    return s


def load_pretrained_weights(escnn_trainer: ESCNNTrainer) -> str:
    """Mirrors evaluate.py's tag -> checkpoint-path lookup (evaluate.py ~line 618). Returns
    best_weights_path so callers needing AUGMENT_DEEPSIC/AUGMENT_DEEPRX (see
    load_frozen_augment_weights below) can load that same file's extra 'deepsic'/'deeprx' entry
    without re-resolving the tag."""
    best_weights_path = _resolve_pretrained_weights_path()
    escnn_trainer.load_weights(_long_path(best_weights_path))
    # weights_track_mode='notrack' is just a more convenient spelling of escnn_load_freeze='all'
    # (nothing left trainable, so ekf_predict_update/the SGD branches below both fall back to
    # running the loaded weights statically - see their own 'nothing trainable' guards) - it
    # overrides whatever escnn_load_freeze is set to. Every other mode uses escnn_load_freeze as
    # configured, unchanged.
    load_freeze = 'all' if getattr(conf, 'weights_track_mode', 'ekf') == 'notrack' else conf.escnn_load_freeze
    escnn_trainer.set_load_freeze(load_freeze)
    print(f"[drift] loaded pretrained weights: {best_weights_path}", flush=True)
    return best_weights_path


def _resolve_pretrained_weights_path() -> str:
    """load_escnn_weights_tag -> checkpoint path, with the augment/clip checks - the lookup part of
    load_pretrained_weights, shared with ONLY_DEEPSIC (which loads only the file's 'deepsic' entry)."""
    if not conf.load_escnn_weights_tag:
        raise ValueError("ekf.py needs conf.load_escnn_weights_tag set - the EKF "
                          "tracks drift away from a pretrained checkpoint, it doesn't train "
                          "one from scratch. Train+save one first with evaluate.py "
                          "(save_escnn_weights: True), then point this run at that tag.")
    weights_load_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad', 'weights'))
    all_tag_matches = glob.glob(os.path.join(weights_load_dir, f'*_{conf.load_escnn_weights_tag}.pt'))
    if not all_tag_matches:
        raise FileNotFoundError(f"No saved ESCNN weights found for tag "
                                 f"'{conf.load_escnn_weights_tag}' in {weights_load_dir}")
    desired_snr = resolve_load_weights_snr()
    weights_matches = [p for p in all_tag_matches if f'_SNR={desired_snr}_' in os.path.basename(p)]
    if not weights_matches:
        available_snrs = sorted({os.path.basename(p).split('_SNR=')[1].split('_')[0]
                                  for p in all_tag_matches if '_SNR=' in os.path.basename(p)})
        raise FileNotFoundError(f"No saved ESCNN weights for tag '{conf.load_escnn_weights_tag}' "
                                 f"at SNR={desired_snr}. Available SNRs: {available_snrs}. Set "
                                 f"load_escnn_weights_snr_override to pick one explicitly.")
    best_weights_path = max(weights_matches, key=lambda p: os.path.getmtime(_long_path(p)))
    which_augment = getattr(conf, 'which_augment', 'AUGMENT_LMMSE')
    load_primary = resolve_load_weights_primary()
    if load_primary != which_augment and which_augment in ('AUGMENT_DEEPSIC', 'AUGMENT_DEEPRX'):
        # DeepSIC/DeepRx run here as a frozen primary loaded from this same checkpoint
        # (load_frozen_augment_weights), which only a checkpoint trained under that primary has.
        raise ValueError(f"ekf.py: cross-primary load (load_escnn_weights_primary={load_primary}) "
                         f"is not supported with which_augment={which_augment} - the frozen "
                         f"DeepSIC/DeepRx primary comes from the checkpoint itself. Use evaluate.py, "
                         f"or an LMMSE/Sphere primary here.")
    check_weights_augment_match(best_weights_path, load_primary)
    warn_weights_clip_mismatch(best_weights_path, conf.clip_percentage_in_tx)
    return best_weights_path


def load_frozen_augment_weights(best_weights_path: str, which_augment: str, num_bits_pilot: int,
                                 n_users: int, n_ants: int):
    """AUGMENT_DEEPSIC/AUGMENT_DEEPRX only: build the relevant trainer, load its frozen
    pretrained weights from the SAME checkpoint file load_pretrained_weights just resolved for
    ESCNN (evaluate.py's save_escnn_weights now bundles DeepSIC's/DeepRx's trained weights into
    that same .pt file under a 'deepsic'/'deeprx' key - see ESCNNTrainer.save_weights'
    extra_state), and freeze it - only ESCNN's coefficients move under EKF tracking (module
    docstring). Returns (deepsic_trainer, deeprx_trainer), whichever one isn't relevant left
    None, so run_group's signature stays uniform regardless of which_augment.

    which_augment's own filename-encoded token was already checked against conf.which_augment by
    load_pretrained_weights (check_weights_augment_match); this only additionally checks that the
    combined checkpoint actually has the entry this which_augment needs - a checkpoint can
    legitimately match the augment-token check above yet have been saved by an evaluate.py run
    with save_escnn_weights=True but run_deepsic/run_deeprx off, or from before this bundling
    existed at all."""
    if which_augment not in ('AUGMENT_DEEPSIC', 'AUGMENT_DEEPRX'):
        return None, None
    combined = torch.load(_long_path(best_weights_path), map_location=DEVICE, weights_only=True)
    key = 'deepsic' if which_augment == 'AUGMENT_DEEPSIC' else 'deeprx'
    if key not in combined:
        raise FileNotFoundError(
            f"Checkpoint {best_weights_path} has no saved {key!r} weights (only ESCNN) - "
            f"which_augment={which_augment} needs a checkpoint produced by an evaluate.py run "
            f"with save_escnn_weights=True and run_{key}=True under this same which_augment.")
    deepsic_trainer = deeprx_trainer = None
    if which_augment == 'AUGMENT_DEEPSIC':
        deepsic_trainer = DeepSICTrainer(num_bits_pilot, n_users, n_ants)
        ckpt_iters = len(combined[key][0][0])
        if ckpt_iters != conf.iterations:
            raise ValueError(
                f"Checkpoint {best_weights_path} has DeepSIC trained with {ckpt_iters} iteration(s) "
                f"but conf.iterations={conf.iterations} - use a checkpoint from an evaluate.py run "
                f"with iterations={conf.iterations}, or set iterations={ckpt_iters}.")
        deepsic_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)
        deepsic_trainer.load_state_dict_from(combined[key])
        deepsic_trainer.freeze()
    else:
        deeprx_trainer = DeepRxTrainer(num_bits_pilot, n_users, n_ants)
        deeprx_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)
        deeprx_trainer.load_state_dict_from(combined[key])
        deeprx_trainer.freeze()
    print(f"[drift] loaded frozen {key} weights from the same checkpoint: {best_weights_path}", flush=True)
    return deepsic_trainer, deeprx_trainer


def transmit_symbols(s: np.ndarray, n_users: int, num_res: int, h: np.ndarray,
                      noise_var: float, clip_percentage_in_tx=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transmit an already-modulated symbol array (n_users, num_symbols, num_res) through
    SEDChannel (at whatever conf.channel_drift_base_index is currently set to) and return
    (rx, rx_ce, s_orig): complex128, symbol-major. rx_ce (the genie per-user channel-estimation
    array) is unused by the DMRS CE path below - _estimate_channel_from_dmrs works from the
    plain composite rx instead, since DMRS's CDM ports are genuinely superimposed on the same
    REs and need real deocc, not a per-user-interference-free shortcut - kept in the return only
    for signature parity.

    clip_percentage_in_tx: TX PA clipping, None -> conf.clip_percentage_in_tx. SEDChannel.transmit
    itself never clips (it hard-codes 100) - evaluate.py gets its clipping from
    MIMOChannel._transmit (mimo_channel_dataset.py:206-209) before calling it, which this file
    bypasses, so it's applied here the same way. s_orig stays the unclipped symbols, as there."""
    s_orig = np.copy(s)
    if clip_percentage_in_tx is None:
        clip_percentage_in_tx = conf.clip_percentage_in_tx
    if clip_percentage_in_tx < 100:
        s, _ = SEDChannel.apply_td_and_impairments(s, False, 0, clip_percentage_in_tx, num_res, n_users, False,
                                                   tf.zeros([0], dtype=tf.float32), 0, 0, conf.channel_seed)
    rx, rx_ce = SEDChannel.transmit(s=s, h=h, noise_var=noise_var, num_res=num_res,
                                     cfo_and_iqmm_in_rx=conf.cfo_and_iqmm_in_rx,
                                     n_users=n_users, pilot_length=s.shape[1])
    # SEDChannel.transmit's TDL path returns rx as complex64 (via apply_td_and_impairments's
    # internal np.complex64 buffer) but rx_ce as complex128 (assigned into a dtype=complex
    # container, which upcasts it) - channel_dataset.py normally papers over this by
    # accumulating both into complex128 arrays before use; do the same here explicitly.
    rx = rx.astype(np.complex128)
    rx_ce = rx_ce.astype(np.complex128)
    rx = np.transpose(rx, (1, 0, 2))                        # (symbols, n_ants, num_res)
    s_orig = np.transpose(s_orig, (1, 0, 2))                 # (symbols, n_users, num_res)
    if conf.separate_pilots:
        rx_ce = np.transpose(rx_ce, (1, 0, 2))               # (symbols, n_ants, num_res)
        rx_ce = np.broadcast_to(rx_ce[None, :, :, :], (n_users,) + rx_ce.shape).copy()
    else:
        rx_ce_t = np.zeros((n_users, rx.shape[0], rx.shape[1], rx.shape[2]), dtype=complex)
        for user in range(n_users):
            rx_ce_t[user] = np.transpose(rx_ce[user], (1, 0, 2))
        rx_ce = rx_ce_t
    return rx, rx_ce, s_orig


def _generate_full_re_reference(rng: np.random.Generator, n_users: int, num_res: int) -> np.ndarray:
    """One random unit-energy QPSK value per RE per user - full frequency resolution, no comb
    decimation at all (diagnostic-only, see run_group's save_diag ground-truth pass)."""
    bits = rng.integers(0, 2, size=(2, n_users, num_res))
    return ((1 - 2 * bits[0]) + 1j * (1 - 2 * bits[1])) / np.sqrt(2)


def _ground_truth_channel(rng: np.random.Generator, n_users: int, n_ants: int, num_res: int,
                           h: np.ndarray) -> torch.Tensor:
    """Diagnostic-only (save_diag): a dense, full-resolution per-RE LS channel estimate that
    bypasses the DMRS comb/delay-domain machinery entirely - round-robin blocks of
    NUM_SYMB_PER_SLOT repeated symbols per user (only that user transmits, at the same known
    reference value on every RE for the whole block; everyone else silent, so each user's
    estimate is exactly interference-free), noise_var=0, direct per-RE division averaged over the
    block. A single symbol per user isn't long enough for the TDL/discrete-time channel
    convolution to settle into a valid steady state (confirmed empirically - it produced garbage:
    ~0 power, effectively random phase); a full slot's worth is the same duration every other
    transmission in this file already uses safely. This is the independent ground truth
    _estimate_channel_from_dmrs's output (both truncated and untruncated) should be compared
    against - the truncated-vs-untruncated comparison alone can only show what truncation itself
    changes, never whether either one matches the real channel. CFO compensation isn't applied
    here (this isn't a group-aligned transmission) - only meaningful for conf.cfo == 0 diagnostic
    runs. Returns (num_res, n_ants, n_users) complex128."""
    ref = _generate_full_re_reference(rng, n_users, num_res)
    s = np.zeros((n_users, n_users * NUM_SYMB_PER_SLOT, num_res), dtype=complex)
    for user in range(n_users):
        s[user, user * NUM_SYMB_PER_SLOT:(user + 1) * NUM_SYMB_PER_SLOT, :] = ref[user, :][None, :]
    # clip=100: this is a channel probe, not a data transmission - clipping would bias H_gt
    rx, _, _ = transmit_symbols(s, n_users, num_res, h, 0.0, clip_percentage_in_tx=100)  # (n_users*NUM_SYMB_PER_SLOT, n_ants, num_res)
    H_gt = np.zeros((num_res, n_ants, n_users), dtype=complex)
    for user in range(n_users):
        block = rx[user * NUM_SYMB_PER_SLOT:(user + 1) * NUM_SYMB_PER_SLOT]  # (NUM_SYMB_PER_SLOT, n_ants, num_res)
        H_gt[:, :, user] = (block / ref[user, :][None, None, :]).mean(axis=0).T
    return torch.from_numpy(H_gt)


def _nearest_owned_re(owned: list, num_res: int) -> np.ndarray:
    """For every RE in range(num_res), the closest (by index distance) RE in `owned` - the
    nearest-neighbor fill used by _build_dmrs_bce_training_data for REs that aren't a given
    user's own DMRS comb (see that function's docstring for why duplication, not zeroing)."""
    owned_arr = np.array(sorted(set(owned)))
    all_re = np.arange(num_res)
    diffs = np.abs(all_re[:, None] - owned_arr[None, :])
    return owned_arr[np.argmin(diffs, axis=1)]


def _build_dmrs_bce_training_data(rx_dmrs: torch.Tensor, known_tx: dict, layout: dict, H: torch.Tensor,
                                   n_ants: int, num_res: int, n_users: int, qm: int,
                                   noise_var: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Build (tx_labels, rx_real, probs_prior, real_bit_idx) for weights_track_mode='sgdbce':
    train ESCNN's ordinary BCE loss directly on this group's own embedded DMRS occasions instead
    of a separate calib region - no extra transmission needed, rx_dmrs/known_tx/H are already
    computed for the data region's own CE (see run_group).

    DMRS is always QPSK regardless of qm (module docstring), so only 2 of a wider network's qm
    bit channels ever carry real information - relevant_indices(qm, qm/2) = [0, qm//2], the MSB
    of each rail, which matches QPSK's own 2 bits with no sign correction needed (verified
    against commpy's actual Gray tables - unlike evaluate.py's make_64QAM_16QAM_percentage
    ratio=1.5 case, which does need one). real_bit_idx is returned so the caller passes it to
    _online_training, which masks every other bit channel out of the loss uniformly (see
    escnn_trainer._train_model's real_bit_idx docstring).

    rx_real (the network's own raw conv input) is the plain, unmodified rx_dmrs, real/imag
    interleaved - shared across every user's network exactly like the payload/calib regions; no
    per-user isolation is applied to it; the network already has to solve this same
    interference-separation problem for the payload region, so there's nothing to gain by
    hiding it here.

    Per user, at that user's own comb REs, the isolated single-user signal used for the label
    and prior is: the raw rx_dmrs value directly when no other user shares that RE (n_users in
    (1,2) - both DMRS combs already belong entirely to one user each), or an FD-OCC-separated
    combination when two users do share a comb (n_users==4) - the same additive separation
    _estimate_channel_from_dmrs's Step 1 uses, but NOT divided down to a bare channel estimate
    (that would erase the modulation-dependent part BCE needs to demodulate). layout's sign_a is
    always +1 in this project's DMRS layout, so only the RE-b side ever needs a sign correction
    to keep the isolated value's sign matching that user's own known_tx value at that RE (see
    conversation - verified algebraically, not assumed).

    Labels use the sign of known_tx's actual transmitted value directly (real>0/imag>0 =>
    bit=1) - the project's live convention (matches LmmseDemod's QPSKModulator.demodulate
    reading and the real payload's own commpy-based modulation, verified empirically), NOT
    DMRS's own internal reference-bit array (_dmrs_reference_values' (1-2*bit) construction is
    the opposite of this).

    The prior's 2 real bit channels come from equalizing that same isolated per-user signal
    with lmmse_equalize_with_H (reused with a 1-user slice of H - it derives n_users from H's
    own shape, unlike LmmseDemod, which hardcodes conf.n_users and so can't be reused for a
    single isolated user) and reading the equalized value's real/imag parts scaled by
    postEqSINR, exactly the arithmetic LmmseDemod itself uses for num_bits==2 internally - no
    new equalization or demod math, just the existing per-RE recipe run over one user at a time.

    REs that aren't on a given user's own comb get that user's nearest owned-RE value repeated
    (_nearest_owned_re) for BOTH the label and the prior, matching what's already done for the
    raw input's own reasoning: an alternating real/flat-0.5-or-zero pattern every other RE would
    be a far more artificial input than anything else this project trains ESCNN on, and since
    duplicating the signal is already accepted there, duplicating the (equally real) label is no
    less valid - every RE ends up contributing to training, not only the ~half that are
    genuinely a given user's own."""
    num_occ = rx_dmrs.shape[0]
    real_bit_idx = relevant_indices(qm, qm / 2)  # [0, qm//2]
    assert len(real_bit_idx) == 2, f"qm={qm} isn't a QPSK-derived even bit-width"
    b0, b1 = int(real_bit_idx[0]), int(real_bit_idx[1])

    rx_real = torch.zeros((num_occ, n_ants * 2, num_res), dtype=torch.float32)
    rx_real[:, 0::2, :] = rx_dmrs.real.float()
    rx_real[:, 1::2, :] = rx_dmrs.imag.float()

    tx_labels = torch.zeros((qm, n_users, num_res), dtype=torch.float32)          # constant across occasions
    probs_prior = torch.full((num_occ, qm, n_users, num_res), 0.5, dtype=torch.float32)

    for user in range(n_users):
        info = known_tx[user]
        occ_active = info['occ_active']
        _, sign_b_u = layout[user]['sign']  # sign_a is always +1 in this project's layout
        owned_res = []
        iso_by_re = {}
        for re_a, re_b, val_a, val_b in info['entries']:
            if occ_active and re_b is not None:
                combined = 0.5 * (rx_dmrs[:, :, re_a] + sign_b_u * rx_dmrs[:, :, re_b])
                iso_by_re[re_a] = combined              # matches val_a (sign_a == +1)
                iso_by_re[re_b] = sign_b_u * combined    # matches val_b
            else:
                iso_by_re[re_a] = rx_dmrs[:, :, re_a]
                if re_b is not None:
                    iso_by_re[re_b] = rx_dmrs[:, :, re_b]
            owned_res.append(re_a)
            tx_labels[b0, user, re_a] = 1.0 if val_a.real > 0 else 0.0
            tx_labels[b1, user, re_a] = 1.0 if val_a.imag > 0 else 0.0
            if re_b is not None:
                owned_res.append(re_b)
                tx_labels[b0, user, re_b] = 1.0 if val_b.real > 0 else 0.0
                tx_labels[b1, user, re_b] = 1.0 if val_b.imag > 0 else 0.0

        # Max-log calibration for this user's DMRS QPSK points (+-a per axis, a = |val|/sqrt(2),
        # includes the DMRS amplitude/boost): LLR = 4*a*y*postEqSINR - same derivation as
        # LMMSE_MAXLOG_LLR_SCALE (which is the a=1 case of the commpy grid).
        dmrs_axis_amp = float(abs(info['entries'][0][2])) / np.sqrt(2.0)
        dmrs_llr_scale = LMMSE_MAXLOG_LLR_SCALE * dmrs_axis_amp
        for re, iso in iso_by_re.items():
            rx_c = iso.unsqueeze(-1)  # (num_occ, n_ants, 1), fed as re=0 below
            equalized, postEqSINR = lmmse_equalize_with_H(H[re, :, user:user + 1], rx_c, noise_var, 0)
            llr_real = equalized[:, 0].real * postEqSINR[0] * dmrs_llr_scale
            llr_imag = equalized[:, 0].imag * postEqSINR[0] * dmrs_llr_scale
            probs_prior[:, b0, user, re] = torch.sigmoid(llr_real)
            probs_prior[:, b1, user, re] = torch.sigmoid(llr_imag)

        nearest = _nearest_owned_re(owned_res, num_res)
        missing = [re for re in range(num_res) if re not in set(owned_res)]
        for re in missing:
            src = int(nearest[re])
            tx_labels[b0, user, re] = tx_labels[b0, user, src]
            tx_labels[b1, user, re] = tx_labels[b1, user, src]
            probs_prior[:, b0, user, re] = probs_prior[:, b0, user, src]
            probs_prior[:, b1, user, re] = probs_prior[:, b1, user, src]

    tx_labels_full = tx_labels.unsqueeze(0).expand(num_occ, qm, n_users, num_res).reshape(
        num_occ * qm, n_users, num_res).contiguous()
    probs_prior_full = probs_prior.permute(0, 2, 1, 3).reshape(num_occ, n_users * qm, num_res).unsqueeze(-1)
    return tx_labels_full, rx_real, probs_prior_full, real_bit_idx


def _generate_region_content(rng: np.random.Generator, num_slots: int, n_users: int, num_res: int,
                              qm: int, mod_data: int, layout: dict, codec: LDPC5GCodec,
                              crc: CRC5GCodec, ldpc_k: int, ldpc_n: int) -> dict:
    """Generate one region's worth of known content - num_slots slots of
    _DMRS_NUM_PAYLOAD_SYMB CRC+LDPC-coded payload symbols plus _DMRS_SYMBOL_LOCAL_IDX DMRS
    symbols per slot (see module docstring) - without transmitting it yet, so the exact same
    content can be sent twice (noisy, then noise_var=0 for save_diag) without re-drawing rng.

    codec=None (which_augment='ONLY_DEEPSIC' with mcs=-1, no LDPC/BLER): the payload bits are plain random,
    uncoded bits in the same (payload bits, n_users, num_res) layout encode_pilots returns."""
    num_occasions = num_slots * len(_DMRS_SYMBOL_LOCAL_IDX)
    payload_bit_length = num_slots * _DMRS_NUM_PAYLOAD_SYMB * qm
    if codec is None:
        tx_bits = rng.integers(0, 2, size=(payload_bit_length, n_users, num_res)).astype(int)
    else:
        tx_bits = encode_pilots(rng, payload_bit_length, num_res, n_users, codec, crc, ldpc_k, ldpc_n)
    payload_s = modulate_bits(tx_bits, mod_data, n_users, num_res)
    ref_values = dmrs_reference_values(rng, num_res)
    known_tx = dmrs_known_tx(layout, ref_values, n_users, mod_data=mod_data)
    dmrs_s = build_dmrs_tx_symbols(known_tx, n_users, num_res, num_occasions)
    s = interleave_group_symbols(payload_s, dmrs_s, num_slots)
    return {'tx_bits': tx_bits, 'known_tx': known_tx, 's': s, 'num_slots': num_slots}


def _transmit_and_estimate(content: dict, n_ants: int, num_res: int, n_users: int, h: np.ndarray,
                            noise_var: float, return_untruncated: bool = False,
                            estimate_noise_var: bool = False) -> dict:
    """Transmit one region's content (from _generate_region_content) through SEDChannel, split
    the returned samples into payload rows and DMRS-occasion rows by slot-local symbol index,
    and estimate that region's own channel from its own DMRS (_estimate_channel_from_dmrs) -
    replaces both today's calib-block transmit+ChannelEstimate and the old data-block transmit.
    The result also carries the raw 'rx_dmrs' rows themselves (num_occasions, n_ants, num_res)
    complex - weights_track_mode='sgdbce' trains directly on these (see
    _build_dmrs_bce_training_data), everyone else only needs the H estimate derived from them.

    return_untruncated: diagnostic-only passthrough to _estimate_channel_from_dmrs - when True,
    the result dict also carries 'H_est_untrunc' (see run_group's save_diag path).
    estimate_noise_var: passthrough to _estimate_channel_from_dmrs - when True, the result dict
    also carries 'noise_var_est' (see run_group's conf.override_noise_var handling). Never
    combined with return_untruncated (see _estimate_channel_from_dmrs's docstring)."""
    num_slots = content['num_slots']
    rx, _, _ = transmit_symbols(content['s'], n_users, num_res, h, noise_var)
    cfo_comp = genie_cfo_comp_vector(num_slots)
    if cfo_comp is not None:
        rx = rx * cfo_comp[:, None, None]
    dmrs_set = set(_DMRS_SYMBOL_LOCAL_IDX)
    payload_local_idx = [i for i in range(NUM_SYMB_PER_SLOT) if i not in dmrs_set]
    payload_rows, dmrs_rows = [], []
    for slot in range(num_slots):
        base = slot * NUM_SYMB_PER_SLOT
        payload_rows.extend(base + i for i in payload_local_idx)
        dmrs_rows.extend(base + i for i in _DMRS_SYMBOL_LOCAL_IDX)
    rx_payload = rx[payload_rows]
    rx_dmrs = torch.from_numpy(rx[dmrs_rows])
    result = {'tx_bits': content['tx_bits'], 'rx_payload': rx_payload, 'rx_dmrs': rx_dmrs}
    est = estimate_channel_from_dmrs(rx_dmrs, content['known_tx'], n_ants, num_res, n_users,
                                      return_untruncated=return_untruncated,
                                      estimate_noise_var=estimate_noise_var)
    result['H_est'] = est['H']
    result['dd_window_s'] = est.get('dd_window_s', {})
    if return_untruncated:
        result['H_est_untrunc'] = est['H_untrunc']
    if estimate_noise_var:
        result['noise_var_est'] = est['noise_var_est']
    return result


def _llr_diag_line(snr, group_idx: int, slot: int, user: int, llr_scored: np.ndarray,
                    hard_user: np.ndarray, tx_user: np.ndarray, crc_fail: bool) -> str:
    """LMMSE-only diagnostic: recomputes the gmi estimator's term by hand (same formula
    _mi_from_flat's 'gmi' branch uses) over every RE this slot/user scored, to see whether a
    slot's MI hit is a broad shift or driven by a small tail of wrong-but-overconfident LLRs
    (the postEqSINR=bias/(1-bias) blow-up hypothesis). 'wrong' comes from the hard decision the
    code already computes, not from re-deriving the LLR's sign convention - self-consistent by
    construction since both are thresholded from the same real/imag part. worst_re is whichever
    RE has the single largest wrong-and-confident |LLR| in this slot/user - deliberately not
    assumed to be RE=0, since the goal is the general case across all REs. crc_fail is that same
    slot's actual LDPC decode outcome (crc_fail_mask) - printed here (not inferred separately)
    so these lines can be grepped/filtered to check whether outlier wrong-and-overconfident LLRs
    actually line up with real BLER failures, not just correlate with them in aggregate.

    n_wrong_res/max_per_re/top_re_share test a second, independent hypothesis once magnitude
    alone (wrong_term_share/worst_re) turned out not to cleanly separate crc=FAIL from crc=OK at
    matched wrong_frac: whether failures are driven by wrong bits *concentrated* on a handful of
    REs (a burst/trapping-set signature the LDPC's local redundancy can't outvote) rather than
    the same total error count spread diffusely across most REs (which ordinary belief
    propagation handles fine). max_per_re/top_re_share single out whichever RE carries the most
    wrong bits BY COUNT (not by |LLR|, unlike worst_re above) - a burst on one RE looks like
    top_re_share close to 1 even when wrong_frac is unremarkable."""
    abs_l = np.abs(llr_scored)
    wrong = (hard_user != tx_user)
    sign_agree = np.where(wrong, -1.0, 1.0)
    term = np.logaddexp(0.0, -sign_agree * abs_l) / np.log(2)
    gmi_diag = float(np.clip(1.0 - term.mean(), 0.0, 1.0))
    wrong_frac = float(wrong.mean())
    num_res = wrong.shape[-1]
    if wrong.any():
        wrong_l = abs_l[wrong]
        wrong_l_mean, wrong_l_max = float(wrong_l.mean()), float(wrong_l.max())
        wrong_term_share = float(term[wrong].sum() / max(term.sum(), 1e-300))
        wrong_l_per_re = np.where(wrong, abs_l, 0.0).max(axis=(0, 1))
        worst_re = int(wrong_l_per_re.argmax())
        worst_re_val = float(wrong_l_per_re[worst_re])
        wrong_count_per_re = wrong.sum(axis=(0, 1))
        total_wrong = int(wrong_count_per_re.sum())
        n_wrong_res = int((wrong_count_per_re > 0).sum())
        top_wrong_re = int(wrong_count_per_re.argmax())
        max_per_re = int(wrong_count_per_re[top_wrong_re])
        top_re_share = float(max_per_re / total_wrong)
    else:
        wrong_l_mean = wrong_l_max = wrong_term_share = worst_re_val = 0.0
        worst_re = -1
        n_wrong_res = max_per_re = top_wrong_re = 0
        top_re_share = 0.0
    return (f"[llr-diag] det=lmmse SNR={snr} group={group_idx} slot={slot} user={user} "
            f"crc={'FAIL' if crc_fail else 'OK'} gmi={gmi_diag:.4f} "
            f"wrong_frac={wrong_frac:.4e} |L|_mean={float(abs_l.mean()):.2f} "
            f"|L|_max={float(abs_l.max()):.2f} wrong|L|_mean={wrong_l_mean:.2f} "
            f"wrong|L|_max={wrong_l_max:.2f} wrong_term_share={wrong_term_share:.3f} "
            f"worst_re={worst_re}(|L|={worst_re_val:.2f}) "
            f"n_wrong_res={n_wrong_res}/{num_res} max_per_re={max_per_re} "
            f"top_re_share={top_re_share:.3f}(re={top_wrong_re})")


def _build_calib_training_data(rng, calib_slots, n_users, num_res, qm, mod_data, layout, codec, crc,
                               ldpc_k, ldpc_n, n_ants, h, noise_var, num_bits_pilot, pilot_data_ratio,
                               which_augment='AUGMENT_LMMSE', deepsic_trainer=None, deeprx_trainer=None):
    """Generate, transmit and LMMSE-demodulate a separate calib_slots-sized region, built the same
    DMRS+payload way as the scored data, for the supervised modes ('sgdbcei', 'ekfi') - never
    scored, only trained on. Returns (tx_calib_t, rx_calib_real_t, probs_for_aug_calib): the known
    bits (symbols*num_bits_pilot, n_users, num_res), the real/imag-interleaved rx, and the prior
    ESCNN is augmented with - built from the same detector as run_group's scored-region
    probs_for_aug (which_augment: LMMSE / Sphere / DeepSIC iteration [0] / DeepRx), so the network
    is trained on the same kind of input it is scored on (it used to always be LMMSE's)."""
    calib_content = _generate_region_content(rng, calib_slots, n_users, num_res, qm,
                                               mod_data, layout, codec, crc, ldpc_k, ldpc_n)
    calib_result = _transmit_and_estimate(calib_content, n_ants, num_res, n_users, h, noise_var,
                                           estimate_noise_var=True)
    calib_tx_bits = calib_result['tx_bits']
    rx_calib, H_calib = calib_result['rx_payload'], calib_result['H_est']
    lmmse_noise_var_calib = (noise_var if getattr(conf, 'override_noise_var', True)
                              else calib_result['noise_var_est'])
    lmmse_noise_var_calib = lmmse_noise_var_calib + genie_ici_noise_var(H_calib, mod_data)  # TEMPORARY, 0 when cfo == 0
    num_calib_symbols = rx_calib.shape[0]
    rx_calib_t = torch.from_numpy(rx_calib)
    detected_word_lmmse_calib = np.zeros((num_calib_symbols * num_bits_pilot, n_users, num_res))
    llrs_mat_lmmse_calib = np.zeros((num_calib_symbols, num_bits_pilot * n_users, num_res, 1))
    for re in range(num_res):
        # MMSE-correct regularizer (sigma^2/Es) - see lmmse_equalize_mmse.
        equalized_c, postEqSINR_c = lmmse_equalize_mmse(H_calib[re], rx_calib_t, lmmse_noise_var_calib, re,
                                                        mod_data)
        LmmseDemod(equalized_c, postEqSINR_c, qm, re, llrs_mat_lmmse_calib,
                   detected_word_lmmse_calib, pilot_data_ratio, llr_scale=LMMSE_MAXLOG_LLR_SCALE)
    rx_calib_real = np.empty((num_calib_symbols, n_ants * 2, num_res), dtype=np.float32)
    rx_calib_real[:, 0::2, :] = rx_calib.real.astype(np.float32)
    rx_calib_real[:, 1::2, :] = rx_calib.imag.astype(np.float32)
    rx_calib_real_t = torch.from_numpy(rx_calib_real)
    # Prior: same per-which_augment selection as run_group's probs_for_aug (see there).
    if which_augment == 'AUGMENT_LMMSE':
        probs_for_aug_calib = torch.sigmoid(torch.tensor(llrs_mat_lmmse_calib, dtype=torch.float32))
    elif which_augment == 'AUGMENT_SPHERE':
        llrs_mat_sphere_calib = np.zeros((num_calib_symbols, num_bits_pilot * n_users, num_res, 1))
        for re in range(num_res):
            sphere_llr, _ = SphereDecoder(H_calib[re].cpu().numpy(), rx_calib_t[:, :, re].cpu().numpy(),
                                          lmmse_noise_var_calib, conf.sphere_radius)
            for user in range(n_users):
                llrs_mat_sphere_calib[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, re, :] =                     -sphere_llr[:, user].reshape(num_calib_symbols, num_bits_pilot, 1)
        probs_for_aug_calib = torch.sigmoid(torch.tensor(llrs_mat_sphere_calib, dtype=torch.float32))
    elif which_augment == 'AUGMENT_DEEPSIC':
        _, llrs_deepsic_calib = deepsic_trainer._forward(rx_calib_real_t, num_bits_pilot, n_users,
                                                         conf.iterations, torch.empty(0))
        probs_for_aug_calib = torch.sigmoid(llrs_deepsic_calib[0]).cpu().unsqueeze(-1)
    elif which_augment == 'AUGMENT_DEEPRX':
        _, llrs_deeprx_calib = deeprx_trainer._forward(rx_calib_real_t, num_bits_pilot, n_users,
                                                       conf.iterations, torch.empty(0))
        probs_for_aug_calib = torch.sigmoid(llrs_deeprx_calib).cpu()
    else:
        probs_for_aug_calib = torch.tensor([], dtype=torch.float32)
    tx_calib_t = torch.from_numpy(calib_tx_bits.astype(np.float32))
    return tx_calib_t, rx_calib_real_t, probs_for_aug_calib


def _ekfcrc_update(escnn_trainer: ESCNNTrainer, codec: LDPC5GCodec, rx_real_t: torch.Tensor,
                   probs_for_aug: torch.Tensor, tx_bits: np.ndarray,
                   escnn_decoded_slots: list, escnn_fail_slots: list,
                   lmmse_decoded_slots: list, lmmse_fail_slots: list,
                   num_bits_pilot: int, n_users: int, num_res: int, ldpc_n: int, group_idx: int,
                   hybrid: bool = False, do_predict: bool = True, tag: str = None, rb_out_slots: list = None):
    """weights_track_mode='ekfcrc' / 'ekfrbht' / 'ekfht': decision-directed ekfi. Each scored slot's ESCNN and
    LMMSE LLRs were already decoded by the Sionna LDPC decoder for BLER; for every (slot, user)
    where EITHER decode passes CRC (crc_fail_mask - an all-zero decode counts as a failure), the
    passing decode's info+CRC bits (ESCNN's when both pass) are re-encoded into the transmitted
    codeword and used as the labels of ekfi's per-bit agreement measurement (step R0) on that same
    slot. The label is exact either way (up to a CRC false pass), so taking it from LMMSE is
    legitimate: it is what lets tracking start when the loaded ESCNN is too far off to decode
    anything itself (e.g. 16QAM, cfo=0.2).
    Slots/users failing CRC on both decoders: 'ekfcrc' - no update (the group's predict still
    runs); 'ekfht' (hybrid=True) - updated with ekfbp's BP syndrome measurement (ladder step 50,
    conf.bp_iters) instead, in the same predict/update pass, so every slot updates from one source.
    Called after the group is scored, so it is causal: the update only affects later groups.
    tx_bits (the true bits) is used only for diagnostics - the label_err sanity check printed per
    group (non-zero = a CRC false pass) and the trainer's cos_true/tx_wrong log fields.
    do_predict=False / tag: used by ekfht's re-decode second (label-only) pass on the same group -
    no second predict, and its own log tag.
    rb_out_slots ('ekfrbht'): per slot, the LDPC decoder's output LLRs of ESCNN's codewords, (n_users, ldpc_n),
    L > 0 <=> bit 1. A (slot, user) with no CRC pass is updated with their signs as labels, only on the bits
    with |L| > conf.escnn_ekf_rb_thr (no bit above it: no update)."""
    num_slots = len(escnn_decoded_slots)
    rows_per_slot = ldpc_n // num_res
    labels = np.zeros(tx_bits.shape, dtype=np.float32)       # (symbols*qm, n_users, num_res)
    ok = np.zeros((num_slots, n_users), dtype=bool)
    ok_escnn = np.zeros((num_slots, n_users), dtype=bool)
    ok_lmmse = np.zeros((num_slots, n_users), dtype=bool)
    ok_rb = np.zeros((num_slots, n_users), dtype=bool)       # ekfrbht: no CRC pass, >= 1 reliable bit
    bit_mask = None if rb_out_slots is None else np.ones(tx_bits.shape, dtype=bool)
    rb_thr = float(getattr(conf, 'escnn_ekf_rb_thr', 5.0))
    label_err = []
    for s in range(num_slots):
        ok_escnn[s] = ~escnn_fail_slots[s]
        ok_lmmse[s] = ~lmmse_fail_slots[s]
        ok[s] = ok_escnn[s] | ok_lmmse[s]
        if rb_out_slots is not None:
            rows = slice(s * rows_per_slot, (s + 1) * rows_per_slot)
            for u in np.nonzero(~ok[s])[0]:
                out = np.asarray(rb_out_slots[s][u]).reshape(rows_per_slot, num_res)
                labels[rows, u, :] = (out > 0).astype(np.float32)
                bit_mask[rows, u, :] = np.abs(out) > rb_thr
                ok_rb[s, u] = bit_mask[rows, u, :].any()
        if not ok[s].any():
            continue
        # Per user: ESCNN's decode when it passed, else LMMSE's. (n_users, k+crc) each.
        dec = np.where(ok_escnn[s][:, None], np.asarray(escnn_decoded_slots[s]),
                       np.asarray(lmmse_decoded_slots[s]))
        # Same order as encode_pilots: codec.encode(crc-encoded info) -> (n_users, ldpc_n), laid out
        # (bit_row, re) row-major per user, i.e. tx_bits[slot rows, user, :].reshape(-1).
        cw = np.rint(np.asarray(codec.encode(dec))).astype(np.float32)
        rows = slice(s * rows_per_slot, (s + 1) * rows_per_slot)
        for u in range(n_users):
            if ok[s, u]:
                labels[rows, u, :] = cw[u].reshape(rows_per_slot, num_res)
                label_err.append(float((labels[rows, u, :] != tx_bits[rows, u, :]).mean()))
    tag = tag or ('ekfht' if hybrid else 'ekfcrc' if rb_out_slots is None else 'ekfrbht')
    src = '+'.join(n for n, m in (('CRC', ok), ('RB', ok_rb)) if m.any()) or 'CRC'
    print(f"[{tag}] group={group_idx} crc_ok={int(ok.sum())}/{ok.size} "
          f"(escnn={int(ok_escnn.sum())} lmmse={int(ok_lmmse.sum())} lmmse_only={int((ok_lmmse & ~ok_escnn).sum())}) "
          + (f"bp_slots={int((~ok).sum())} " if hybrid else "")
          + (f"rb_slots={int(ok_rb.sum())} " if rb_out_slots is not None else "")
          + (f"label_err_max={max(label_err):.4f}" if label_err else "label_err_max=n/a"), flush=True)
    escnn_trainer.ekf_predict_update_supervised(rx_real_t, torch.from_numpy(labels), num_bits_pilot, n_users,
                                                 conf.iterations, probs_for_aug,
                                                 payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                 ekfi_step=0, update_mask=ok | ok_rb, log_suffix=f" src={src}",
                                                 fail_step=(50 if hybrid else None), fail_log_suffix=" src=BP",
                                                 tx_diag=torch.from_numpy(tx_bits.astype(np.float32)),
                                                 do_predict=do_predict,
                                                 bit_mask=None if bit_mask is None else torch.from_numpy(bit_mask))


def _mcs_rate_fail(mcs_codec, tx_stream: np.ndarray, llr_streams: dict, ldpc_n: int, num_slots: int, group_idx: int) -> dict:
    """conf.low_rate_track: block failures at the MCS's code rate, on the slots that were sent at _LOW_RATE_TRACK_R.
    Per slot and user: a random CRC+LDPC codeword c of the MCS's rate. The bits x that were really sent are c scrambled by
    s = c XOR x, so descrambling (flipping the LLR signs where s = 1) gives exactly the decoder input of a slot that
    carried c, with the same channel, noise and detector. Every stream is decoded for the same c.
    mcs_codec: (codec, crc, number of information bits). llr_streams: {name: (n_users, num_slots*ldpc_n)}, L > 0 <=> bit 1.
    Its bits come from their own generator, so the run's data, noise and tracking are the same as without it.
    Returns {name: (n_users,) number of failed slots}."""
    codec, crc, k = mcs_codec
    rng = np.random.default_rng([int(conf.seed), 21, int(group_idx)])
    n_users = tx_stream.shape[0]
    fail = {name: np.zeros(n_users, dtype=int) for name in llr_streams}
    for slot in range(num_slots):
        win = slice(slot * ldpc_n, (slot + 1) * ldpc_n)
        c = np.rint(np.asarray(codec.encode(crc.encode(rng.integers(0, 2, size=(n_users, k)))))) > 0.5
        flip = np.where(c != (tx_stream[:, win] > 0.5), -1.0, 1.0)
        for name, stream in llr_streams.items():
            dec = codec.decode(stream[:, win] * flip)
            fail[name] += np.asarray(crc_fail_mask(dec, crc.decode(dec))).reshape(-1).astype(int)
    return fail


def _ekfrb_update(escnn_trainer: ESCNNTrainer, codec: LDPC5GCodec, crc, rx_real_t: torch.Tensor,
                  probs_for_aug: torch.Tensor, tx_bits: np.ndarray, num_bits_pilot: int, n_users: int, num_res: int,
                  ldpc_n: int, num_slots: int, real_bit_idx, group_idx: int):
    """weights_track_mode='ekfrb': one EKF update per slot from the LDPC decoder's reliable output bits, with no CRC.
    Runs after the group's predict and before it is scored (ekfbp's order): ESCNN with the predicted weights ->
    decoder output LLRs of the coded bits (codec.decode_soft, L > 0 <=> bit 1) -> their signs are ekfi's labels at
    the bits with |L| > conf.escnn_ekf_rb_thr. A (slot, user) with no such bit gets no update.
    tx_bits and the CRC of these prior-weight LLRs (crc_before) are used only for the log."""
    thr = float(getattr(conf, 'escnn_ekf_rb_thr', 5.0))
    log_stats = getattr(conf, 'log_train_every_epochs', 0) > 0
    rows_per_slot = ldpc_n // num_res
    _, llrs = escnn_trainer._forward(rx_real_t, num_bits_pilot, n_users, conf.iterations, probs_for_aug)
    llrs = llrs[-1].squeeze(-1).cpu().numpy()                  # (symbols, num_bits_pilot*n_users, num_res)
    stream = np.stack([llrs[:, u * num_bits_pilot:(u + 1) * num_bits_pilot, :][:, real_bit_idx, :].reshape(-1)
                       for u in range(n_users)])               # same layout as the scored LDPC-input streams
    labels = np.zeros(tx_bits.shape, dtype=np.float32)
    bit_mask = np.zeros(tx_bits.shape, dtype=bool)
    ok_before = 0
    for s in range(num_slots):
        win = slice(s * ldpc_n, (s + 1) * ldpc_n)
        rows = slice(s * rows_per_slot, (s + 1) * rows_per_slot)
        out = codec.decode_soft(stream[:, win])
        for u in range(n_users):
            o = out[u].reshape(rows_per_slot, num_res)
            labels[rows, u, :] = (o > 0).astype(np.float32)
            bit_mask[rows, u, :] = np.abs(o) > thr
        if log_stats:
            dec = codec.decode(stream[:, win])
            passed = ~np.asarray(crc_fail_mask(dec, crc.decode(dec))).reshape(-1).astype(bool)
            ok_before += int(passed.sum())
            for u in range(n_users):
                escnn_trainer.out_llr_stats_log(stream[u, win], out[u], tx_bits[rows, u, :].reshape(-1), bool(passed[u]),
                                                f"det=escnn group={group_idx} slot={s} user={u}", num_res=num_res)
    mask = np.stack([bit_mask[s * rows_per_slot:(s + 1) * rows_per_slot].any(axis=(0, 2)) for s in range(num_slots)])
    n_bits, n_wrong = int(bit_mask.sum()), int((bit_mask & (labels != tx_bits)).sum())
    print(f"[ekfrb] group={group_idx} rb_slots={int(mask.sum())}/{mask.size} bits={n_bits} wrong={n_wrong}"
          + (f" crc_before={ok_before}/{mask.size}" if log_stats else ""), flush=True)
    escnn_trainer.ekf_predict_update_supervised(rx_real_t, torch.from_numpy(labels), num_bits_pilot, n_users,
                                                 conf.iterations, probs_for_aug,
                                                 payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                 ekfi_step=0, update_mask=mask, log_suffix=" src=RB",
                                                 tx_diag=torch.from_numpy(tx_bits.astype(np.float32)),
                                                 do_predict=False, bit_mask=torch.from_numpy(bit_mask))


def _sgdht_update(escnn_trainer: ESCNNTrainer, codec: LDPC5GCodec, rx_real_t: torch.Tensor,
                  probs_for_aug: torch.Tensor, tx_bits: np.ndarray,
                  escnn_decoded_slots: list, escnn_fail_slots: list,
                  lmmse_decoded_slots: list, lmmse_fail_slots: list,
                  num_bits_pilot: int, n_users: int, num_res: int, ldpc_n: int, group_idx: int,
                  labels_only: bool = False, tag: str = 'sgdht'):
    """weights_track_mode='sgdht': the SGD counterpart of ekfht, fed exactly the same information.
    Slots where ESCNN's or LMMSE's decode passes CRC: BCE on the re-encoded codeword (same labels as
    ekfcrc/ekfht). Slots where both fail: sgdsbp's loss - tsyn (conf.tw) with the BP-based syndrome
    component (synd_use_bp, conf.bp_iters). Both go through _online_training with the run's
    persistent Adam, conf.epochs, no train/val split. labels_only=True (the re-decode pass) runs only
    the BCE part, on the slots whose re-decode passed.
    Multi-user: the CRC outcome is per (slot, user), as in _ekfcrc_update - each UE has its own
    network (ESCNN_ITERATIONS=1, so the networks don't feed each other during training), so UE u's
    network gets BCE on the slots where u's block passed and the BP syndrome loss on the slots
    where u's block failed on both decoders (_online_training's users=[u])."""
    if not any(p.requires_grad for nets in escnn_trainer.detector for net in nets for p in net.parameters()):
        escnn_trainer._tsyn_warn_once('sgd_all_frozen', "escnn_load_freeze leaves nothing trainable - "
                                       "skipping the weight update (running loaded weights statically).", tag='sgd')
        return
    num_slots = len(escnn_decoded_slots)
    rows_per_slot = ldpc_n // num_res
    labels = np.zeros(tx_bits.shape, dtype=np.float32)       # (symbols*qm, n_users, num_res)
    ok = np.zeros((num_slots, n_users), dtype=bool)
    ok_escnn = np.zeros((num_slots, n_users), dtype=bool)
    ok_lmmse = np.zeros((num_slots, n_users), dtype=bool)
    label_err = []
    for s in range(num_slots):
        ok_escnn[s] = ~np.asarray(escnn_fail_slots[s]).reshape(-1).astype(bool)
        ok_lmmse[s] = ~np.asarray(lmmse_fail_slots[s]).reshape(-1).astype(bool)
        ok[s] = ok_escnn[s] | ok_lmmse[s]
        if not ok[s].any():
            continue
        # Per user: ESCNN's decode when it passed, else LMMSE's. (n_users, k+crc) each.
        dec = np.where(ok_escnn[s][:, None], np.asarray(escnn_decoded_slots[s]),
                       np.asarray(lmmse_decoded_slots[s]))
        cw = np.rint(np.asarray(codec.encode(dec))).astype(np.float32)
        rows = slice(s * rows_per_slot, (s + 1) * rows_per_slot)
        for u in range(n_users):
            if ok[s, u]:
                labels[rows, u, :] = cw[u].reshape(rows_per_slot, num_res)
                label_err.append(float((labels[rows, u, :] != tx_bits[rows, u, :]).mean()))
    n_fail = 0 if labels_only else int((~ok).sum())
    print(f"[{tag}] group={group_idx} crc_ok={int(ok.sum())}/{ok.size} (escnn={int(ok_escnn.sum())} "
          f"lmmse={int(ok_lmmse.sum())} lmmse_only={int((ok_lmmse & ~ok_escnn).sum())}) "
          + ("" if labels_only else f"bp_slots={n_fail} ")
          + (f"label_err_max={max(label_err):.4f}" if label_err else "label_err_max=n/a"), flush=True)

    sps = _DMRS_NUM_PAYLOAD_SYMB

    def _rows(slots, per):
        return torch.as_tensor(np.concatenate([np.arange(s * per, (s + 1) * per) for s in slots]))

    def _train(slots, tx_np, user):
        sym, bit = _rows(slots, sps), _rows(slots, rows_per_slot)
        pa = probs_for_aug[sym] if probs_for_aug.numel() else probs_for_aug
        escnn_trainer._online_training(torch.from_numpy(tx_np[bit.numpy()]), rx_real_t[sym], num_bits_pilot,
                                        n_users, conf.iterations, conf.epochs, False, pa,
                                        payload_symbols_per_slot=sps, users=[user])

    saved_loss, saved_bp = getattr(conf, 'training_loss', 'bce'), getattr(escnn_trainer, 'synd_use_bp', False)
    try:
        for u in range(n_users):
            ok_slots = [s for s in range(num_slots) if ok[s, u]]
            fail_slots = [] if labels_only else [s for s in range(num_slots) if not ok[s, u]]
            if ok_slots:
                conf.set_value('training_loss', 'bce')
                escnn_trainer.synd_use_bp = False
                _train(ok_slots, labels, u)
            if fail_slots:
                # Blind loss: tx_bits is passed only for _train_model's collapse diagnostics, never as supervision.
                conf.set_value('training_loss', 'tsyn')
                escnn_trainer.synd_use_bp = True
                _train(fail_slots, tx_bits.astype(np.float32), u)
    finally:
        conf.set_value('training_loss', saved_loss)
        escnn_trainer.synd_use_bp = saved_bp


def run_group(escnn_trainer: ESCNNTrainer, codec: LDPC5GCodec, crc: CRC5GCodec, rng: np.random.Generator,
              qm: int, num_bits_pilot: int, mod_data: int, n_users: int, n_ants: int, num_res: int,
              ldpc_k: int, ldpc_n: int, noise_var: float, h: np.ndarray, group_size_slots: int,
              calib_slots: int, layout: dict, group_idx: int, base_index: int, base_cfo: float = 0.0,
              cfo_drift: float = 0.0, save_diag: bool = False, deepsic_trainer: DeepSICTrainer = None,
              deeprx_trainer: DeepRxTrainer = None, mcs_codec: tuple = None) -> dict:
    """Generate, transmit, LMMSE-estimate/equalize, EKF/SGD-update, and score one group of
    group_size_slots consecutive slots sharing a single channel realization. Each slot carries
    its own embedded DMRS used to estimate H for that same slot's payload - no separate
    calibration slot in 'ekf' mode any more (see module docstring). weights_track_mode='sgdsyn'
    trains directly on this same group's own scored data (rx_real_t/tx_bits/probs_for_aug);
    'sgdbce' trains on that same group's own embedded DMRS pilots instead (see
    _build_dmrs_bce_training_data); 'sgdbcei' builds a separate calib_slots-sized region purely
    as supervised training data (it can't train and be scored on the same bits for a supervised
    loss), built the exact same DMRS+payload way, with its own CE from its own embedded DMRS -
    not a whole-slot-known-pilot estimate like before.

    qm is the real data modulation (mcs); num_bits_pilot equals qm - DMRS's payload-only region
    needs real coded bits at the network's own bit-width, so the mod_pilot padding path older
    versions of this file (and evaluate.py) support isn't compatible here (see main()'s guard).

    save_diag gates the noise-free reference-channel diagnostics (re-transmits the data region's
    exact same content at noise_var=0), only worth paying for at the handful of SNRs in
    conf.save_loss_plot_snr - see main().

    base_index/base_cfo are passed in explicitly (not re-read from conf) because
    conf.channel_drift_base_index/conf.cfo are also the attributes TLD_channel.py/SEDChannel
    read at transmit time, which this function overwrites every call - re-reading them here
    instead of using the caller's fixed starting values would make each group's index/CFO
    accumulate on top of the previous group's, not the original base.

    cfo_drift (scs/sec) advances conf.cfo the same way base_index advances
    channel_drift_base_index: constant for every slot within this group, stepping by
    cfo_drift * elapsed-time-in-seconds at each group boundary."""
    elapsed_slots = group_idx * group_size_slots
    conf.set_value('channel_drift_base_index', base_index + elapsed_slots)
    conf.set_value('cfo', base_cfo + cfo_drift * elapsed_slots * SLOT_LENGTH_SEC)

    weights_track_mode = getattr(conf, 'weights_track_mode', 'ekf')
    which_augment = getattr(conf, 'which_augment', 'AUGMENT_LMMSE')
    # Mirrors evaluate.py's own run_sphere/run_deepsic/run_deeprx gating (evaluate.py:715-733):
    # each extra detector is scored (and, for whichever one which_augment names, also fed into
    # ESCNN as its prior) whenever it's either explicitly requested or it's the active augment
    # source - never unconditionally (Sphere's per-RE sphere_search is expensive; DeepSIC/DeepRx
    # need a frozen checkpoint main() only loads when relevant - see load_frozen_augment_weights).
    run_sphere_ekf = bool(getattr(conf, 'run_sphere', False)) or which_augment == 'AUGMENT_SPHERE'
    run_deepsic_ekf = deepsic_trainer is not None
    run_deeprx_ekf = deeprx_trainer is not None

    data_content = _generate_region_content(rng, group_size_slots, n_users, num_res, qm, mod_data,
                                             layout, codec, crc, ldpc_k, ldpc_n)
    data_result = _transmit_and_estimate(data_content, n_ants, num_res, n_users, h, noise_var,
                                          estimate_noise_var=True)
    tx_bits, rx_data, H_data = data_result['tx_bits'], data_result['rx_payload'], data_result['H_est']
    ta = _log_ta(group_idx, H_data)
    rx_data_t = torch.from_numpy(rx_data)
    noise_var_est = data_result['noise_var_est']
    print(f"[dmrs-ce] group={group_idx} cfo={conf.cfo:.3f} noise_var_est={noise_var_est:.4e} dd_window_ns="
          + ",".join(f"u{u}:{w * 1e9:.0f}" for u, w in sorted(data_result['dd_window_s'].items())), flush=True)
    # Mirrors LmmseEqualize's own override_noise_var switch (lmmse_equalizer.py:83): True means
    # "trust the given (genie theoretical) noise_var", False means "use the receiver's own
    # pilot-residual estimate instead" - evaluate.py's LMMSE already behaves this way under the
    # same config, so ekf.py's should too (see module-level noise_var docstring note this fixes).
    lmmse_noise_var = noise_var if getattr(conf, 'override_noise_var', True) else noise_var_est
    # TEMPORARY: add genie ICI variance so LMMSE's LLRs account for the residual ICI
    # genie_cfo_comp_vector leaves in - see genie_ici_noise_var. 0.0 when cfo == 0.
    ici_nv = genie_ici_noise_var(H_data, mod_data)
    if ici_nv > 0:
        print(f"[genie-ici-nv] group={group_idx} cfo={conf.cfo:.3f} base_nv={lmmse_noise_var:.4e} "
              f"ici_nv={ici_nv:.4e} (ratio {ici_nv / max(lmmse_noise_var, 1e-30):.2f})", flush=True)
        lmmse_noise_var = lmmse_noise_var + ici_nv

    num_symbols = rx_data.shape[0]
    pilot_data_ratio = 1.0  # mod_pilot padding unsupported with DMRS - see main()'s guard
    real_bit_idx = relevant_indices(num_bits_pilot, pilot_data_ratio)
    detected_word_lmmse = np.zeros((num_symbols * num_bits_pilot, n_users, num_res))
    llrs_mat_lmmse = np.zeros((num_symbols, num_bits_pilot * n_users, num_res, 1))
    # Sphere: same shapes as LMMSE's own detected_word/llrs_mat above (both consumed by the same
    # per-user BER/BLER/MI code below) - only actually filled per-RE when run_sphere_ekf.
    detected_word_sphere = np.zeros((num_symbols * num_bits_pilot, n_users, num_res))
    llrs_mat_sphere = np.zeros((num_symbols, num_bits_pilot * n_users, num_res, 1))
    h_abs_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_angle_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_abs_true_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_angle_true_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_abs_true_untrunc_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_angle_true_untrunc_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_abs_ground_truth_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    h_angle_ground_truth_per_re = np.zeros((num_res, n_ants, n_users), dtype=np.float32)
    sinr_per_re = np.zeros((num_res, n_users), dtype=np.float32)
    # (symbols, n_users, num_res) complex - the actual per-RE equalized samples LmmseDemod turns
    # into llrs_mat_lmmse, kept here only so run_group's caller can dump the whole LLR-generation
    # chain (equalized sample -> postEqSINR -> LLR) to disk for offline debugging - see main()'s
    # save_diag H5 write.
    equalized_lmmse = np.zeros((num_symbols, n_users, num_res), dtype=np.complex64)
    for re in range(num_res):
        # MMSE-correct regularizer (sigma^2/Es) - see lmmse_equalize_mmse.
        equalized, postEqSINR = lmmse_equalize_mmse(H_data[re], rx_data_t, lmmse_noise_var, re, mod_data)
        LmmseDemod(equalized, postEqSINR, qm, re, llrs_mat_lmmse, detected_word_lmmse, pilot_data_ratio,
                   llr_scale=LMMSE_MAXLOG_LLR_SCALE)
        h_abs_per_re[re] = H_data[re].abs().cpu().numpy()
        h_angle_per_re[re] = H_data[re].angle().cpu().numpy()
        sinr_per_re[re] = postEqSINR.cpu().numpy()
        equalized_lmmse[:, :, re] = equalized.cpu().numpy()

        if run_sphere_ekf:
            # SphereDecoder (unlike LMMSE) decodes jointly across users straight from the raw
            # per-RE rx samples (not the linearly-equalized ones) - same call evaluate.py makes
            # (evaluate.py:1102-1104), minus its mod_pilot/increase_prime_modulation dispatch
            # (unsupported here - see main()'s guard): SphereDecoder already derives
            # bits_per_symbol from conf.mcs itself, so the single "standard" branch handles
            # whatever qm this run is at.
            sphere_llr, sphere_hard = SphereDecoder(H_data[re].cpu().numpy(), rx_data_t[:, :, re].cpu().numpy(),
                                                     lmmse_noise_var, conf.sphere_radius)
            detected_word_sphere[:, :, re] = sphere_hard
            for user in range(n_users):
                # Sign convention matches evaluate.py's own fold (evaluate.py:1226): Sphere's LLR
                # sign is the opposite of LMMSE's/LmmseDemod's, so it's negated going in here too.
                llrs_mat_sphere[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, re, :] = \
                    -sphere_llr[:, user].reshape(num_symbols, num_bits_pilot, 1)

    if save_diag:
        # Same content (tx_bits/DMRS reference values unchanged), noise_var=0 - a genuinely
        # noise-free reference H for comparison, mirroring the old rx_clean idiom.
        # return_untruncated=True also gets an L_taps=M (no truncation/taper) estimate from the
        # exact same noiseless pass - comparing it against H_true isolates what the truncation
        # choice itself is doing, with noise out of the picture entirely (see
        # _estimate_channel_from_dmrs's docstring - this is the truncated-vs-untruncated
        # diagnostic, not the noisy-vs-true one, which can't tell truncation bias from noise
        # since both noisy and true pass through the same truncation).
        data_result_true = _transmit_and_estimate(data_content, n_ants, num_res, n_users, h, 0.0,
                                                    return_untruncated=True)
        H_true, H_true_untrunc = data_result_true['H_est'], data_result_true['H_est_untrunc']
        # Independent ground truth (bypasses the DMRS comb/delay-domain machinery entirely - see
        # _ground_truth_channel's docstring): what the truncated-vs-untruncated comparison alone
        # can't tell us is whether either one matches the real channel, only what truncation
        # itself changes between them.
        H_gt = _ground_truth_channel(rng, n_users, n_ants, num_res, h)
        for re in range(num_res):
            h_abs_true_per_re[re] = H_true[re].abs().cpu().numpy()
            h_angle_true_per_re[re] = H_true[re].angle().cpu().numpy()
            h_abs_true_untrunc_per_re[re] = H_true_untrunc[re].abs().cpu().numpy()
            h_angle_true_untrunc_per_re[re] = H_true_untrunc[re].angle().cpu().numpy()
            h_abs_ground_truth_per_re[re] = H_gt[re].abs().cpu().numpy()
            h_angle_ground_truth_per_re[re] = H_gt[re].angle().cpu().numpy()

    # Diagnostic only: zero out LMMSE's LLRs at the given RE indices (e.g. RE 0, suspected of an
    # anomalous |H| - see plot_channel_diag.py) before they're used for anything downstream -
    # LDPC decoding (lmmse_stream, below) and the AUGMENT_LMMSE prior fed to ESCNN
    # (probs_for_aug, also below, since it's sigmoid(llrs_mat_lmmse)). Zeroing (not removing the
    # RE) keeps ldpc_n/the code rate unchanged - a zeroed LLR just tells the decoder "no
    # information here" for that RE's bits instead of the possibly-corrupted value it had.
    # conf.debug_zero_llr_res defaults to [] (no-op) - only set it to test this hypothesis.
    debug_zero_llr_res = getattr(conf, 'debug_zero_llr_res', [])
    if debug_zero_llr_res:
        if group_idx == 0:
            nonzero_before = int(np.count_nonzero(llrs_mat_lmmse[:, :, debug_zero_llr_res, :]))
        llrs_mat_lmmse[:, :, debug_zero_llr_res, :] = 0.0
        if group_idx == 0:
            print(f"[ekf] debug_zero_llr_res={debug_zero_llr_res}: zeroed {nonzero_before} "
                  f"nonzero LLR entries at those REs (group 0, out of "
                  f"{llrs_mat_lmmse[:, :, debug_zero_llr_res, :].size} total); "
                  f"all-zero after={bool(np.all(llrs_mat_lmmse[:, :, debug_zero_llr_res, :] == 0))}",
                  flush=True)

    rx_real = np.empty((num_symbols, n_ants * 2, num_res), dtype=np.float32)
    rx_real[:, 0::2, :] = rx_data.real.astype(np.float32)
    rx_real[:, 1::2, :] = rx_data.imag.astype(np.float32)
    rx_real_t = torch.from_numpy(rx_real)

    # DeepSIC/DeepRx run with frozen, pretrained weights only (module docstring) - main() only
    # ever constructs deepsic_trainer/deeprx_trainer when which_augment selects it (see
    # load_frozen_augment_weights), so run_deepsic_ekf/run_deeprx_ekf being True implies
    # which_augment is exactly AUGMENT_DEEPSIC/AUGMENT_DEEPRX respectively - no independent
    # "score it without also augmenting with it" mode (see module docstring's scope note).
    # rx_real_t is the same real/imag-interleaved layout evaluate.py's own rx_real uses for these
    # same two trainers (evaluate.py:1013-1022), so it's a drop-in _forward input here too.
    llrs_mat_deepsic_list = llrs_mat_deeprx = None
    if run_deepsic_ekf:
        _, llrs_mat_deepsic_list = deepsic_trainer._forward(rx_real_t, num_bits_pilot, n_users,
                                                             conf.iterations, torch.empty(0))
    if run_deeprx_ekf:
        _, llrs_mat_deeprx = deeprx_trainer._forward(rx_real_t, num_bits_pilot, n_users,
                                                       conf.iterations, torch.empty(0))

    # DMRS is transmitted (and its CE computed, for the LMMSE baseline scoring below) regardless
    # of which_augment - only whether it's fed into ESCNN as a prior is conditional, and on what.
    # which_augment == 'NO_AUGMENT': ESCNNTrainer self-inits a flat-0.5 prior and never reads
    # probs_in in that branch (escnn_trainer.py's _forward/ekf_predict_update/_online_training),
    # so an empty tensor here (matching evaluate.py's own NO_AUGMENT convention) is safe.
    if which_augment == 'AUGMENT_LMMSE':
        probs_for_aug = torch.sigmoid(torch.tensor(llrs_mat_lmmse, dtype=torch.float32))
    elif which_augment == 'AUGMENT_SPHERE':
        probs_for_aug = torch.sigmoid(torch.tensor(llrs_mat_sphere, dtype=torch.float32))
    elif which_augment == 'AUGMENT_DEEPSIC':
        # Matches evaluate.py's own AUGMENT_DEEPSIC prior convention exactly (evaluate.py's
        # run_evaluate, ~line 1272-1275): iteration index [0], not the final iteration - DeepSIC's
        # own scored BER/BLER/MI baseline below uses the final iteration instead (same split
        # evaluate.py makes between the prior it feeds ESCNN and what it reports for DeepSIC
        # itself).
        probs_for_aug = torch.sigmoid(llrs_mat_deepsic_list[0]).cpu().unsqueeze(-1)
    elif which_augment == 'AUGMENT_DEEPRX':
        probs_for_aug = torch.sigmoid(llrs_mat_deeprx).cpu()
    else:
        probs_for_aug = torch.tensor([], dtype=torch.float32)

    def _crc_check_fn(llr_stream, _codec=codec, _crc=crc):
        """Mode 'ekfbpc' (CRC gate): True if the Sionna LDPC decode of one codeword's LLRs (project convention,
        L > 0 <=> bit 1 - same as the BLER decode below) passes CRC (crc_fail_mask: an all-zero decode
        counts as a failure)."""
        dec = _codec.decode(np.asarray(llr_stream, dtype=np.float64).reshape(1, -1))
        return not bool(np.asarray(crc_fail_mask(dec, _crc.decode(dec))).reshape(-1)[0])

    if weights_track_mode == 'ekf' or weights_track_mode in _EKFBP_GATES:
        # tx_ref: the scored slots' true bits, used only for the cos_true diagnostic in the log
        # (never as a measurement) - see ekf_predict_update's docstring.
        escnn_trainer.ekf_predict_update(rx_real_t, num_bits_pilot, n_users, conf.iterations, probs_for_aug,
                                          payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                          tx_ref=torch.from_numpy(tx_bits.astype(np.float32)),
                                          use_bp=(weights_track_mode in _EKFBP_GATES), crc_check_fn=_crc_check_fn,
                                          bp_gate=_EKFBP_GATES.get(weights_track_mode, 'none'))
    elif weights_track_mode == 'ekfrb':
        # Like ekfbp: predict, one update per slot from the slot itself (no CRC, no true bits), then score below.
        escnn_trainer.ekf_predict_only()
        _ekfrb_update(escnn_trainer, codec, crc, rx_real_t, probs_for_aug, tx_bits, num_bits_pilot, n_users,
                      num_res, ldpc_n, group_size_slots, real_bit_idx, group_idx)
    elif weights_track_mode in ('ekfcrc', 'ekfrbht', 'ekfht', 'sgdht', 'ekfis', 'sgdis'):
        # Decision-directed (+ BP fallback for ekfht/sgdht): updated after this group is scored and
        # decoded - see below. EKF modes: the predict runs HERE, before scoring, so detection uses the
        # prior theta_{t|t-1} (predict -> detect -> update); the updates below then skip their own predict.
        # 'ekfis'/'sgdis' (genie, causal): same order, the update after scoring uses the true bits.
        if weights_track_mode in ('ekfcrc', 'ekfrbht', 'ekfht', 'ekfis'):
            escnn_trainer.ekf_predict_only()
    else:
        # escnn_frozen mirrors evaluate.py's own guard before calling _online_training (Adam
        # raises on an empty param list) - same "run the loaded weights statically" fallback
        # ekf_predict_update uses when escnn_load_freeze leaves nothing trainable.
        escnn_frozen = not any(p.requires_grad for nets in escnn_trainer.detector for net in nets
                                for p in net.parameters())
        if escnn_frozen:
            escnn_trainer._tsyn_warn_once('sgd_all_frozen', "escnn_load_freeze leaves nothing "
                                           "trainable - skipping the weight update (running loaded "
                                           "weights statically).", tag='sgd')
        elif weights_track_mode in ('sgdsyn', 'sgdsbp'):
            # Blind loss (no ground truth in L_tent/L_synd - see escnn_trainer._calculate_loss)
            # so it's safe to train directly on this group's own scored data slots -
            # rx_real_t/tx_bits/probs_for_aug are the exact tensors already built above for
            # scoring, no separate calib region generated/transmitted at all (see module
            # docstring). tx_data_t is passed through only for the constant-bit mask and
            # collapse diagnostics, never as supervision. payload_symbols_per_slot=
            # _DMRS_NUM_PAYLOAD_SYMB (not a full 14-symbol slot) is also what tells
            # _train_model there's no primary-detector split and no held-out validation to
            # apply here - see its docstring.
            tx_data_t = torch.from_numpy(tx_bits.astype(np.float32))
            escnn_trainer._online_training(tx_data_t, rx_real_t, num_bits_pilot, n_users,
                                            conf.iterations, conf.epochs, False, probs_for_aug,
                                            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB)
        elif weights_track_mode == 'sgdbce':
            # Practical BCE: train directly on this group's own embedded DMRS pilots instead of
            # a separate calib region - rx_dmrs/known_tx/H_data are already available from the
            # data region's own CE above, no extra transmission needed (see
            # _build_dmrs_bce_training_data's docstring for the full per-user recipe).
            tx_dmrs_t, rx_dmrs_real_t, probs_dmrs, dmrs_real_bit_idx = _build_dmrs_bce_training_data(
                data_result['rx_dmrs'], data_content['known_tx'], layout, H_data,
                n_ants, num_res, n_users, qm, lmmse_noise_var)
            escnn_trainer._online_training(tx_dmrs_t, rx_dmrs_real_t, num_bits_pilot, n_users,
                                            conf.iterations, conf.epochs, False, probs_dmrs,
                                            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                            real_bit_idx=dmrs_real_bit_idx)
        elif weights_track_mode in ('ekfp', 'ekfhtp', 'ekfbpp'):
            # ekfhtp: this call is also its group's predict; the ekfht update after scoring skips its own.
            # ekfbpp: likewise, the ekfbp syndrome update right after it skips its own.
            # EKF counterpart of sgdbce: the same DMRS labels/input/prior (same builder), but one EKF
            # predict for the group + one supervised update per slot, each measuring that slot's own
            # DMRS occasions (rx_dmrs rows are slot-major, len(_DMRS_SYMBOL_LOCAL_IDX) per slot - see
            # _transmit_and_estimate). DMRS is QPSK, so the measurement only covers the 2 labeled bit
            # channels (real_bit_idx); at qm=2 that is every channel. Runs before scoring, like sgdbce.
            tx_dmrs_t, rx_dmrs_real_t, probs_dmrs, dmrs_real_bit_idx = _build_dmrs_bce_training_data(
                data_result['rx_dmrs'], data_content['known_tx'], layout, H_data,
                n_ants, num_res, n_users, qm, lmmse_noise_var)
            escnn_trainer.ekf_predict_update_supervised(rx_dmrs_real_t, tx_dmrs_t, num_bits_pilot, n_users,
                                                         conf.iterations, probs_dmrs,
                                                         payload_symbols_per_slot=len(_DMRS_SYMBOL_LOCAL_IDX),
                                                         ekfi_step=0, log_suffix=" src=DMRS",
                                                         real_bit_idx=dmrs_real_bit_idx)
            if weights_track_mode == 'ekfbpp':
                # ekfbp's update (BP syndrome, no gate) on the scored slots, same call as the 'ekfbp' branch
                # above, linearized at the pilot-updated weights. No second predict.
                escnn_trainer.ekf_predict_update(rx_real_t, num_bits_pilot, n_users, conf.iterations, probs_for_aug,
                                                  payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                  tx_ref=torch.from_numpy(tx_bits.astype(np.float32)),
                                                  use_bp=True, crc_check_fn=_crc_check_fn,
                                                  bp_gate=_EKFBP_GATES['ekfbp'], do_predict=False)
        elif weights_track_mode == 'ekfit':
            # Genie reference for ekfht: one predict, then one supervised update per scored slot with that
            # slot's own true bits (R0 agreement, linearized at the predicted weights) - before scoring,
            # so the _forward below detects this same group with the updated weights. No calib region.
            escnn_trainer.ekf_predict_update_supervised(rx_real_t, torch.from_numpy(tx_bits.astype(np.float32)),
                                                         num_bits_pilot, n_users, conf.iterations, probs_for_aug,
                                                         payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                         ekfi_step=0, log_suffix=" src=TRUE",
                                                         synd_monitor=True)
        elif weights_track_mode == 'sgdbceit':
            # SGD counterpart of ekfit: BCE on this group's own scored slots' true bits, before scoring
            # (no val split - see escnn_trainer._train_model's _no_val_split).
            escnn_trainer._online_training(torch.from_numpy(tx_bits.astype(np.float32)), rx_real_t, num_bits_pilot,
                                            n_users, conf.iterations, conf.epochs, False, probs_for_aug,
                                            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB)
        elif weights_track_mode.startswith('ekfi'):  # DEBUG-LADDER: 'ekfi' (R0) and 'ekfi1'..'ekfi6' (R1..R6)
            # Same separate calib region as sgdbcei (drawn from rng at the same point, so both
            # modes see identical channels/data), but one EKF predict + one update per calib slot
            # with the known calib bits as the measurement instead of epochs of BCE - see
            # ESCNNTrainer.ekf_predict_update_supervised. No train/val split: the EKF has nothing
            # to validate or early-stop, so all calib symbols are measurements.
            tx_calib_t, rx_calib_real_t, probs_for_aug_calib = _build_calib_training_data(
                rng, calib_slots, n_users, num_res, qm, mod_data, layout, codec, crc, ldpc_k, ldpc_n,
                n_ants, h, noise_var, num_bits_pilot, pilot_data_ratio,
                which_augment=which_augment, deepsic_trainer=deepsic_trainer, deeprx_trainer=deeprx_trainer)
            # DEBUG-LADDER (remove after the ekfi -> ekf debug): ekfi<k> = step R<k>. R0-R5 change only
            # the measurement on the calib slots (see ekf_predict_update_supervised). R6 still draws
            # the calib region above (same rng consumption as R0-R5) but discards it and runs ekf's
            # own update on the scored data slots, with their own prior - i.e. ekf except for the
            # extra calib draw. R7 is plain 'ekf'.
            _ekfi_step = _EKFI_STEP_CODES[weights_track_mode]
            if _ekfi_step == 6:
                escnn_trainer.ekf_predict_update(rx_real_t, num_bits_pilot, n_users, conf.iterations, probs_for_aug,
                                                  payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                  tx_ref=torch.from_numpy(tx_bits.astype(np.float32)))
            else:
                escnn_trainer.ekf_predict_update_supervised(rx_calib_real_t, tx_calib_t, num_bits_pilot, n_users,
                                                             conf.iterations, probs_for_aug_calib,
                                                             payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                             ekfi_step=_ekfi_step, crc_check_fn=_crc_check_fn)
        else:  # 'sgdbcei'
            # Supervised loss - can't train on the same bits it's about to be scored against, so
            # build a separate calib_slots-sized region, the same DMRS+payload way as the scored
            # data above - never scored, only trained on (see module docstring).
            tx_calib_t, rx_calib_real_t, probs_for_aug_calib = _build_calib_training_data(
                rng, calib_slots, n_users, num_res, qm, mod_data, layout, codec, crc, ldpc_k, ldpc_n,
                n_ants, h, noise_var, num_bits_pilot, pilot_data_ratio,
                which_augment=which_augment, deepsic_trainer=deepsic_trainer, deeprx_trainer=deeprx_trainer)
            # payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB here only turns off the
            # primary-detector cut (see escnn_trainer._train_model's docstring) - the normal
            # train/val split still applies since this is a real supervised fit with genuine
            # unseen calib data to validate against, unlike the other sgd_* modes above.
            escnn_trainer._online_training(tx_calib_t, rx_calib_real_t, num_bits_pilot, n_users,
                                            conf.iterations, conf.epochs, False, probs_for_aug_calib,
                                            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB)
    _, llrs_mat_list = escnn_trainer._forward(rx_real_t, num_bits_pilot, n_users, conf.iterations, probs_for_aug)
    escnn_llrs = llrs_mat_list[-1].squeeze(-1).cpu().numpy()   # (symbols, num_bits_pilot*n_users, num_res)

    # BER (hard decisions) + build the LDPC-decoder-input LLR streams BLER/MI need below.
    # Stream layout matches SyndromeLoss/_syndrome_component's convention (symbol-major, then
    # bit-in-symbol, then RE), which is also encode_pilots' own tx_bits layout - so a plain
    # reshape(-1) lines both up with no reordering needed.
    ber_escnn_num = ber_escnn_den = ber_lmmse_num = ber_lmmse_den = 0
    ber_escnn_user, ber_lmmse_user = [], []
    escnn_stream = np.zeros((n_users, group_size_slots * ldpc_n))
    lmmse_stream = np.zeros((n_users, group_size_slots * ldpc_n))
    tx_stream = np.zeros((n_users, group_size_slots * ldpc_n))
    lmmse_llr_scored_by_user = [None] * n_users
    lmmse_user_by_user = [None] * n_users
    tx_user_by_user = [None] * n_users
    for user in range(n_users):
        tx_user = tx_bits[:, user, :].reshape(num_symbols, qm, num_res)

        escnn_user_llr = escnn_llrs[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, :][:, real_bit_idx, :]
        escnn_user = (escnn_user_llr > 0).astype(int)
        n_err_escnn = int((escnn_user != tx_user).sum())
        ber_escnn_num += n_err_escnn
        ber_escnn_den += tx_user.size
        ber_escnn_user.append(n_err_escnn / tx_user.size)

        lmmse_user = detected_word_lmmse[:, user, :].reshape(num_symbols, num_bits_pilot, num_res)[:, real_bit_idx, :]
        n_err_lmmse = int((lmmse_user != tx_user).sum())
        ber_lmmse_num += n_err_lmmse
        ber_lmmse_den += tx_user.size
        ber_lmmse_user.append(n_err_lmmse / tx_user.size)

        escnn_stream[user] = escnn_user_llr.reshape(-1)
        lmmse_llr_full = llrs_mat_lmmse[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, :, 0]
        lmmse_llr_scored = lmmse_llr_full[:, real_bit_idx, :]
        lmmse_stream[user] = lmmse_llr_scored.reshape(-1)
        tx_stream[user] = tx_user.reshape(-1)

        lmmse_llr_scored_by_user[user] = lmmse_llr_scored
        lmmse_user_by_user[user] = lmmse_user
        tx_user_by_user[user] = tx_user

    # BLER: per-slot LDPC decode + CRC check, same mechanism evaluate.py uses
    # (codec.decode -> crc.decode -> crc_fail_mask), over the data slots only. Also drives
    # [llr-diag] (LMMSE only - see _llr_diag_line), printed per (slot, user) here rather than
    # once per whole group so each line can be tagged with whether THIS slot's LDPC decode
    # actually failed CRC.
    symbols_per_slot = num_symbols // group_size_slots
    bler_escnn_fail = np.zeros(n_users, dtype=int)
    bler_lmmse_fail = np.zeros(n_users, dtype=int)
    escnn_decoded_slots, escnn_fail_slots = [], []   # kept for weights_track_mode='ekfcrc'/'ekfht'
    lmmse_decoded_slots, lmmse_fail_slots = [], []   # ditto - LMMSE decodes are a second label source
    escnn_out_slots = []   # weights_track_mode='ekfrbht': the decoder's output LLRs of the coded bits
    for slot in range(group_size_slots):
        win = slice(slot * ldpc_n, (slot + 1) * ldpc_n)
        decoded_escnn = codec.decode(escnn_stream[:, win])
        escnn_fail = crc_fail_mask(decoded_escnn, crc.decode(decoded_escnn))
        bler_escnn_fail += escnn_fail.astype(int)
        escnn_decoded_slots.append(decoded_escnn)
        escnn_fail_slots.append(np.asarray(escnn_fail).reshape(-1).astype(bool))
        decoded_lmmse = codec.decode(lmmse_stream[:, win])
        lmmse_fail = crc_fail_mask(decoded_lmmse, crc.decode(decoded_lmmse))
        bler_lmmse_fail += lmmse_fail.astype(int)
        lmmse_decoded_slots.append(decoded_lmmse)
        lmmse_fail_slots.append(np.asarray(lmmse_fail).reshape(-1).astype(bool))

        _log_out = weights_track_mode in ('ekfis', 'ekfit', 'ekfrbht') and getattr(conf, 'log_train_every_epochs', 0) > 0
        if weights_track_mode == 'ekfrbht' or _log_out:
            # The same decoder's output LLRs of the transmitted bits: ekfrbht's labels, and the [llrout] log line
            escnn_out = codec.decode_soft(escnn_stream[:, win])
            escnn_out_slots.append(escnn_out)
            _outs = {n_it: codec.decode_soft(escnn_stream[:, win], n_it) for n_it in escnn_trainer.LLR_ITER_LOG} if _log_out else {}
            for user in range(n_users if _log_out else 0):
                escnn_trainer.llr_iter_stats_log(escnn_stream[user, win],
                                                 {**{k: v[user] for k, v in _outs.items()}, codec._num_iter: escnn_out[user]},
                                                 tx_stream[user, win], not escnn_fail_slots[-1][user],
                                                 f"det=escnn group={group_idx} slot={slot} user={user}")
                escnn_trainer.out_llr_stats_log(escnn_stream[user, win], escnn_out[user], tx_stream[user, win],
                                                not escnn_fail_slots[-1][user],
                                                f"det=escnn group={group_idx} slot={slot} user={user}", num_res=num_res)

        sym_win = slice(slot * symbols_per_slot, (slot + 1) * symbols_per_slot)
        for user in range(n_users):
            print(_llr_diag_line(conf.snr, group_idx, slot, user,
                                  lmmse_llr_scored_by_user[user][sym_win],
                                  lmmse_user_by_user[user][sym_win],
                                  tx_user_by_user[user][sym_win],
                                  bool(lmmse_fail[user])),
                  flush=True)
    bler_escnn_user = (bler_escnn_fail / group_size_slots).tolist()
    bler_lmmse_user = (bler_lmmse_fail / group_size_slots).tolist()

    if weights_track_mode == 'ekfis':
        # Causal genie: this group was scored above with the prior weights (predict already ran before
        # scoring); now one supervised update per slot with the true bits - it only affects later groups.
        escnn_trainer.ekf_predict_update_supervised(rx_real_t, torch.from_numpy(tx_bits.astype(np.float32)),
                                                     num_bits_pilot, n_users, conf.iterations, probs_for_aug,
                                                     payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB,
                                                     ekfi_step=0, log_suffix=" src=TRUE", do_predict=False,
                                                     synd_monitor=True)

    if weights_track_mode == 'sgdis':
        # SGD counterpart of ekfis: sgdbceit's BCE on the true bits, but after this group was scored above
        # with the weights left by the previous groups - it only affects later groups.
        if not any(p.requires_grad for nets in escnn_trainer.detector for net in nets for p in net.parameters()):
            escnn_trainer._tsyn_warn_once('sgd_all_frozen', "escnn_load_freeze leaves nothing trainable - "
                                           "skipping the weight update (running loaded weights statically).", tag='sgd')
        else:
            escnn_trainer._online_training(torch.from_numpy(tx_bits.astype(np.float32)), rx_real_t, num_bits_pilot,
                                            n_users, conf.iterations, conf.epochs, False, probs_for_aug,
                                            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB)

    if weights_track_mode in _CRC_MODES:
        if not getattr(conf, 'escnn_ekf_lmmse_crc', True):
            # Labels only from ESCNN's own decode (LMMSE's BLER above is not affected).
            lmmse_fail_slots = [np.ones(n_users, dtype=bool) for _ in range(group_size_slots)]
        # Causal: this group was scored above with the prior weights; the update only affects later groups.
        if weights_track_mode == 'sgdht':
            _sgdht_update(escnn_trainer, codec, rx_real_t, probs_for_aug, tx_bits,
                          escnn_decoded_slots, escnn_fail_slots, lmmse_decoded_slots, lmmse_fail_slots,
                          num_bits_pilot, n_users, num_res, ldpc_n, group_idx)
        else:
            _ekfcrc_update(escnn_trainer, codec, rx_real_t, probs_for_aug, tx_bits,
                           escnn_decoded_slots, escnn_fail_slots, lmmse_decoded_slots, lmmse_fail_slots,
                           num_bits_pilot, n_users, num_res, ldpc_n, group_idx,
                           hybrid=(weights_track_mode in ('ekfht', 'ekfhtp')),
                           rb_out_slots=(escnn_out_slots if weights_track_mode == 'ekfrbht' else None),
                           do_predict=False)   # predict already ran before scoring (ekf_predict_only; ekfhtp: the DMRS update)

        if weights_track_mode in ('ekfht', 'sgdht', 'ekfhtp', 'ekfrbht'):
            _rd_tag = weights_track_mode
            # Re-decode (always on for ekfht and sgdht): one detection <-> adaptation iteration on the slots/users where BOTH
            # decoders failed (the receiver has no correct block for them). The hybrid update above
            # already applied BP's syndrome step (ekfrbht: the reliable bits) on exactly those slots; re-run ESCNN with the updated
            # weights on the same received slot and decode again. The re-run output becomes the
            # receiver's final output for those (slot, user)s (BER/BLER/MI below use it); a pass
            # yields exact labels for a second, label-only EKF update (no second predict).
            # Slots where only ESCNN failed are not re-run: LMMSE already delivered that block, and
            # re-running there would just credit ESCNN's BLER with LMMSE's success.
            both_fail = np.array([escnn_fail_slots[s] & lmmse_fail_slots[s] for s in range(group_size_slots)])
            if both_fail.any():
                _, llrs_rd = escnn_trainer._forward(rx_real_t, num_bits_pilot, n_users, conf.iterations,
                                                    probs_for_aug)
                llr_rd = llrs_rd[-1].squeeze(-1).cpu().numpy()
                rd_decoded = list(escnn_decoded_slots)
                rd_pass = np.zeros_like(both_fail)
                for slot in np.nonzero(both_fail.any(axis=1))[0]:
                    win = slice(slot * ldpc_n, (slot + 1) * ldpc_n)
                    for user in range(n_users):
                        if both_fail[slot, user]:
                            s_rd = llr_rd[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, :][:, real_bit_idx, :]
                            escnn_stream[user, win] = s_rd.reshape(-1)[win]
                    dec_rd = codec.decode(escnn_stream[:, win])
                    fail_rd = np.asarray(crc_fail_mask(dec_rd, crc.decode(dec_rd))).reshape(-1).astype(bool)
                    rd_decoded[slot] = dec_rd
                    for user in range(n_users):
                        if both_fail[slot, user] and not fail_rd[user]:
                            rd_pass[slot, user] = True
                            bler_escnn_fail[user] -= 1
                print(f"[{_rd_tag}-rd] group={group_idx} rerun={int(both_fail.sum())} "
                      f"passed={int(rd_pass.sum())}", flush=True)
                # BER/BLER from the final streams (BER counts the same bits as the per-user loop above).
                err_user = ((escnn_stream > 0).astype(int) != tx_stream.astype(int)).sum(axis=1)
                ber_escnn_user = (err_user / tx_stream.shape[1]).tolist()
                ber_escnn_num, ber_escnn_den = int(err_user.sum()), int(tx_stream.size)
                bler_escnn_user = (bler_escnn_fail / group_size_slots).tolist()
                if rd_pass.any():
                    _rd_args = (escnn_trainer, codec, rx_real_t, probs_for_aug, tx_bits,
                                rd_decoded, [~rd_pass[s] for s in range(group_size_slots)],
                                rd_decoded, [np.ones(n_users, dtype=bool)] * group_size_slots,
                                num_bits_pilot, n_users, num_res, ldpc_n, group_idx)
                    if weights_track_mode == 'sgdht':
                        _sgdht_update(*_rd_args, labels_only=True, tag='sgdht-rd-label')
                    else:
                        _ekfcrc_update(*_rd_args, hybrid=False, do_predict=False,
                                       tag=('ekfrbht' if weights_track_mode == 'ekfrbht' else 'ekfht') + '-rd-label')

    if mcs_codec is not None:
        # low_rate_track: all of the above (decodes, labels, re-decode) was the tracking, at _LOW_RATE_TRACK_R. The BLERs are
        # measured at the MCS's code rate, on the same LLRs as the BER and the MI - those don't depend on the flag.
        fail_mcs = _mcs_rate_fail(mcs_codec, tx_stream, {'escnn': escnn_stream, 'lmmse': lmmse_stream}, ldpc_n,
                                  group_size_slots, group_idx)
        print(f"[lrt] group={group_idx} R_track={_LOW_RATE_TRACK_R} fail_track_escnn={int(bler_escnn_fail.sum())} "
              f"fail_track_lmmse={int(bler_lmmse_fail.sum())} fail_mcs_escnn={int(fail_mcs['escnn'].sum())} "
              f"fail_mcs_lmmse={int(fail_mcs['lmmse'].sum())} of {group_size_slots * n_users}", flush=True)
        bler_escnn_fail, bler_lmmse_fail = fail_mcs['escnn'], fail_mcs['lmmse']
        bler_escnn_user = (bler_escnn_fail / group_size_slots).tolist()
        bler_lmmse_user = (bler_lmmse_fail / group_size_slots).tolist()

    # MI: genie-aided (ground-truth tx bits available since every slot is a known pilot),
    # from the same LDPC-decoder-input LLR/tx streams BLER used. The streams are kept for
    # _write_mi_ece_csvs (per-user MI, and MI/ECE over the whole run).
    llr_streams = {'tx': tx_stream, 'escnn': escnn_stream, 'lmmse': lmmse_stream}

    def _score_extra(name: str, llr_3d: np.ndarray, hard_flat: np.ndarray = None) -> dict:
        """BER/BLER/MI for one of the optional extra detectors (Sphere/DeepSIC/DeepRx), same
        recipe as the LMMSE/ESCNN blocks above (codec.decode -> crc.decode -> crc_fail_mask for
        BLER, calc_mi_from_ldpc for MI) - factored out since up to three of these can be active
        in one run. llr_3d: (num_symbols, num_bits_pilot*n_users, num_res), same convention as
        escnn_llrs above (llrs_mat_list[-1].squeeze(-1)). hard_flat, when given (Sphere only -
        its joint-ML hard decision, detected_word_sphere, genuinely differs from its own
        per-bit LLR sign, unlike DeepSIC/DeepRx where _compute_output's BPSK-demod hard decision
        is mathematically identical to thresholding their LLR at 0): (num_symbols*num_bits_pilot,
        n_users, num_res) in the detected_word_lmmse convention. Closes over this call's
        tx_bits/tx_stream/codec/crc/etc., all fixed for the whole group regardless of detector."""
        ber_num = ber_den = 0
        ber_user = []
        stream = np.zeros((n_users, group_size_slots * ldpc_n))
        for user in range(n_users):
            tx_user = tx_bits[:, user, :].reshape(num_symbols, qm, num_res)
            llr_user = llr_3d[:, user * num_bits_pilot:(user + 1) * num_bits_pilot, :][:, real_bit_idx, :]
            if hard_flat is not None:
                hard_user = hard_flat[:, user, :].reshape(num_symbols, num_bits_pilot, num_res)[:, real_bit_idx, :]
            else:
                hard_user = (llr_user > 0).astype(int)
            n_err = int((hard_user != tx_user).sum())
            ber_num += n_err
            ber_den += tx_user.size
            ber_user.append(n_err / tx_user.size)
            stream[user] = llr_user.reshape(-1)
        fail = np.zeros(n_users, dtype=int)
        for slot in range(group_size_slots if mcs_codec is None else 0):
            win = slice(slot * ldpc_n, (slot + 1) * ldpc_n)
            decoded = codec.decode(stream[:, win])
            fail += crc_fail_mask(decoded, crc.decode(decoded)).astype(int)
        if mcs_codec is not None:
            fail = _mcs_rate_fail(mcs_codec, tx_stream, {name: stream}, ldpc_n, group_size_slots, group_idx)[name]
        llr_streams[name] = stream
        return {
            f'ber_{name}': ber_num / ber_den, f'ber_{name}_user': ber_user,
            f'bler_{name}': float(fail.sum() / (group_size_slots * n_users)),
            f'bler_{name}_user': (fail / group_size_slots).tolist(),
            f'mi_{name}': float(calc_mi_from_ldpc(tx_stream, stream)),
        }

    extra_results = {}
    if run_sphere_ekf:
        extra_results.update(_score_extra('sphere', llrs_mat_sphere.squeeze(-1), hard_flat=detected_word_sphere))
    if run_deepsic_ekf:
        extra_results.update(_score_extra('deepsic', llrs_mat_deepsic_list[-1].cpu().numpy()))
    if run_deeprx_ekf:
        extra_results.update(_score_extra('deeprx', llrs_mat_deeprx.squeeze(-1).cpu().numpy()))

    return {
        **extra_results,
        'ber_escnn': ber_escnn_num / ber_escnn_den, 'ber_lmmse': ber_lmmse_num / ber_lmmse_den,
        'ber_escnn_user': ber_escnn_user, 'ber_lmmse_user': ber_lmmse_user,
        'bler_escnn': float(bler_escnn_fail.sum() / (group_size_slots * n_users)),
        'bler_lmmse': float(bler_lmmse_fail.sum() / (group_size_slots * n_users)),
        'bler_escnn_user': bler_escnn_user, 'bler_lmmse_user': bler_lmmse_user,
        'mi_escnn': float(calc_mi_from_ldpc(tx_stream, escnn_stream)),
        'mi_lmmse': float(calc_mi_from_ldpc(tx_stream, lmmse_stream)),
        'llr_streams': llr_streams,
        'num_symbols': num_symbols,
        'h_abs_per_re': h_abs_per_re, 'h_abs_true_per_re': h_abs_true_per_re,
        'h_angle_per_re': h_angle_per_re, 'h_angle_true_per_re': h_angle_true_per_re,
        'h_abs_true_untrunc_per_re': h_abs_true_untrunc_per_re,
        'h_angle_true_untrunc_per_re': h_angle_true_untrunc_per_re,
        'h_abs_ground_truth_per_re': h_abs_ground_truth_per_re,
        'h_angle_ground_truth_per_re': h_angle_ground_truth_per_re,
        'sinr_per_re': sinr_per_re,
        # Full LLR-generation chain for this group (LMMSE only), so the raw arrays behind
        # everything [llr-diag] summarizes can be dumped to disk instead of re-deriving more
        # scalar stats one at a time - see main()'s save_diag H5 write.
        'tx_bits': tx_bits,
        'llrs_mat_lmmse': llrs_mat_lmmse,
        'detected_word_lmmse': detected_word_lmmse,
        'equalized_lmmse': equalized_lmmse,
        'H_data': H_data.cpu().numpy() if hasattr(H_data, 'cpu') else H_data,
        # noise_var actually fed into this group's LMMSE math (conf.override_noise_var switches
        # between the genie theoretical noise_var and noise_var_est below - see this function's
        # override_noise_var handling above) plus the raw pilot-residual estimate itself, so a
        # run with override_noise_var=True can still see what the estimate WOULD have been.
        'ta': ta, 'noise_var_est': noise_var_est,
        'lmmse_noise_var': lmmse_noise_var,
    }


# ---------------------------------------------------------------------------------------------
# which_augment='ONLY_DEEPSIC': no ESCNN at all. DeepSIC is the tracked detector, with the
# same Kalman filter and escnn_ekf_* settings as ESCNN's 'ekfit' (see
# DeepSICTrainer.ekf_predict_update_supervised), and LMMSE is the reference. The
# payload is CRC+LDPC coded, one codeword per slot and user, exactly as in main()/run_group (BER, BLER
# and MI). Only with mcs=-1 (modulation from mod_data) is it uncoded - then BER and MI, no BLER.
# weights_track_mode: 'ekfit' (genie: one EKF update per scored slot with that slot's true bits, then
# the group is detected and scored with the updated weights), 'ekfis' (causal genie: as 'ekfit', but the
# group is scored with the predicted weights first, and the update only affects later groups),
# 'aura' (causal like 'ekfis', but with AURA's full-weight EKF and its default settings instead of ours -
# Gerson et al., AURA-Receiver repo, see DeepSICTrainer.ekf_aura_update; escnn_ekf_* are not used) or
# 'notrack' (frozen DeepSIC).
# ---------------------------------------------------------------------------------------------
_ONLY_DEEPSIC_TRACK_MODES = ('ekfit', 'ekfis', 'aura', 'notrack')


def _score_ber_mi(llr_3d: np.ndarray, tx_bits: np.ndarray, num_symbols: int, qm: int, num_bits: int,
                  num_res: int, n_users: int, real_bit_idx, hard_flat: np.ndarray = None,
                  codec: LDPC5GCodec = None, crc: CRC5GCodec = None, ldpc_n: int = 0) -> dict:
    """BER, MI and (codec given) BLER of one detector, the same recipe as run_group's
    LMMSE/ESCNN/_score_extra blocks. llr_3d: (num_symbols, num_bits*n_users, num_res), llr > 0 <=> bit 1.
    hard_flat (LMMSE's detected_word): (num_symbols*num_bits, n_users, num_res); else sign of the LLR.
    codec=None (uncoded, mcs=-1): no 'bler'/'bler_user' in the result."""
    ber_num = ber_den = 0
    ber_user = []
    stream = np.zeros((n_users, num_symbols * qm * num_res))
    tx_stream = np.zeros((n_users, num_symbols * qm * num_res))
    for user in range(n_users):
        tx_user = tx_bits[:, user, :].reshape(num_symbols, qm, num_res)
        llr_user = llr_3d[:, user * num_bits:(user + 1) * num_bits, :][:, real_bit_idx, :]
        if hard_flat is not None:
            hard_user = hard_flat[:, user, :].reshape(num_symbols, num_bits, num_res)[:, real_bit_idx, :]
        else:
            hard_user = (llr_user > 0).astype(int)
        n_err = int((hard_user != tx_user).sum())
        ber_num += n_err
        ber_den += tx_user.size
        ber_user.append(n_err / tx_user.size)
        stream[user] = llr_user.reshape(-1)
        tx_stream[user] = tx_user.reshape(-1)
    result = {'ber': ber_num / ber_den, 'ber_user': ber_user, 'tx_stream': tx_stream, 'stream': stream,
              'mi': float(calc_mi_from_ldpc(tx_stream, stream))}
    if codec is not None:
        num_slots = stream.shape[1] // ldpc_n
        fail = np.zeros(n_users, dtype=int)
        for slot in range(num_slots):
            decoded = codec.decode(stream[:, slot * ldpc_n:(slot + 1) * ldpc_n])
            fail += crc_fail_mask(decoded, crc.decode(decoded)).astype(int)
        result['bler'] = float(fail.sum() / (num_slots * n_users))
        result['bler_user'] = (fail / num_slots).tolist()
    return result


def run_group_deepsic_only(deepsic_trainer: DeepSICTrainer, rng: np.random.Generator, qm: int, mod_data: int,
                           n_users: int, n_ants: int, num_res: int, noise_var: float, h: np.ndarray,
                           group_size_slots: int, layout: dict, group_idx: int, base_index: int,
                           base_cfo: float = 0.0, cfo_drift: float = 0.0, codec: LDPC5GCodec = None,
                           crc: CRC5GCodec = None, ldpc_k: int = 0, ldpc_n: int = 0) -> dict:
    """ONLY_DEEPSIC counterpart of run_group: same channel/CFO stepping, same DMRS+payload slot
    structure (CRC+LDPC-coded payload, uncoded when codec=None), transmit and DMRS channel estimate,
    same LMMSE baseline - but no ESCNN, and DeepSIC tracked ('ekfit', 'ekfis', 'aura') or frozen
    ('notrack') instead."""
    elapsed_slots = group_idx * group_size_slots
    conf.set_value('channel_drift_base_index', base_index + elapsed_slots)
    conf.set_value('cfo', base_cfo + cfo_drift * elapsed_slots * SLOT_LENGTH_SEC)
    weights_track_mode = getattr(conf, 'weights_track_mode', 'ekfit')

    data_content = _generate_region_content(rng, group_size_slots, n_users, num_res, qm, mod_data,
                                             layout, codec, crc, ldpc_k, ldpc_n)
    data_result = _transmit_and_estimate(data_content, n_ants, num_res, n_users, h, noise_var,
                                          estimate_noise_var=True)
    tx_bits, rx_data, H_data = data_result['tx_bits'], data_result['rx_payload'], data_result['H_est']
    ta = _log_ta(group_idx, H_data)
    rx_data_t = torch.from_numpy(rx_data)
    noise_var_est = data_result['noise_var_est']

    # LMMSE baseline - the same noise_var handling and per-RE equalize/demap run_group uses.
    lmmse_noise_var = noise_var if getattr(conf, 'override_noise_var', True) else noise_var_est
    ici_nv = genie_ici_noise_var(H_data, mod_data)
    if ici_nv > 0:
        lmmse_noise_var = lmmse_noise_var + ici_nv
    num_symbols = rx_data.shape[0]
    pilot_data_ratio = 1.0
    real_bit_idx = relevant_indices(qm, pilot_data_ratio)
    detected_word_lmmse = np.zeros((num_symbols * qm, n_users, num_res))
    llrs_mat_lmmse = np.zeros((num_symbols, qm * n_users, num_res, 1))
    for re in range(num_res):
        equalized, postEqSINR = lmmse_equalize_mmse(H_data[re], rx_data_t, lmmse_noise_var, re, mod_data)
        LmmseDemod(equalized, postEqSINR, qm, re, llrs_mat_lmmse, detected_word_lmmse, pilot_data_ratio,
                   llr_scale=LMMSE_MAXLOG_LLR_SCALE)

    rx_real = np.empty((num_symbols, n_ants * 2, num_res), dtype=np.float32)
    rx_real[:, 0::2, :] = rx_data.real.astype(np.float32)
    rx_real[:, 1::2, :] = rx_data.imag.astype(np.float32)
    rx_real_t = torch.from_numpy(rx_real)

    track_stats = {}
    if weights_track_mode == 'ekfit':
        track_stats = deepsic_trainer.ekf_predict_update_supervised(
            rx_real_t, torch.from_numpy(tx_bits.astype(np.float32)), qm, n_users, conf.iterations,
            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB)
    elif weights_track_mode == 'ekfis':
        # Same order as ESCNN's 'ekfis' in run_group: predict -> detect/score -> update (below).
        deepsic_trainer.ekf_predict_only()

    _, llrs_mat_deepsic_list = deepsic_trainer._forward(rx_real_t, qm, n_users, conf.iterations, torch.empty(0))
    sc_deepsic = _score_ber_mi(llrs_mat_deepsic_list[-1].cpu().numpy(), tx_bits, num_symbols, qm, qm,
                               num_res, n_users, real_bit_idx, codec=codec, crc=crc, ldpc_n=ldpc_n)
    sc_lmmse = _score_ber_mi(llrs_mat_lmmse[..., 0], tx_bits, num_symbols, qm, qm, num_res, n_users,
                             real_bit_idx, hard_flat=detected_word_lmmse, codec=codec, crc=crc, ldpc_n=ldpc_n)

    if weights_track_mode == 'ekfis':
        # Causal genie: this group was scored above with the prior weights (predict already ran before
        # scoring); now one supervised update per slot with the true bits - it only affects later groups.
        track_stats = deepsic_trainer.ekf_predict_update_supervised(
            rx_real_t, torch.from_numpy(tx_bits.astype(np.float32)), qm, n_users, conf.iterations,
            payload_symbols_per_slot=_DMRS_NUM_PAYLOAD_SYMB, do_predict=False)
    elif weights_track_mode == 'aura':
        # Same causal order: scored above with the weights left by the previous groups, then AURA's EKF
        # (its own predict + update per symbol) runs on this group's true bits.
        track_stats = deepsic_trainer.ekf_aura_update(
            rx_real_t, torch.from_numpy(tx_bits.astype(np.float32)), qm, n_users, conf.iterations)

    bler = {} if codec is None else {
        'bler_deepsic': sc_deepsic['bler'], 'bler_deepsic_user': sc_deepsic['bler_user'],
        'bler_lmmse': sc_lmmse['bler'], 'bler_lmmse_user': sc_lmmse['bler_user']}
    return {**bler, 'ber_deepsic': sc_deepsic['ber'], 'ber_deepsic_user': sc_deepsic['ber_user'],
            'mi_deepsic': sc_deepsic['mi'], 'mi_lmmse': sc_lmmse['mi'],
            'ber_lmmse': sc_lmmse['ber'], 'ber_lmmse_user': sc_lmmse['ber_user'],
            'llr_streams': {'tx': sc_deepsic['tx_stream'], 'deepsic': sc_deepsic['stream'],
                            'lmmse': sc_lmmse['stream']},
            'ta': ta, 'noise_var_est': noise_var_est, 'lmmse_noise_var': lmmse_noise_var, 'track': track_stats}


def _main_deepsic_only():
    """main() for which_augment='ONLY_DEEPSIC' (see the block comment above run_group_deepsic_only).
    The DeepSIC weights come from the 'deepsic' entry of a checkpoint found through
    load_escnn_weights_tag ('auto' or an explicit tag): first a DeepSIC-only one (evaluate.py with
    which_augment=ONLY_DEEPSIC and save_escnn_weights, DSONLY token in the name), else an
    AUGMENT_DEEPSIC one (evaluate.py with which_augment=AUGMENT_DEEPSIC, run_deepsic and
    save_escnn_weights) - whose ESCNN weights are never loaded. mcs > -1: LDPC-coded payload at that
    mcs's modulation and code rate, as in main(). mcs=-1: uncoded, modulation from mod_data."""
    weights_track_mode = getattr(conf, 'weights_track_mode', 'ekf')
    if weights_track_mode not in _ONLY_DEEPSIC_TRACK_MODES:
        raise NotImplementedError(f"which_augment=ONLY_DEEPSIC supports weights_track_mode in "
                                  f"{_ONLY_DEEPSIC_TRACK_MODES}, got {weights_track_mode!r}.")
    primary = str(getattr(conf, 'load_escnn_weights_primary', '') or '').strip()
    if primary:
        raise ValueError(f"which_augment=ONLY_DEEPSIC: load_escnn_weights_primary={primary!r} is not supported "
                         f"(leave it empty).")
    if getattr(conf, 'low_rate_track', False):
        raise NotImplementedError("low_rate_track isn't implemented for which_augment='ONLY_DEEPSIC'")
    if conf.mcs <= -1 and not hasattr(conf, 'mod_data'):
        raise ValueError("which_augment=ONLY_DEEPSIC with mcs=-1 (uncoded) needs mod_data set.")
    if getattr(conf, 'mod_pilot', -1) > 0:
        raise NotImplementedError("which_augment=ONLY_DEEPSIC: mod_pilot padding isn't supported. Set mod_pilot <= 0.")

    # Checkpoint lookup ('auto' tag and the explicit-tag augment check): first a DeepSIC-only
    # checkpoint (evaluate.py's ONLY_DEEPSIC, DSONLY token), else the 'deepsic' entry of an
    # AUGMENT_DEEPSIC one (aDEEPSIC token, saved together with its ESCNN).
    tag_in = conf.load_escnn_weights_tag

    def _lookup(aug):
        conf.set_value('which_augment', aug)
        try:
            resolve_auto_escnn_weights_tag()
            return _resolve_pretrained_weights_path()
        except (AssertionError, FileNotFoundError, ValueError):
            conf.set_value('load_escnn_weights_tag', tag_in)
            raise
        finally:
            conf.set_value('which_augment', 'ONLY_DEEPSIC')

    try:
        best_weights_path = _lookup('ONLY_DEEPSIC')
    except (AssertionError, FileNotFoundError, ValueError) as e:
        print(f"[drift] no ONLY_DEEPSIC checkpoint for load_escnn_weights_tag={tag_in!r} ({e}) - "
              f"trying an AUGMENT_DEEPSIC one", flush=True)
        best_weights_path = _lookup('AUGMENT_DEEPSIC')

    n_users, n_ants, num_res = conf.n_users, conf.n_ants, conf.num_res
    if conf.mcs > -1:
        qm, code_rate = get_mcs(conf.mcs)
        qm = int(qm)
    else:
        qm, code_rate = int(np.log2(conf.mod_data)), None
    mod_data = int(2 ** qm)
    _check_output_name_lengths(n_users, mod_data, code_rate)
    codec = crc = None
    ldpc_k = ldpc_n = 0
    if code_rate is not None:   # same codeword sizing as main(): one codeword per slot and user
        ldpc_n = int(num_res * _DMRS_NUM_PAYLOAD_SYMB * qm)
        ldpc_k = int(ldpc_n * code_rate)
        crc_length = 24 if ldpc_k > 3824 else 16
        codec = LDPC5GCodec(k=ldpc_k + crc_length, n=ldpc_n)
        crc = CRC5GCodec(crc_length)
        # The CRC is on top of ldpc_k, so with few REs the rate the decoder sees is well above code_rate.
        print(f"[ldpc] n={ldpc_n} k={ldpc_k}+{crc_length} CRC: code_rate={code_rate:.3f}, "
              f"rate with CRC={(ldpc_k + crc_length) / ldpc_n:.3f}", flush=True)
    rng = np.random.default_rng(seed=conf.seed)
    layout = dmrs_layout(n_users, num_res)
    noise_var = 10 ** (-0.1 * conf.snr) * CONSTELLATION_FACTOR[mod_data]
    h = SEDChannel.calculate_channel(n_ants, n_users, num_res)

    deepsic_trainer, _ = load_frozen_augment_weights(best_weights_path, 'AUGMENT_DEEPSIC', qm, n_users, n_ants)
    if weights_track_mode in ('ekfit', 'ekfis', 'aura'):
        deepsic_trainer.unfreeze_for_tracking()

    group_size_slots = max(1, int(getattr(conf, 'slots_per_group', 1)))
    base_index = int(getattr(conf, 'channel_drift_base_index', 0))
    base_cfo = float(conf.cfo)
    cfo_drift = float(getattr(conf, 'cfo_drift', 0.0))
    pilot_size_bits = int(getattr(conf, 'pilot_size', -1))
    if pilot_size_bits <= 0:
        raise ValueError(f"pilot_size={pilot_size_bits} - ekf.py needs pilot_size set > 0 (bits).")
    num_groups = (pilot_size_bits // qm) // (NUM_SYMB_PER_SLOT * group_size_slots)
    if num_groups == 0:
        raise ValueError(f"pilot_size={pilot_size_bits} bits isn't enough for one group of "
                         f"{NUM_SYMB_PER_SLOT * group_size_slots} symbols.")
    print(f"[drift] {num_groups} groups x {group_size_slots} slot(s)/group "
          f"({_DMRS_NUM_PAYLOAD_SYMB}/{NUM_SYMB_PER_SLOT} payload symbols/slot, "
          f"{'uncoded' if codec is None else 'LDPC'}), "
          f"track_mode={weights_track_mode}, which_augment=ONLY_DEEPSIC, iterations={conf.iterations}, "
          f"ekf dynamics={getattr(conf, 'escnn_ekf_dynamics', 'ar1')} alpha={getattr(conf, 'escnn_ekf_alpha', 0.99)} "
          f"sigma_p0={getattr(conf, 'escnn_ekf_sigma_p0', 0.1)} sigma_q={getattr(conf, 'escnn_ekf_sigma_q', 0.01)} "
          f"r_floor={getattr(conf, 'escnn_ekf_r_floor', 0.4)} r_scale={getattr(conf, 'escnn_ekf_r_scale', 1.0)}, "
          f"starting at channel_drift_base_index={base_index}, cfo={base_cfo}"
          f"{'' if cfo_drift == 0 else f' (drift={cfo_drift} scs/sec)'}, SNR={conf.snr}dB, mcs={conf.mcs}",
          flush=True)

    results = []
    for g in range(num_groups):
        stats = run_group_deepsic_only(deepsic_trainer, rng, qm, mod_data, n_users, n_ants, num_res, noise_var, h,
                                       group_size_slots, layout, g, base_index, base_cfo=base_cfo,
                                       cfo_drift=cfo_drift, codec=codec, crc=crc, ldpc_k=ldpc_k, ldpc_n=ldpc_n)
        slot_lo = base_index + g * group_size_slots
        stats['channel_drift_base_index'] = slot_lo
        results.append(stats)
        tr = stats['track']
        track_txt = (f" ekf_updates={tr['num_updates']} mean_dtheta_rms={tr['mean_dtheta_rms']:.4e} "
                     + (f"mean_agree={tr['mean_agree']:.4f}" if 'mean_agree' in tr
                        else f"mean_innov_rms={tr['mean_innov_rms']:.4e}")) if tr else ""
        bler_txt = "" if codec is None else (f"bler_deepsic={stats['bler_deepsic']:.4e} "
                                             f"bler_lmmse={stats['bler_lmmse']:.4e} ")
        print(f"[drift] group {g}/{num_groups} slots={slot_lo}-{slot_lo + group_size_slots - 1} "
              f"ber_deepsic={stats['ber_deepsic']:.4e} ber_lmmse={stats['ber_lmmse']:.4e} {bler_txt}"
              f"mi_deepsic={stats['mi_deepsic']:.4f} mi_lmmse={stats['mi_lmmse']:.4f}{track_txt} "
              f"noise_var_est={stats['noise_var_est']:.4e} lmmse_noise_var={stats['lmmse_noise_var']:.4e}"
              f"{_ece_group_txt(stats['llr_streams'])}",
              flush=True)

    title_string = _build_ekf_title_string(n_users, mod_data, code_rate, datetime.now().strftime("%Y%m%d_%H%M_"))
    output_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad'))
    os.makedirs(_long_path(output_dir), exist_ok=True)
    # Same column naming as main()'s CSVs ("total_ber_" prefix in the MI file too, LMMSE first),
    # DeepSIC under its extra-detector name. No _bler.csv when uncoded (mcs=-1).
    idx = [r['channel_drift_base_index'] for r in results]
    for metric, suffix in (('ber', '.csv'),) + ((('bler', '_bler.csv'),) if codec is not None else ()):
        data = {'cdi': idx}
        for name in ('lmmse', 'deepsic'):
            data[f'total_ber_{name}'] = [r[f'{metric}_{name}'] for r in results]
            for u in range(n_users):
                data[f'total_ber_{name}_user{u}'] = [r[f'{metric}_{name}_user'][u] for r in results]
        file_path = os.path.abspath(os.path.join(output_dir, title_string) + suffix)
        pd.DataFrame(data).to_csv(_long_path(file_path), index=False)
        print(f"[CSV] wrote {file_path}", flush=True)
    _log_ta_summary(results)
    _write_mi_ece_csvs(results, [(name, f'total_ber_{name}', f'total_ber_{name}_user{{u}}')
                                 for name in ('lmmse', 'deepsic')], n_users,
                       os.path.abspath(os.path.join(output_dir, title_string)))


def main():
    parser = argparse.ArgumentParser(description='Streaming channel-drift + EKF/SGD parameter tracking')
    parser.add_argument('--config', type=str, default=None, help='Path to config YAML file')
    args = parser.parse_args()

    conf.reload_config(args.config)
    # Forces group 0's channel through the same frozen generate_drift_channel() snapshot every
    # other group uses (see TLD_channel.py's conv_cir) instead of the plain, continuously-Doppler-
    # evolving tdl() call that channel_drift_base_index==0 would otherwise take. Without this,
    # group 0 alone carried a real intra-slot Doppler ramp (absent from every later, frozen
    # group), which showed up as an extra, group-0-only syndrome degradation at speed>0.
    conf.set_value('channel_drift_force_freeze', True)
    # slots_per_group: -1 = same as calib_slots_per_group. Resolved here, before anything reads
    # it, so the trainer's per-group predict and the output names all see the actual number.
    if int(getattr(conf, 'slots_per_group', 1)) == -1:
        conf.set_value('slots_per_group', max(1, int(getattr(conf, 'calib_slots_per_group', 1))))
    if getattr(conf, 'which_augment', 'AUGMENT_LMMSE') == 'ONLY_DEEPSIC':
        _main_deepsic_only()
        return
    resolve_auto_escnn_weights_tag()
    # weights_track_mode is this file's single training-mode knob (see module docstring) - unlike
    # evaluate.py, there's no separate training_loss key to keep in sync. conf.training_loss is
    # still the actual internal signal escnn_trainer.py's shared _calculate_loss/_train_model
    # dispatch on, so it's derived here once and never read directly from config.yaml by this
    # file again ('ekf' mode doesn't use it at all - ekf_predict_update never reads
    # conf.training_loss - so any value is fine there).
    weights_track_mode = getattr(conf, 'weights_track_mode', 'ekf')
    _MODE_CHOICES = ('ekf', 'ekfbp', 'ekfbps', 'ekfbpc', 'ekfcrc', 'ekfrb', 'ekfrbht', 'ekfht', 'ekfhtp', 'ekfbpp', 'ekfi', 'ekfit', 'ekfis', 'ekfp', 'sgdsyn', 'sgdsbp', 'sgdbce', 'sgdbcei', 'sgdbceit', 'sgdis', 'sgdht', 'notrack') + tuple(
        m for m in _EKFI_STEP_CODES if m != 'ekfi')  # DEBUG-LADDER: R1..R6, R4s, R4m
    if weights_track_mode not in _MODE_CHOICES:
        raise ValueError(f"weights_track_mode={weights_track_mode!r} not in {_MODE_CHOICES}.")
    conf.set_value('training_loss', {'sgdsyn': 'tsyn', 'sgdsbp': 'tsyn'}.get(weights_track_mode, 'bce'))
    # DMRS is transmitted (and its CE computed for the always-reported LMMSE baseline) regardless
    # of which_augment - only whether ESCNN gets fed a prior (and what it's fed) depends on the
    # mode (see module docstring/run_group).
    which_augment = getattr(conf, 'which_augment', 'AUGMENT_LMMSE')
    _SUPPORTED_AUGMENTS = ('NO_AUGMENT', 'AUGMENT_LMMSE', 'AUGMENT_SPHERE', 'AUGMENT_DEEPSIC', 'AUGMENT_DEEPRX')
    if which_augment not in _SUPPORTED_AUGMENTS:
        raise NotImplementedError(f"ekf.py's DMRS-based CE only supports which_augment in "
                                   f"{_SUPPORTED_AUGMENTS} - {which_augment!r} isn't implemented here.")

    n_users, n_ants, num_res = conf.n_users, conf.n_ants, conf.num_res
    qm, code_rate = get_mcs(conf.mcs)
    qm = int(qm)
    mod_data = int(2 ** qm)
    _check_output_name_lengths(n_users, mod_data, code_rate)
    # Unified codeword sizing: every region (scored data, and - 'sgd' only - the separate calib
    # region) now has the same 2-DMRS + _DMRS_NUM_PAYLOAD_SYMB-payload per-slot structure, so one
    # (ldpc_n, ldpc_k) covers both - no second codec needed.
    ldpc_n = int(num_res * _DMRS_NUM_PAYLOAD_SYMB * qm)
    ldpc_k = int(ldpc_n * code_rate)
    crc_length = 24 if ldpc_k > 3824 else 16
    codec = LDPC5GCodec(k=ldpc_k + crc_length, n=ldpc_n)
    crc = CRC5GCodec(crc_length)
    mcs_codec = None
    if getattr(conf, 'low_rate_track', False):
        mcs_codec = (codec, crc, ldpc_k)   # the MCS's code rate: only for the reported BLER
        ldpc_k = int(ldpc_n * _LOW_RATE_TRACK_R)
        crc_length = 24 if ldpc_k > 3824 else 16
        codec = LDPC5GCodec(k=ldpc_k + crc_length, n=ldpc_n)
        crc = CRC5GCodec(crc_length)
        print(f"[lrt] low_rate_track: sent and tracked at R={_LOW_RATE_TRACK_R} (k={ldpc_k}, n={ldpc_n}), BLER measured at "
              f"R={code_rate:.3f} (k={mcs_codec[2]}) of mcs={conf.mcs}", flush=True)
    rng = np.random.default_rng(seed=conf.seed)

    # num_bits_pilot: DMRS's payload REs carry real coded bits at the network's own bit-width, so
    # (unlike evaluate.py's AUGMENT_LMMSE path) there's no padded-channel mechanism to size a
    # wider network against a smaller real modulation - mod_pilot isn't supported here.
    if getattr(conf, 'mod_pilot', -1) > 0:
        raise NotImplementedError("ekf.py's DMRS-based CE needs num_bits_pilot == qm (payload REs "
                                   "carry real coded bits, not padded LLR=0/prob=0.5 channels) - "
                                   "mod_pilot padding isn't supported. Set mod_pilot <= 0.")
    num_bits_pilot = qm

    layout = dmrs_layout(n_users, num_res)

    noise_var = 10 ** (-0.1 * conf.snr) * CONSTELLATION_FACTOR[mod_data]
    h = SEDChannel.calculate_channel(n_ants, n_users, num_res)
    # Same SNR whitelist evaluate.py uses to gate its (also expensive) per-SNR loss/LLR plots
    # (evaluate.py:2341) - the per-RE channel/SINR diagnostics are only worth the extra
    # transmit+estimate and the H5 file at those SNRs, not every SNR in a sweep.
    save_diag = conf.snr in getattr(conf, 'save_loss_plot_snr', [])

    escnn_trainer = ESCNNTrainer(num_bits_pilot, n_users, n_ants)
    escnn_trainer._initialize_detector(num_bits_pilot, n_users, n_ants)
    if mcs_codec is not None:
        escnn_trainer.synd_code_rate = _LOW_RATE_TRACK_R   # the syndrome is of the codewords that are sent
    best_weights_path = load_pretrained_weights(escnn_trainer)
    # One Adam per network for this whole run (= one SNR) instead of a fresh one per group -
    # see ESCNNTrainer._deep_learning_setup. Only the sgd_* modes ever reach _train_model here.
    escnn_trainer.persist_optimizer = getattr(conf, 'weights_track_mode', 'ekf') in ('sgdsyn', 'sgdsbp', 'sgdbce', 'sgdbcei', 'sgdbceit', 'sgdis', 'sgdht')
    # 'sgdsbp': L_synd uses ekfbp's BP-based measurement - see ESCNNTrainer._syndrome_component_bp.
    escnn_trainer.synd_use_bp = getattr(conf, 'weights_track_mode', 'ekf') == 'sgdsbp'
    deepsic_trainer, deeprx_trainer = load_frozen_augment_weights(
        best_weights_path, which_augment, num_bits_pilot, n_users, n_ants)

    group_size_slots = max(1, int(getattr(conf, 'slots_per_group', 1)))
    base_index = int(getattr(conf, 'channel_drift_base_index', 0))
    base_cfo = float(conf.cfo)
    cfo_drift = float(getattr(conf, 'cfo_drift', 0.0))

    # Printed unconditionally (not just when non-default) so a run where this was meant to be set
    # but wasn't (stale config, unsynced code) is visible in the log rather than silently absent.
    print(f"[ekf] debug_zero_llr_res={getattr(conf, 'debug_zero_llr_res', [])}", flush=True)

    # pilot_size (bits) -> OFDM symbols (// qm) -> whole groups
    # (// (NUM_SYMB_PER_SLOT * group_size_slots)). Deliberately conf.pilot_size, not
    # conf.data_size: every slot in this script is fully known (a pilot) - there's no "data"
    # region at all - so pilot_size is the config key that actually names what this run
    # length is. evaluate.py's data_size is untouched by this and keeps its own meaning there
    # (its own pilot_size, plus data_size either explicit or derived from
    # pilot_size*(block_length_factor-1)). And unlike evaluate.py's get_next_divisible (which
    # rounds the bit count UP so nothing is lost), this truncates DOWN: pilot_size here is a
    # budget, and running past it isn't wanted, so any leftover data that doesn't fill a
    # complete group is simply discarded. Every physical OFDM symbol still counts here (even
    # though 2/14 of each slot's symbols are DMRS, not payload) - pilot_size is the run's
    # wall-clock/slot budget, not a payload-bit budget.
    pilot_size_bits = int(getattr(conf, 'pilot_size', -1))
    if pilot_size_bits <= 0:
        raise ValueError(f"pilot_size={pilot_size_bits} - ekf.py needs pilot_size set > 0 "
                          f"explicitly (bits) - it's this script's whole data budget, since "
                          f"every slot here is a pilot.")
    symbols_per_group = NUM_SYMB_PER_SLOT * group_size_slots
    num_symbols_total = pilot_size_bits // qm
    num_groups = num_symbols_total // symbols_per_group
    used_symbols = num_groups * symbols_per_group
    if used_symbols * qm < pilot_size_bits:
        print(f"[drift] pilot_size={pilot_size_bits} bits -> {num_symbols_total} symbols -> "
              f"{num_groups} whole group(s) of {symbols_per_group} symbols each; discarding "
              f"{pilot_size_bits - used_symbols * qm} leftover bits that don't fill a full group.",
              flush=True)
    if num_groups == 0:
        raise ValueError(f"pilot_size={pilot_size_bits} bits ({num_symbols_total} symbols) isn't "
                          f"enough for even one group of {symbols_per_group} symbols "
                          f"(slots_per_group={group_size_slots} slots); raise pilot_size "
                          f"or lower slots_per_group.")

    weights_track_mode = getattr(conf, 'weights_track_mode', 'ekf')
    calib_slots_per_group = max(1, int(getattr(conf, 'calib_slots_per_group', 1)))
    if weights_track_mode == 'sgdbcei':
        calib_note = f", {calib_slots_per_group} calib slot(s)/group for sgd training"
    elif weights_track_mode == 'ekfit':
        # No commas (plot_drift_log.py's HEADER_RE reads "training directly on ..." up to the next comma).
        calib_note = (", training directly on scored slots (ekfi measurement on their own true bits "
                      "before scoring - genie)")
    elif weights_track_mode == 'sgdbceit':
        calib_note = ", training directly on scored slots (BCE on their own true bits before scoring - genie)"
    elif weights_track_mode == 'sgdis':
        calib_note = ", training directly on scored slots (BCE on their own true bits after scoring - causal genie)"
    elif weights_track_mode == 'ekfis':
        # No commas (see above).
        calib_note = (", training directly on scored slots (ekfi measurement on their own true bits "
                      "after scoring - causal genie)")
    elif weights_track_mode.startswith('ekfi'):  # DEBUG-LADDER: ekfi1..ekfi6
        # No commas after "calib slot(s)/group": plot_drift_log.py's HEADER_RE reads the note up to
        # the next comma. Plain 'ekfi' keeps the original text exactly.
        calib_note = f", {calib_slots_per_group} calib slot(s)/group as supervised EKF measurements"
        if weights_track_mode == 'ekfi6':
            calib_note = (f", {calib_slots_per_group} calib slot(s)/group drawn and discarded "
                          f"(ladder step R6: ekf update on the scored slots)")
        elif weights_track_mode != 'ekfi':
            calib_note += f" (ladder step R{weights_track_mode[4:]})"
    elif weights_track_mode == 'ekfcrc':
        # No commas (plot_drift_log.py's HEADER_RE reads "training directly on ..." up to the next comma).
        calib_note = (", training directly on CRC-passing scored slots (ekfi measurement on the "
                      "re-encoded Sionna-decoded bits of ESCNN or LMMSE after scoring)")
    elif weights_track_mode == 'ekfrb':
        # No commas (see above).
        calib_note = (", training directly on scored slots before scoring (no CRC: ekfi measurement on the LDPC output "
                      f"bits with |LLR| > {float(getattr(conf, 'escnn_ekf_rb_thr', 5.0)):g})")
    elif weights_track_mode == 'ekfrbht':
        # No commas (see above).
        calib_note = (", training directly on scored slots (CRC pass on ESCNN or LMMSE: ekfi measurement on the "
                      "re-encoded bits; no CRC pass: on the LDPC output bits with |LLR| > "
                      f"{float(getattr(conf, 'escnn_ekf_rb_thr', 5.0)):g}; then re-decode)")
    elif weights_track_mode == 'ekfht':
        # No commas (see above).
        calib_note = (", training directly on scored slots (CRC pass on ESCNN or LMMSE: ekfi measurement "
                      "on the re-encoded bits; CRC fail on both: ekfbp's BP syndrome measurement)")
    elif weights_track_mode == 'ekfhtp':
        # No commas (see above).
        calib_note = (", training directly on DMRS pilots before scoring and on scored slots after it "
                      "(CRC pass on ESCNN or LMMSE: ekfi measurement on the re-encoded bits; CRC fail on both: "
                      "ekfbp's BP syndrome measurement; then re-decode)")
    elif weights_track_mode == 'ekfbpp':
        # No commas (see above).
        calib_note = (", training directly on DMRS pilots and on scored slots before scoring "
                      "(supervised EKF on the QPSK pilot bits then ekfbp's BP syndrome measurement)")
    elif weights_track_mode == 'sgdht':
        # No commas (see above).
        calib_note = (", training directly on scored slots (CRC pass on ESCNN or LMMSE: BCE on the re-encoded "
                      "bits; CRC fail on both: sgdsbp's BP syndrome loss; then re-decode)")
    elif weights_track_mode == 'sgdbce':
        calib_note = ", training directly on the group's own DMRS pilots"
    elif weights_track_mode == 'ekfp':
        # No commas (plot_drift_log.py's HEADER_RE reads "training directly on ..." up to the next comma).
        calib_note = ", training directly on the group's own DMRS pilots (supervised EKF on the QPSK pilot bits)"
    elif weights_track_mode in ('sgdsyn', 'sgdsbp'):
        calib_note = ", training directly on scored data slots"
    else:
        calib_note = ""
    if weights_track_mode in _CRC_MODES and not getattr(conf, 'escnn_ekf_lmmse_crc', True):
        calib_note = calib_note.replace('ESCNN or LMMSE', 'ESCNN only').replace('CRC fail on both', 'CRC fail')
    print(f"[drift] {num_groups} groups x {group_size_slots} slot(s)/group "
          f"({_DMRS_NUM_PAYLOAD_SYMB}/{NUM_SYMB_PER_SLOT} payload symbols/slot, "
          f"{len(_DMRS_SYMBOL_LOCAL_IDX)} DMRS){calib_note}, track_mode={weights_track_mode}, "
          f"which_augment={which_augment}, starting at "
          f"channel_drift_base_index={base_index}, cfo={base_cfo}{'' if cfo_drift == 0 else f' (drift={cfo_drift} scs/sec)'}, "
          f"SNR={conf.snr}dB, mcs={conf.mcs}",
          flush=True)

    # Which extra detector name(s) (beyond the always-present lmmse/escnn) this run actually
    # scores - drives both the per-group print line below and main()'s CSV column set. Sphere can
    # be active alongside DeepSIC/DeepRx (conf.run_sphere is independent of which_augment - see
    # run_group's run_sphere_ekf); DeepSIC/DeepRx can't (scope note, module docstring), so at most
    # one of them ever appears here.
    extra_names = []
    if getattr(conf, 'run_sphere', False) or which_augment == 'AUGMENT_SPHERE':
        extra_names.append('sphere')
    if deepsic_trainer is not None:
        extra_names.append('deepsic')
    if deeprx_trainer is not None:
        extra_names.append('deeprx')

    results = []
    for g in range(num_groups):
        stats = run_group(escnn_trainer, codec, crc, rng, qm, num_bits_pilot, mod_data, n_users, n_ants, num_res,
                           ldpc_k, ldpc_n, noise_var, h, group_size_slots, calib_slots_per_group, layout,
                           g, base_index, base_cfo=base_cfo, cfo_drift=cfo_drift, save_diag=save_diag,
                           deepsic_trainer=deepsic_trainer, deeprx_trainer=deeprx_trainer, mcs_codec=mcs_codec)
        slot_lo = base_index + g * group_size_slots
        slot_hi = slot_lo + group_size_slots - 1
        stats['channel_drift_base_index'] = slot_lo
        results.append(stats)
        # SINR summary prints every group regardless of save_diag - it's a cheap byproduct of
        # the (always-computed) noisy DMRS-based H, unlike h_abs_true_per_re below, which
        # needs its own extra transmit and stays gated to save_loss_plot_snr.
        sinr_db_re = 10 * np.log10(stats['sinr_per_re'])
        extra_metrics = "".join(f" ber_{name}={stats[f'ber_{name}']:.4e} bler_{name}={stats[f'bler_{name}']:.4e} "
                                 f"mi_{name}={stats[f'mi_{name}']:.4f}" for name in extra_names)
        print(f"[drift] group {g}/{num_groups} slots={slot_lo}-{slot_hi} "
              f"ber_escnn={stats['ber_escnn']:.4e} ber_lmmse={stats['ber_lmmse']:.4e} "
              f"bler_escnn={stats['bler_escnn']:.4e} bler_lmmse={stats['bler_lmmse']:.4e} "
              f"mi_escnn={stats['mi_escnn']:.4f} mi_lmmse={stats['mi_lmmse']:.4f}"
              f"{extra_metrics} "
              f"sinr_db(mean/min/max over REs+users)={sinr_db_re.mean():.1f}/"
              f"{sinr_db_re.min():.1f}/{sinr_db_re.max():.1f} "
              f"noise_var_est={stats['noise_var_est']:.4e} "
              f"lmmse_noise_var={stats['lmmse_noise_var']:.4e}"
              f"{_ece_group_txt(stats['llr_streams'])}", flush=True)

    title_string = _build_ekf_title_string(n_users, mod_data, code_rate, datetime.now().strftime("%Y%m%d_%H%M_"))
    output_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'Scratchpad'))
    os.makedirs(_long_path(output_dir), exist_ok=True)

    # Column A holds the per-group channel_drift_base_index (not an SNR sweep), named "cdi"
    # accordingly. That index is otherwise fully recoverable as (row number - 1) under the
    # default base_index=0/slots_per_group=1, so it isn't kept as a second, redundant column.
    idx = [r['channel_drift_base_index'] for r in results]
    # The MI CSV has the same per-group rows, the ECE CSV a single one - see _write_mi_ece_csvs.
    # Column names deliberately match evaluate.py's data/data_bler/data_mi dicts
    # exactly, including its quirks: every file (BER, BLER, *and* MI) uses the "total_ber_"
    # prefix (evaluate.py's own BLER/MI CSVs do too, never "total_bler_"/"total_mi_"), and
    # ESCNN's columns carry a "_1" (an iteration number in evaluate.py, from
    # f"total_ber_{i+1}"/f"total_ber_user{u}_{i+1}") even though this script has no
    # per-iteration concept to report - it's meaningless here, kept only so a shared
    # column-name parser doesn't need to special-case which script produced the file. Order:
    # LMMSE (aggregate, then every user) first, ESCNN (aggregate, then every user) last -
    # never interleaved.
    data = {'cdi': idx,
            'total_ber_lmmse': [r['ber_lmmse'] for r in results],
            'total_ber_1': [r['ber_escnn'] for r in results]}
    data_bler = {'cdi': idx,
                 'total_ber_lmmse': [r['bler_lmmse'] for r in results],
                 'total_ber_1': [r['bler_escnn'] for r in results]}
    for u in range(n_users):
        data[f'total_ber_lmmse_user{u}'] = [r['ber_lmmse_user'][u] for r in results]
        data_bler[f'total_ber_lmmse_user{u}'] = [r['bler_lmmse_user'][u] for r in results]
    for u in range(n_users):
        data[f'total_ber_user{u}_1'] = [r['ber_escnn_user'][u] for r in results]
        data_bler[f'total_ber_user{u}_1'] = [r['bler_escnn_user'][u] for r in results]
    # Extra detector columns (Sphere/DeepSIC/DeepRx - see extra_names above): only present when
    # actually run this session, same "total_ber_<name>[_userN]" naming as lmmse's own columns
    # above, so AUGMENT_LMMSE/NO_AUGMENT runs keep producing exactly today's column set.
    for name in extra_names:
        data[f'total_ber_{name}'] = [r[f'ber_{name}'] for r in results]
        data_bler[f'total_ber_{name}'] = [r[f'bler_{name}'] for r in results]
        for u in range(n_users):
            data[f'total_ber_{name}_user{u}'] = [r[f'ber_{name}_user'][u] for r in results]
            data_bler[f'total_ber_{name}_user{u}'] = [r[f'bler_{name}_user'][u] for r in results]

    file_path = os.path.abspath(os.path.join(output_dir, title_string) + ".csv")
    pd.DataFrame(data).to_csv(_long_path(file_path), index=False)
    print(f"[CSV] wrote {file_path}", flush=True)
    file_path_bler = os.path.abspath(os.path.join(output_dir, title_string) + "_bler.csv")
    pd.DataFrame(data_bler).to_csv(_long_path(file_path_bler), index=False)
    print(f"[CSV] wrote {file_path_bler}", flush=True)
    _log_ta_summary(results)
    _write_mi_ece_csvs(results, [('lmmse', 'total_ber_lmmse', 'total_ber_lmmse_user{u}'),
                                 ('escnn', 'total_ber_1', 'total_ber_user{u}_1')]
                       + [(name, f'total_ber_{name}', f'total_ber_{name}_user{{u}}') for name in extra_names],
                       n_users, os.path.abspath(os.path.join(output_dir, title_string)))

    # Per-RE diagnostics (|H|, post-eq SINR): one (num_res, n_ants, n_users)/(num_res, n_users)
    # array per group. Kept out of the CSVs (those are scalar-per-group by design, shared with
    # evaluate.py's column layout) and out of the console log (too large to print in full per
    # group - only a mean/min/max summary goes there) - HDF5 instead, mirroring evaluate.py's
    # save_llrs convention (float16 + gzip), grouped by cdi so it lines up with the CSV rows.
    # Only written when save_diag (conf.snr in conf.save_loss_plot_snr) - same whitelist
    # run_group() used to skip the extra noise-free transmit in the first place.
    if save_diag:
        file_path_diag = os.path.abspath(os.path.join(output_dir, title_string) + "_diag.h5")
        with h5py.File(_long_path(file_path_diag), "w") as diag_h5:
            # File-level attrs so the axes are self-describing - the arrays themselves carry no
            # labels, and re/ant/user are otherwise just positional indices with no other record
            # of which physical RE/antenna/user each one is.
            diag_h5.attrs["h_abs_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_abs_true_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_angle_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_angle_true_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_abs_true_untrunc_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_angle_true_untrunc_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_abs_ground_truth_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["h_angle_ground_truth_per_re_dims"] = "RE, ant, user"
            diag_h5.attrs["sinr_per_re_dims"] = "RE, user"
            diag_h5.attrs["num_res"] = num_res
            diag_h5.attrs["n_ants"] = n_ants
            diag_h5.attrs["n_users"] = n_users
            diag_h5.attrs["h_abs_per_re_note"] = "DMRS-based LS+IFFT-denoise estimate - what LMMSE/EKF actually see"
            diag_h5.attrs["h_abs_true_per_re_note"] = "same estimator, noise_var=0 - noise-free reference channel"
            diag_h5.attrs["h_angle_per_re_note"] = "angle(H), noisy DMRS-based estimate, radians, not unwrapped"
            diag_h5.attrs["h_angle_true_per_re_note"] = "angle(H), noise-free reference, radians, not unwrapped"
            diag_h5.attrs["h_abs_true_untrunc_per_re_note"] = ("same noise_var=0 pass as h_abs_true_per_re, but "
                                                                 "with the L_taps delay-domain truncation/taper "
                                                                 "skipped entirely (plain DFT interpolation of the "
                                                                 "raw pilot estimates) - compare against "
                                                                 "h_abs_true_per_re to isolate what truncation "
                                                                 "itself is doing, with noise out of the picture")
            diag_h5.attrs["h_angle_true_untrunc_per_re_note"] = "angle(H) for h_abs_true_untrunc_per_re, radians, not unwrapped"
            diag_h5.attrs["h_abs_ground_truth_per_re_note"] = ("independent ground truth (_ground_truth_channel) - "
                                                                 "a dense, full-resolution, noise_var=0 per-RE LS "
                                                                 "estimate that bypasses the DMRS comb/delay-domain "
                                                                 "machinery entirely; compare h_abs_true_per_re and "
                                                                 "h_abs_true_untrunc_per_re against this, not just "
                                                                 "against each other, to tell whether either DMRS "
                                                                 "reconstruction matches the real channel")
            diag_h5.attrs["h_angle_ground_truth_per_re_note"] = "angle(H) for h_abs_ground_truth_per_re, radians, not unwrapped"
            diag_h5.attrs["noise_var"] = noise_var
            diag_h5.attrs["noise_var_note"] = "constant for the whole run - 10**(-0.1*conf.snr)*CONSTELLATION_FACTOR[mod_data]"
            diag_h5.attrs["override_noise_var"] = bool(getattr(conf, 'override_noise_var', True))
            diag_h5.attrs["lmmse_noise_var_note"] = ("per-group attr (cdi_*.attrs) - noise_var actually fed "
                                                       "into this group's LMMSE math: equals the file-level "
                                                       "noise_var when override_noise_var=True, else that "
                                                       "group's own noise_var_est")
            diag_h5.attrs["noise_var_est_note"] = ("per-group attr (cdi_*.attrs) - receiver-side pilot-residual "
                                                     "noise_var estimate from that group's own DMRS occasions "
                                                     "(_estimate_channel_from_dmrs's estimate_noise_var path), "
                                                     "computed regardless of override_noise_var so it's visible "
                                                     "even when not the one actually used")
            diag_h5.attrs["tx_bits_dims"] = "bit (symbol-major, bit-in-symbol), user, RE"
            diag_h5.attrs["llrs_mat_lmmse_dims"] = "symbol, bit, RE"
            diag_h5.attrs["detected_word_lmmse_dims"] = "bit (symbol-major, bit-in-symbol), user, RE"
            diag_h5.attrs["equalized_lmmse_dims"] = "symbol, user, RE"
            diag_h5.attrs["H_data_dims"] = "RE, ant, user"
            diag_h5.attrs["llr_chain_note"] = ("full LMMSE LLR-generation chain for offline debugging: "
                                                "H_data (channel estimate) + noise_var -> equalized_lmmse "
                                                "(lmmse_equalize_with_H's output) + sinr_per_re (postEqSINR) "
                                                "-> llrs_mat_lmmse (LmmseDemod's output, what [llr-diag] scores "
                                                "against tx_bits). detected_word_lmmse is llrs_mat_lmmse's hard "
                                                "decision, already thresholded.")
            for r in results:
                grp = diag_h5.create_group(f"cdi_{r['channel_drift_base_index']}")
                grp.create_dataset("h_abs_per_re", data=r['h_abs_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_abs_true_per_re", data=r['h_abs_true_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_angle_per_re", data=r['h_angle_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_angle_true_per_re", data=r['h_angle_true_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_abs_true_untrunc_per_re", data=r['h_abs_true_untrunc_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_angle_true_untrunc_per_re", data=r['h_angle_true_untrunc_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_abs_ground_truth_per_re", data=r['h_abs_ground_truth_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("h_angle_ground_truth_per_re", data=r['h_angle_ground_truth_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("sinr_per_re", data=r['sinr_per_re'].astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("tx_bits", data=r['tx_bits'].astype(np.uint8),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("llrs_mat_lmmse", data=r['llrs_mat_lmmse'].squeeze(-1).astype(np.float16),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("detected_word_lmmse", data=r['detected_word_lmmse'].astype(np.uint8),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("equalized_lmmse", data=r['equalized_lmmse'].astype(np.complex64),
                                    compression="gzip", compression_opts=4)
                grp.create_dataset("H_data", data=r['H_data'].astype(np.complex64),
                                    compression="gzip", compression_opts=4)
                grp.attrs["noise_var_est"] = r['noise_var_est']
                grp.attrs["lmmse_noise_var"] = r['lmmse_noise_var']
        print(f"[H5] wrote {file_path_diag}", flush=True)


if __name__ == '__main__':
    main()

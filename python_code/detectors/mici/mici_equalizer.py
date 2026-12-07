"""
mici_equalizer.py -- MICI (MMSE ICI): windowed MMSE ICI suppression for CFO-induced ICI.

Follows the low-complexity MMSE receiver of X. Cai and G. B. Giannakis, "Bounding performance
and suppressing intercarrier interference in wireless mobile OFDM," IEEE Trans. Commun.,
vol. 51, no. 12, pp. 2047-2056, Dec. 2003, Sec. IV-A, eq. (32): the symbol on subcarrier k is
estimated from the K = 2Q+1 received subcarriers around k, while the model of those K bins keeps
the leakage from *every* occupied subcarrier (A_k = A(rho_k, :) keeps all columns). Extended here
to MU-MIMO (rows = window bin x rx antenna, columns = subcarrier x user).

Drop-in replacement for lmmse_equalize_mmse (coding/dmrs_pilots.py) under chanestmode='dmrs':
same inputs/outputs, so LmmseDemod and all LMMSE prints/flow downstream are unchanged. Selected by
conf.mici_k > 1 (mici_k = 1 keeps the regular per-RE LMMSE).

CFO / ICI model, matching SEDChannel.apply_td_and_impairments + genie_cfo_comp_vector exactly:
the frequency-domain received grid is OFDM-modulated (FFT_size-point IFFT, only the first num_res
bins occupied), multiplied by exp(j 2 pi eps n / N) with n the sample index within the slot, then
demodulated. The genie per-symbol derotation removes the phase at the middle of each symbol's
useful part (sample n0 + N/2). What remains, for data on subcarrier l seen in bin b, is
    c(l - b) = exp(-j pi eps) * exp(j pi x (N-1)/N) * sin(pi x) / (N sin(pi x / N)),  x = l - b + eps,
independent of the symbol index. Thermal noise is added after the CFO, so it stays white.

Channel: the DMRS CE sees the same coupling, so H_est ~ c(0) * h. MICI uses h = H_est / c(0).

Noise variance: must be the thermal sigma^2 only (noise_var_thermal from MIMOChannel._transmit),
NOT the genie-ICI-inflated value LMMSE gets - here the ICI is modeled explicitly in R_k, so the
genie_ici_noise_var term would count it twice.
"""
import numpy as np
import torch

from python_code import conf
from python_code.utils.constants import FFT_size
from python_code.coding.dmrs_pilots import CONSTELLATION_FACTOR


def mici_coupling(num_res: int, eps: float) -> np.ndarray:
    """(num_res, num_res) matrix C with C[b, l] = c(l - b): leakage of subcarrier l into bin b,
    after the genie per-symbol derotation (see module docstring). Identity when eps == 0."""
    if eps == 0:
        return np.eye(num_res, dtype=complex)
    N = FFT_size
    idx = np.arange(num_res)
    x = (idx[None, :] - idx[:, None]) + eps                        # l - b + eps
    mag = np.sin(np.pi * x) / (N * np.sin(np.pi * x / N))
    phase = np.exp(1j * np.pi * (x * (N - 1) / N - eps))
    return mag * phase


def mici_window(k: int, K: int, num_res: int) -> np.ndarray:
    """K consecutive bins containing k, centered on k where possible and shifted inward at the band
    edges so the window always has K bins (more observations never hurt an MMSE with an exact
    model, and bins outside the num_res band carry nothing)."""
    Q = K // 2
    start = min(max(k - Q, 0), num_res - K)
    return np.arange(start, start + K)


def mici_equalize(H: torch.Tensor, rx_c: torch.Tensor, noise_var_thermal: torch.Tensor, re: int,
                  mod_data: int, K: int):
    """Windowed MMSE ICI suppression for subcarrier `re`, all users, all symbols.

    H:                  (S, num_res, n_ants, n_users) per-symbol DMRS channel estimate (H_dmrs_est)
    rx_c:               (S, n_ants, num_res) received grid, genie-derotated
    noise_var_thermal:  (S,) thermal sigma^2 (rx domain), without the genie ICI term
    Returns (equalized, postEqSINR) shaped like lmmse_equalize_mmse's per-symbol branch:
    equalized (S, n_users) cfloat, unbiased; postEqSINR (S, n_users), in the same units
    lmmse_equalize_mmse returns (true SINR / Es), so LmmseDemod treats both identically.

    Per symbol group with a constant (H, sigma^2) - one DMRS group - with lambda = sigma^2/Es:
        A = [c(l - b) h_{l,a,u}]  rows (b in window, a), cols (l, u)
        P = A[:, (re, :)],  G = (A A^H + lambda I)^-1 P,  beta_u = Re(P^H G)_uu
        equalized_u = G[:, u]^H y / beta_u,   true SINR_u = beta_u / (1 - beta_u)
    (same bias/(1 - bias) form as LMMSE, to which this reduces exactly when eps == 0)."""
    S, num_res, n_ants, n_users = H.shape
    if K > num_res:
        raise ValueError(f"mici_k={K} exceeds num_res={num_res}")
    Es = CONSTELLATION_FACTOR[mod_data]
    eps = float(conf.cfo)
    C = mici_coupling(num_res, eps)
    c0 = C[0, 0]
    W = mici_window(re, K, num_res)
    C_W = C[W, :]                                                  # (K, num_res)

    H_np = H.cpu().numpy() if torch.is_tensor(H) else np.asarray(H)
    nv_np = (noise_var_thermal.cpu().numpy() if torch.is_tensor(noise_var_thermal)
             else np.asarray(noise_var_thermal, dtype=float))
    nv_np = np.broadcast_to(nv_np, (S,))
    rx_np = rx_c.cpu().numpy() if torch.is_tensor(rx_c) else np.asarray(rx_c)
    # (S, n_ants, K) -> (S, K, n_ants) -> (S, K*n_ants): row order (b, a), matching A's rows
    y_all = np.transpose(rx_np[:, :, W], (0, 2, 1)).reshape(S, K * n_ants)

    # Segments of consecutive symbols sharing the same (H, sigma^2) - one per DMRS group
    changed = np.any(H_np[1:] != H_np[:-1], axis=(1, 2, 3)) | (nv_np[1:] != nv_np[:-1])
    seg_starts = np.concatenate(([0], np.nonzero(changed)[0] + 1, [S]))

    equalized = np.zeros((S, n_users), dtype=complex)
    sinr = np.zeros((S, n_users), dtype=float)
    I = np.eye(K * n_ants)
    for s0, s1 in zip(seg_starts[:-1], seg_starts[1:]):
        h = H_np[s0] / c0                                          # (num_res, n_ants, n_users)
        A = np.einsum('bl,lau->balu', C_W, h).reshape(K * n_ants, num_res * n_users)
        P = A[:, re * n_users:(re + 1) * n_users]                  # (K*n_ants, n_users)
        R = A @ A.conj().T + (nv_np[s0] / Es) * I
        G = np.linalg.solve(R, P)
        beta = np.real(np.einsum('iu,iu->u', P.conj(), G))
        equalized[s0:s1] = (y_all[s0:s1] @ G.conj()) / beta[None, :]
        sinr[s0:s1] = (beta / (1.0 - beta))[None, :]

    return torch.from_numpy(equalized).to(torch.cfloat), torch.from_numpy(sinr / Es).to(torch.float32)

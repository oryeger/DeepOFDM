"""Completed-bit sphere decoder (CBSD) for 64-QAM.

CBSD = RBSD (Sphere64qam0134 / 1245 / 0235, called unchanged) + classical max-log completion
of the two bits per symbol that RBSD drops.

RBSD groups the 64 points into 16 sets of 4 by the kept bits, and returns max-log LLRs and hard
decisions only for the 4 kept bits. Within each set, the 4 points take all 4 values of the two
dropped bits. CBSD completes the dropped bits locally:

1. From RBSD's hard decisions, take each user's selected set.
2. Reconstruct RBSD's selected point inside each set exactly as RBSD's search does, level by level
   from user K-1 down to user 0: the point of the set with the smallest increment
   |rhs - R[l,l] s|^2, given the points already chosen for the higher levels.
3. For each user u, keep the other users' points fixed and evaluate ||y~ - R x||^2 for the 4 points
   of u's set. The max-log LLR of each dropped bit is -(d0 - d1) / noise_var, the same
   log(P0/P1) convention and clipping as RBSD.

The kept-bit LLRs and hard decisions are RBSD's, copied unchanged. The extra cost per symbol is
small: 4 users x 4 points x one K-length residual update and norm.
"""
import numpy as np
import commpy.modulation as mod

from python_code.detectors.sphere.sphere_64qam_0235 import Sphere64qam0235
from python_code.detectors.sphere.sphere_64QAM_0134 import Sphere64qam0134
from python_code.detectors.sphere.sphere_64QAM_1245 import Sphere64qam1245

# sphere_fast=True (CBSD only): reduced RBSD search, traded for worse performance.
# Babai-seeded radius (radius=inf path, radius_sq = 1.5 x Babai distance, so it follows the noise
# level per symbol), one attempt, small candidate list and leaf cap, and no brute-force /
# forced-bit fallback: a missing counter-hypothesis gives LLR = +-clip_llr_missing (list-sphere
# LLR clipping). Pass as radius=SPHERE_FAST_RADIUS, **SPHERE_FAST_KW.
SPHERE_FAST_RADIUS = np.inf
SPHERE_FAST_KW = dict(
    use_babai_init=True,
    init_expand=1.5,
    max_attempts=1,
    max_leaves=256,
    max_cands_per_level=4,
    guarantee_mode="clip",
    clip_llr_missing=8.0,
)

_RBSD = {
    '0134': (Sphere64qam0134, [0, 1, 3, 4]),
    '1245': (Sphere64qam1245, [1, 2, 4, 5]),
    '0235': (Sphere64qam0235, [0, 2, 3, 5]),
}

# Same constellation and bit labels as the RBSD files build internally
_CONST64 = mod.QAMModem(64).constellation.astype(np.complex128)
_BITS64 = mod.QAMModem(64).demodulate(_CONST64, demod_type="hard").reshape(64, 6).astype(np.int8)


def _set_tables(keep_bits):
    """For each 4-bit kept label (as an int, MSB first in keep_bits order): the 4 point indices."""
    sets = {}
    for i in range(64):
        key = 0
        for b in keep_bits:
            key = key * 2 + int(_BITS64[i, b])
        sets.setdefault(key, []).append(i)
    assert len(sets) == 16 and all(len(v) == 4 for v in sets.values())
    return {k: np.array(v, dtype=np.int32) for k, v in sets.items()}


def CBSD64qam(H, y, noise_var=1.0, radius=np.inf, mode='1245', llr_clip=10000.0, rbsd_out=None,
              fast=False):
    """Run RBSD (mode '0134' / '1245' / '0235') and complete its two dropped bits.

    Args:
        H: (n_ants, n_users) complex channel.
        y: (n_symbols, n_ants) received samples, y[n] = H @ x[n] + w[n].
        noise_var: noise variance, as passed to RBSD.
        radius: sphere radius, as passed to RBSD.
        mode: which 4 bits RBSD keeps.
        llr_clip: LLR clipping, same default as RBSD.
        rbsd_out: optional (llr_4, hard_4) already returned by the same RBSD call on (H, y),
                  to avoid running RBSD twice. If None, RBSD is run here.
        fast: when RBSD is run here, use the reduced search (SPHERE_FAST_KW, radius ignored).

    Returns:
        llr_6: (n_symbols * 6, n_users) LLRs for all 6 bits, log(P0/P1), symbol-major
               (bit j of symbol n at row 6n + j), matching evaluate.py's 6-bit layout.
        hard_6: (n_symbols * 6, n_users) hard decisions for all 6 bits.
        llr_4, hard_4: RBSD's own outputs, unchanged (for checks).
    """
    rbsd, keep_bits = _RBSD[mode]
    drop_bits = [b for b in range(6) if b not in keep_bits]
    if rbsd_out is not None:
        llr_4, hard_4 = rbsd_out
    elif fast:
        llr_4, hard_4 = rbsd(H, y, noise_var, SPHERE_FAST_RADIUS, **SPHERE_FAST_KW)
    else:
        llr_4, hard_4 = rbsd(H, y, noise_var, radius)

    H = np.asarray(H)
    y = np.asarray(y)
    n_symbols = y.shape[0]
    n_users = H.shape[1]
    sets = _set_tables(keep_bits)
    Q, R = np.linalg.qr(H, mode="reduced")   # same QR as RBSD

    llr_6 = np.zeros((n_symbols * 6, n_users))
    hard_6 = np.zeros((n_symbols * 6, n_users))
    for n in range(n_symbols):
        y_t = Q.conj().T @ y[n, :]
        # selected set per user from RBSD's hard decisions on the kept bits
        pts = []
        for u in range(n_users):
            key = 0
            for j in range(4):
                key = key * 2 + int(hard_4[n * 4 + j, u])
            pts.append(sets[key])
        # reconstruct RBSD's point choice inside each set (top level first, as in its DFS)
        x = np.zeros(n_users, dtype=np.complex128)
        sel = np.zeros(n_users, dtype=np.int32)
        for lvl in range(n_users - 1, -1, -1):
            rhs = y_t[lvl] - np.dot(R[lvl, lvl + 1:], x[lvl + 1:])
            incs = np.abs(rhs - R[lvl, lvl] * _CONST64[pts[lvl]]) ** 2
            sel[lvl] = pts[lvl][np.argmin(incs)]
            x[lvl] = _CONST64[sel[lvl]]
        e = y_t - R @ x
        for u in range(n_users):
            # residual with user u's point swapped for each of the 4 points of its set
            cand = pts[u]
            d = np.array([np.sum(np.abs(e + R[:, u] * (x[u] - _CONST64[c])) ** 2) for c in cand])
            for b in range(6):
                if b in keep_bits:
                    j = keep_bits.index(b)
                    llr_6[n * 6 + b, u] = llr_4[n * 4 + j, u]
                    hard_6[n * 6 + b, u] = hard_4[n * 4 + j, u]
                else:
                    lab = _BITS64[cand, b]
                    d0, d1 = d[lab == 0].min(), d[lab == 1].min()
                    llr = -(d0 - d1) / noise_var
                    if llr_clip is not None:
                        llr = float(np.clip(llr, -llr_clip, llr_clip))
                    llr_6[n * 6 + b, u] = llr
                    hard_6[n * 6 + b, u] = int(lab[np.argmin(d)])
    return llr_6, hard_6, llr_4, hard_4

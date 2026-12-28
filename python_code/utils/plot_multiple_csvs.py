import os
import sys
import platform
import subprocess
import glob
import pandas as pd
import matplotlib as mpl
mpl.rcParams['toolbar'] = 'none'

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import re
import colorsys
from scipy.interpolate import interp1d
import numpy as np
from collections import defaultdict
from scipy.io import savemat

# 🔧 Configuration
CSV_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "Scratchpad"))
# Auto-detected inside plot_csvs() from filenames: True when any file has nll=<nonzero>.
# Switches the BER panel to a linear y-axis, labels it "GFMI", and disables log-space gap filling.
PLOT_BER_AS_GFMI = True  # fallback default; overridden per-call
# seeds = [123, 17, 41, 58, 1011, 1809, 3008, 1806, 912, 1505, 1807, 1109]
# For 0.4:
seeds = [123, 17, 41, 58, 1011, 3008, 1806, 912, 1807, 1109, 42]
MIN_SNR = -np.inf
MAX_SNR = np.inf

# Master switch: False (default) = only the pooled/averaged-across-UEs plot is produced.
# True = also produce the "all UEs overlaid" figure and one figure per individual UE.
PLOT_PER_UE = False

# ---- Missing / cleanup handling configuration ----
CLEANUP_ENABLED = False              # Master switch: False = plot raw averaged data, no cleanup at all

INTERPOLATE_MISSING_PER_SEED = True  and CLEANUP_ENABLED
MAX_INTERP_GAP = 3                  if CLEANUP_ENABLED else 0   # Fill only interior gaps of up to this many consecutive missing SNRs
PRINT_INTERP_SUMMARY = True  and CLEANUP_ENABLED
USE_FULL_INTEGER_SNR_GRID = False   # False = union of observed SNRs
REMOVE_ISOLATED_NONMONO_POINTS = True  and CLEANUP_ENABLED
MAX_BAD_POINTS_PER_CURVE = 1        if CLEANUP_ENABLED else 0   # Max non-monotonic points to remove per curve
PRINT_NONMONO_SUMMARY = True  and CLEANUP_ENABLED

# ---- Per-seed fill of all missing points (independent of CLEANUP_ENABLED) ----
# When True: every NaN in a seed's curve is filled before averaging.
#   - Interior gaps -> piecewise-linear interpolation between neighbors
#   - Leading/trailing gaps -> linear extrapolation from first/last 2 finite pts
# Done in log10 space for BER/BLER, linear space for MI. No gap cap.
FILL_ALL_MISSING_PER_SEED = False
PRINT_FILL_SUMMARY = True

# Filling without a continuous integer grid has no effect on the missing
# integer SNRs, so tie the two flags together.
USE_FULL_INTEGER_SNR_GRID = USE_FULL_INTEGER_SNR_GRID or FILL_ALL_MISSING_PER_SEED

# ---- Helper: recover which_augment (LMMSE/SPHERE/DEEPSIC/DEEPRX) from a
# CSV/mat filename or config key. Matches both the legacy raw form
# ("AUGMENT_LMMSE", used before AUGMENT_SHORT_MAP was introduced -- see
# ekf.py/evaluate.py) and today's shortened "aug=aLMMSE" form filenames
# actually use now. Single source of truth -- also used by build_analysis.py
# so the two never drift apart the way this regex and AUGMENT_SHORT_MAP did.
AUG_TOKEN_TO_TYPE = {
    "AUGMENT_LMMSE": "LMMSE", "aLMMSE": "LMMSE",
    "AUGMENT_SPHERE": "SPHERE", "aSPHERE": "SPHERE",
    "AUGMENT_DEEPSIC": "DEEPSIC", "aDEEPSIC": "DEEPSIC",
    "AUGMENT_DEEPRX": "DEEPRX", "aDEEPRX": "DEEPRX",
}
_AUG_RE = re.compile(
    r"(?:aug=)?(AUGMENT_(?:LMMSE|SPHERE|DEEPSIC|DEEPRX)|aLMMSE|aSPHERE|aDEEPSIC|aDEEPRX)"
)

def detect_aug_type(text):
    """Returns 'LMMSE'/'SPHERE'/'DEEPSIC'/'DEEPRX' if found in text, else None."""
    m = _AUG_RE.search(text or "")
    return AUG_TOKEN_TO_TYPE[m.group(1)] if m else None

# ---- Helper: build pretty title from a filename (your exact logic) ----
def build_cleaned_title_from_filename(original_name: str) -> str:
    cleaned_name = re.sub(r"^\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_", "", original_name)
    cleaned_name = re.sub(".csv", "", cleaned_name)
    cleaned_name = re.sub("Clip=100%", "", cleaned_name)
    cleaned_name = re.sub(r"_SNR=-?\d+", "", cleaned_name)
    cleaned_name = re.sub("_scs", "scs", cleaned_name)
    cleaned_name = re.sub("cfo_in_Rx", "cfo", cleaned_name)
    cleaned_name = re.sub(r"seed=\d+|_s=\d+", "", cleaned_name)
    cleaned_name = re.sub("_", ", ", cleaned_name)
    cleaned_name = re.sub("twostage, ", "", cleaned_name)
    cleaned_name = re.sub(", , , three, layers=123", ", three layes", cleaned_name)
    cleaned_name = cleaned_name.rstrip(", ")
    cleaned_name = "\n".join([cleaned_name[i:i+80] for i in range(0, len(cleaned_name), 80)])
    return cleaned_name


def _to_float_cell(x):
    """
    Robust conversion for cells like:
      tensor(0.0011), 'tensor(0.0011)', 0, 0.0, '0.0'
    """
    s = str(x)
    s = s.replace("tensor(", "").replace(")", "").strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan


def _col_mean(series):
    """
    Mean of a CSV column over all rows (NaNs ignored). Single-row CSVs (the
    normal case) reduce to that one value unchanged; multi-row CSVs (e.g.
    ekf.py's per-group sweeps) are averaged over all rows for this SNR.
    """
    vals = [_to_float_cell(v) for v in series]
    vals = [v for v in vals if np.isfinite(v)]
    if not vals:
        return np.nan
    return float(np.mean(vals))


BLER_YMIN = 1e-2  # BLER log axis always extends down to at least this value (lower if the data goes lower)


def _apply_bler_floor(ax, plot_type):
    """BLER only: extend the log y-axis down to at least BLER_YMIN so the 10^-2 decade is always
    shown, instead of autoscaling to the lowest nonzero point (e.g. 5e-2). Never raises the
    bottom if the data already goes lower; top is left as autoscaled so BLER=1 markers aren't
    clipped. BLER=0 points remain undrawable on a log axis; the curve still ends where the last
    nonzero point is."""
    if plot_type != "BLER":
        return
    bottom, _ = ax.get_ylim()
    ax.set_ylim(bottom=min(bottom, BLER_YMIN))


def _get_first_present(df, candidates):
    """Return the first column name that exists in df.columns, else None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


_USER_COL_RE = re.compile(r"^total_ber_(?:(?:lmmse|deeprx|sphere|deepsic)_)?user(\d+)(?:_\d+)?$")


def _detect_n_users(all_files):
    """Scan matched CSVs for total_ber_..._user{u}... columns (ESCNN, LMMSE,
    DeepRx, DeepSIC, Sphere per-user metrics) and return how many user indices
    are present (0 if these files predate per-user metrics)."""
    max_u = -1
    for f in all_files:
        try:
            safe_f = "\\\\?\\" + os.path.abspath(f) if platform.system() == "Windows" else f
            cols = pd.read_csv(safe_f, nrows=0).columns
        except Exception:
            continue
        for col in cols:
            m = _USER_COL_RE.match(col)
            if m:
                max_u = max(max_u, int(m.group(1)))
    return max_u + 1


# Per-user line styling for the per-user (UE) plot overlays: color stays tied
# to the detector (same hue as that detector's pooled line), user index instead
# varies lightness (same hue family, "shades of green"/"shades of red") and
# linestyle (consistent across detectors, so "user 0" always reads as the same
# dash pattern regardless of which detector it's plotted for).
USER_LINESTYLES = ["-", (0, (5, 1)), (0, (1, 1)), (0, (3, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]


def _user_shade(base_color, u, n_users_total):
    """Return a shade of base_color for user index u: same hue, lightness
    spread from light (u=0) to dark (u=n_users_total-1)."""
    r, g, b = mpl.colors.to_rgb(base_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    n = max(n_users_total, 1)
    frac = u / (n - 1) if n > 1 else 0.5
    l_new = 0.72 - (0.72 - 0.32) * frac
    return colorsys.hls_to_rgb(h, l_new, min(s * 1.15, 1.0))


# Legend grouping: LMMSE entries (pooled + all UEs) first, then ESCNN entries
# (pooled + all UEs), then everything else in whatever order it was plotted.
def _grouped_legend(ax):
    handles, labels = ax.get_legend_handles_labels()

    def _group(label):
        if label.startswith("LMMSE"):
            return 0
        if label.startswith("ESCNN"):
            return 1
        return 2

    order = sorted(range(len(labels)), key=lambda i: _group(labels[i]))
    ax.legend([handles[i] for i in order], [labels[i] for i in order])


def _safe_interp_x_to_y(x, y, x_target):
    """
    Find SNR@targetBER: y=snr, x=ber/bler.

    Fits SNR (domain) -> log10(BER) (range), not the other way around -- BER
    falls off by orders of magnitude per SNR step on a waterfall curve, so
    interpolating directly in raw BER space badly distorts the crossing
    point. Fitting is also stopped at the first exact-zero BER (if any):
    once BLER hits 0, every later SNR shares that same x=0 value, and
    feeding all of them into a log-domain fit either fails (log(0)) or -- if
    naively deduplicated by x first -- silently keeps an arbitrary one of
    them, which can send the extrapolated crossing point wildly off (e.g.
    the last non-tail point before a sharp cliff pairing with a much larger
    SNR than intended).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return np.nan

    order = np.argsort(y)
    x_sorted = x[order]
    y_sorted = y[order]

    y_unique, idx = np.unique(y_sorted, return_index=True)
    x_unique = x_sorted[idx]

    if y_unique.size < 2:
        return np.nan

    # Lock the tail at the first exact zero -- points at/after it are known
    # to already be below any positive target, so they must not be fit in
    # log space (and shouldn't influence the pre-tail slope either).
    zero_idx = np.flatnonzero(x_unique == 0)
    tail_start = int(zero_idx[0]) if zero_idx.size > 0 else y_unique.size

    y_fit = y_unique[:tail_start]
    x_fit = x_unique[:tail_start]
    positive = x_fit > 0
    y_fit = y_fit[positive]
    x_fit = x_fit[positive]

    if x_fit.size < 2:
        # Not enough pre-tail data to fit a slope. If a zero tail exists,
        # the curve is already at/below target by the first zero SNR.
        return float(y_unique[tail_start]) if tail_start < y_unique.size else np.nan

    # Fit SNR as a function of log10(BER), then evaluate at log10(x_target)
    # -- this is the inverse of the "SNR -> BER" waterfall relationship, so
    # interpolation happens in the domain where the curve is roughly linear.
    g = interp1d(np.log10(x_fit), y_fit, fill_value="extrapolate", bounds_error=False)
    return float(np.round(g(np.log10(x_target)), 1))


def _build_snr_grid(observed_snrs):
    """
    Build the SNR grid over which curves will be averaged.
    Recommended default: union of observed SNRs.
    """
    observed_snrs = sorted(set(int(s) for s in observed_snrs if MIN_SNR <= s <= MAX_SNR))
    if not observed_snrs:
        return []

    if USE_FULL_INTEGER_SNR_GRID:
        return list(range(min(observed_snrs), max(observed_snrs) + 1))
    return observed_snrs


def _remove_isolated_nonmonotonic_points(snrs, values, max_bad_points=1):
    """
    Remove isolated interior points that violate monotonic non-increasing behavior.
    Such points are replaced by NaN so they can later be interpolated.

    A point y[i] is flagged if:
      - y[i-1], y[i], y[i+1] are finite
      - y[i] > y[i-1]  (increase relative to previous point)
      - and y[i] > y[i+1] (local bump / spike)

    This is conservative and avoids removing a whole sloped region.

    Parameters
    ----------
    snrs : list/array
        Sorted SNRs
    values : list/array
        Curve values with possible NaNs
    max_bad_points : int
        Maximum number of suspicious points to remove

    Returns
    -------
    cleaned_values : np.ndarray
    removed_positions : list[int]
    """
    y = np.asarray(values, dtype=float).copy()
    n = len(y)
    removed_positions = []

    if n < 3:
        return y, removed_positions

    candidates = []
    for i in range(1, n - 1):
        if not (np.isfinite(y[i - 1]) and np.isfinite(y[i]) and np.isfinite(y[i + 1])):
            continue

        # local upward spike for a non-increasing curve
        if y[i] > y[i - 1] and y[i] > y[i + 1]:
            severity = y[i] - max(y[i - 1], y[i + 1])
            candidates.append((severity, i))

    # remove only the strongest few
    candidates.sort(reverse=True, key=lambda t: t[0])

    for _, i in candidates[:max_bad_points]:
        y[i] = np.nan
        removed_positions.append(i)

    return y, removed_positions


def _fill_missing_curve(snrs, values, use_log_interp=True, max_gap=3):
    """
    Fill small interior missing gaps in a single seed curve.

    Parameters
    ----------
    snrs : list/array of SNRs (must be sorted)
    values : list/array of y-values, with np.nan for missing points
    use_log_interp : bool
        True for BER/BLER-like positive quantities
        False for MI or linear-scale quantities
    max_gap : int
        Maximum consecutive missing points to fill

    Returns
    -------
    filled_values : np.ndarray
    filled_positions : list[int]
        indices in the array that were interpolated
    """
    x = np.asarray(snrs, dtype=float)
    y = np.asarray(values, dtype=float).copy()

    n = len(y)
    filled_positions = []

    if n == 0:
        return y, filled_positions

    finite = np.isfinite(y)
    if finite.sum() < 2:
        return y, filled_positions

    i = 0
    while i < n:
        if np.isfinite(y[i]):
            i += 1
            continue

        start = i
        while i < n and not np.isfinite(y[i]):
            i += 1
        end = i - 1

        gap_len = end - start + 1
        left = start - 1
        right = end + 1

        # Only fill interior gaps bracketed by finite points
        if left < 0 or right >= n:
            continue
        if not np.isfinite(y[left]) or not np.isfinite(y[right]):
            continue
        if gap_len > max_gap:
            continue

        x_left, x_right = x[left], x[right]
        y_left, y_right = y[left], y[right]

        if use_log_interp:
            if y_left <= 0 or y_right <= 0:
                continue
            ly_left = np.log10(y_left)
            ly_right = np.log10(y_right)

            for k in range(start, end + 1):
                alpha = (x[k] - x_left) / (x_right - x_left)
                y[k] = 10 ** ((1 - alpha) * ly_left + alpha * ly_right)
                filled_positions.append(k)
        else:
            for k in range(start, end + 1):
                alpha = (x[k] - x_left) / (x_right - x_left)
                y[k] = (1 - alpha) * y_left + alpha * y_right
                filled_positions.append(k)

    return y, filled_positions


def _fill_all_missing_points(snrs, values, use_log_interp=True):
    """
    Fill missing points in a single curve.

    Log-scale behavior (BER/BLER), assuming monotonic non-increasing in SNR:
    - If the source data contains an observed 0 at SNR=Z, every position
      from Z onwards is LOCKED to 0 (NaNs in that range also become 0).
      The fit is computed only on positions BEFORE Z, so it isn't pulled
      toward the cliff. On a log plot, those zero tail points are not
      rendered, so the curve drops off the chart cleanly.
    - For positions before Z: NaN (and any non-positive) cells are filled
      by piecewise-linear interp / linear extrapolation in log10 space,
      using only positive finite observations.
    - Predicted values are upper-bounded by 1.0. If they dip below
      ZERO_THRESHOLD (1e-12), the curve sticks at 0 from that point on.

    Linear-scale behavior (MI): piecewise-linear interp/extrap over finite
    values; only NaN positions are filled.

    snrs must be sorted ascending.

    Returns
    -------
    filled_values : np.ndarray
    filled_positions : list[int]
    """
    x = np.asarray(snrs, dtype=float)
    y = np.asarray(values, dtype=float).copy()
    n = len(y)
    filled_positions = []

    if n == 0:
        return y, filled_positions

    # For log scale: first observed 0 marks the start of the tail zero region.
    if use_log_interp:
        zero_idx = np.flatnonzero(np.isfinite(y) & (y == 0))
        tail_start = int(zero_idx[0]) if zero_idx.size > 0 else n
    else:
        tail_start = n

    # Fit and fill the pre-tail region [0, tail_start).
    if use_log_interp:
        pre_missing = ~np.isfinite(y[:tail_start]) | (y[:tail_start] <= 0)
        pre_fit_mask = np.isfinite(y[:tail_start]) & (y[:tail_start] > 0)
    else:
        pre_missing = ~np.isfinite(y[:tail_start])
        pre_fit_mask = np.isfinite(y[:tail_start])

    if pre_missing.any() and pre_fit_mask.sum() >= 2:
        x_pre = x[:tail_start]
        x_fit = x_pre[pre_fit_mask]
        y_fit = y[:tail_start][pre_fit_mask]

        x_unique, idx = np.unique(x_fit, return_index=True)
        y_unique = y_fit[idx]
        if x_unique.size >= 2:
            if use_log_interp:
                ly = np.log10(y_unique)
                f = interp1d(x_unique, ly, kind="linear",
                             fill_value="extrapolate", bounds_error=False)
                y_pred = 10 ** f(x_pre[pre_missing])
                y_pred = np.minimum(y_pred, 1.0)
            else:
                f = interp1d(x_unique, y_unique, kind="linear",
                             fill_value="extrapolate", bounds_error=False)
                y_pred = f(x_pre[pre_missing])

            pre_idx = np.flatnonzero(pre_missing)
            y[pre_idx] = y_pred
            filled_positions.extend(pre_idx.tolist())

    # Lock the tail region to 0 (log scale only).
    if use_log_interp and tail_start < n:
        tail_nan_idx = (np.flatnonzero(~np.isfinite(y[tail_start:])) + tail_start).tolist()
        y[tail_start:] = 0.0
        filled_positions.extend(tail_nan_idx)

    # Once the curve dips below ZERO_THRESHOLD, stick at 0 from that point
    # on (so the curve drops off cleanly on log scale).
    if use_log_interp:
        ZERO_THRESHOLD = 1e-4
        below = np.flatnonzero(np.isfinite(y) & (y > 0) & (y < ZERO_THRESHOLD))
        if below.size > 0:
            first_below = int(below[0])
            y[first_below:] = 0.0

    return y, filled_positions


def _has_nonzero_nll(filenames):
    """Return True if any filename contains nll=<nonzero value>."""
    for f in filenames:
        m = re.search(r'nll=([^_,\s]+)', os.path.basename(f), re.IGNORECASE)
        if m:
            try:
                if float(m.group(1)) != 0:
                    return True
            except ValueError:
                return True  # non-numeric (e.g. 'gfmi') counts as nonzero
    return False


def plot_csvs(filter_pattern=None, plot_all_iters=False, mat_out_dir=None, mat_name=None, mat_extra=None,
              seed_list=None):
    """
    Plot BER/BLER/MI from CSV files in CSV_DIR.

    Args:
        filter_pattern: Optional glob pattern string to select files.
        plot_all_iters: If True, plot all iterations (ESCNN1/2/3 etc.).
        mat_out_dir: Optional directory to save the .mat file into, overriding
            the default CSV_DIR/mat_files. Lets callers (e.g. build_analysis)
            bucket multiple .mat files from the same aug_type into their own
            subfolder instead of overwriting one shared <aug_type>.mat.
        mat_name: Optional basename (without ".mat") for the saved file,
            overriding the default aug_type-derived name.
        mat_extra: Optional dict of extra fields merged into the saved .mat
            (e.g. {"trk_mode": "sgdbcei"}) so a consumer (MATLAB) can read a
            clean label back out instead of re-parsing it from the filename,
            which build_analysis.py's SAFE() strips underscores from.
        seed_list: Optional seeds to average over, overriding the module-level `seeds` whitelist
            (build_analysis passes the one seed it is plotting, so a seed missing from `seeds`
            doesn't come out as an empty figure).
    """
    plot_all_escnn = plot_all_iters
    seeds = globals()["seeds"] if seed_list is None else list(seed_list)

    if filter_pattern is not None:
        all_files = sorted(glob.glob(os.path.join(CSV_DIR, filter_pattern)))
    else:
        all_files = sorted(glob.glob(os.path.join(CSV_DIR, "*.csv")))

    print(f"[INFO] Found {len(all_files)} files matching pattern.")
    PLOT_BER_AS_GFMI = _has_nonzero_nll(all_files)
    print(f"[INFO] PLOT_BER_AS_GFMI = {PLOT_BER_AS_GFMI}")

    n_users_present = _detect_n_users(all_files)
    if n_users_present:
        print(f"[INFO] Per-user metrics detected for {n_users_present} user(s).")
    # With a single UE, the "all UEs overlaid" and "per-UE" figures are
    # identical to the main pooled plot -- skip producing them at all. Also
    # skipped whenever PLOT_PER_UE is off (the default), regardless of UE count.
    n_users_for_ue_plots = n_users_present if (PLOT_PER_UE and n_users_present > 1) else 0

    pat_upper = (filter_pattern or "").upper()
    show_sphere = "SPHERE" in pat_upper and "PRIME_1" not in pat_upper

    mi_files_exist = any(f.endswith("_mi.csv") for f in all_files)
    # _ece.csv companions (same column layout as _mi.csv, total_ber_* columns hold the ECE):
    # when present, ECE gets a panel on the main figure, which with all four metrics becomes a 2x2 grid:
    # BLER, BER / ECE, MI (the per-UE figures keep their layout).
    ece_files_exist = any(f.endswith("_ece.csv") for f in all_files)

    if mi_files_exist:
        ue_subplot_index = {"BER": 2, "BLER": 0, "MI": 1}
    else:
        ue_subplot_index = {"BER": 1, "BLER": 0}
    subplot_index = dict(ue_subplot_index)
    if ece_files_exist and mi_files_exist:
        subplot_index = {"BLER": 0, "BER": 1, "ECE": 2, "MI": 3}
        fig, axes = plt.subplots(2, 2, figsize=(16, 12.5))
        axes = axes.ravel()
    else:
        if ece_files_exist:
            subplot_index["ECE"] = len(subplot_index)
        n_panels = len(subplot_index)
        fig, axes = plt.subplots(1, n_panels, figsize=({2: 15.6, 3: 21}[n_panels], 6.5))

    # Second figure, same layout, dedicated to per-user (UE) lines only -- kept
    # separate from the pooled/overall figure above so neither gets cluttered.
    # Only created when per-user columns are actually present in the CSVs.
    fig_ue, axes_ue = None, None
    if n_users_for_ue_plots:
        if mi_files_exist:
            fig_ue, axes_ue = plt.subplots(1, 3, figsize=(21, 6.5))
        else:
            fig_ue, axes_ue = plt.subplots(1, 2, figsize=(15.6, 6.5))

    # One more figure PER individual UE (BLER/MI/BER for just that user, all
    # detectors) -- same layout again, indexed by user number.
    figs_ue_by_user, axes_ue_by_user = [], []
    for _ in range(n_users_for_ue_plots):
        if mi_files_exist:
            f_u, a_u = plt.subplots(1, 3, figsize=(21, 6.5))
        else:
            f_u, a_u = plt.subplots(1, 2, figsize=(15.6, 6.5))
        figs_ue_by_user.append(f_u)
        axes_ue_by_user.append(a_u)

    used_seeds_overall = set()
    title_source_file = None

    plot_types = ["BLER", "BER"]
    if mi_files_exist:
        plot_types = ["BLER", "MI", "BER"]
    if ece_files_exist:
        plot_types.append("ECE")

    bler_snrs = None
    bler_avg_curves = None
    ber_snrs = None
    ber_avg_curves = None
    mi_snrs = None
    mi_avg_curves = None
    ece_snrs = None
    ece_avg_curves = None

    for plot_type in plot_types:
        ax = axes[subplot_index[plot_type]]
        # per-UE figures have no ECE panel
        on_ue = plot_type in ue_subplot_index
        ax_ue = axes_ue[ue_subplot_index[plot_type]] if (axes_ue is not None and on_ue) else None
        ax_ue_by_user = [a_u[ue_subplot_index[plot_type]] for a_u in axes_ue_by_user] if on_ue else []

        if plot_type == "BER":
            search_pattern = r"SNR=(-?\d+)"
            target_y = 0.01
            ylabel_cur = "GFMI" if PLOT_BER_AS_GFMI else "BER"
            use_log_interp_for_missing = not PLOT_BER_AS_GFMI
        elif plot_type == "BLER":
            search_pattern = r"_SNR=(-?\d+)_bler\.csv$"
            target_y = 0.1
            ylabel_cur = "BLER"
            use_log_interp_for_missing = True
        elif plot_type == "ECE":
            search_pattern = r"_SNR=(-?\d+)_ece\.csv$"
            target_y = None
            ylabel_cur = "ECE"
            # linear: ECE is not monotone in SNR, so the log path's non-monotonic-point removal
            # (meant for BLER/BER waterfalls) must not touch it
            use_log_interp_for_missing = False
        else:  # MI
            search_pattern = r"_SNR=(-?\d+)_mi\.csv$"
            target_y = None
            ylabel_cur = "MI"
            use_log_interp_for_missing = False

        # Store values per seed per SNR per key
        seed_snr_dict = defaultdict(lambda: defaultdict(dict))
        observed_snrs = set()

        for seed in seeds:
            seed_files = sorted(
                f for f in all_files
                if (f"seed={seed}" in os.path.basename(f) or f"_s={seed}_" in os.path.basename(f))
                and "_SNR=" in os.path.basename(f)
            )
            if not seed_files:
                continue

            seen_snr = set()
            unique_files = []

            for file in seed_files:
                # BER pattern also matches the _bler/_mi companions (same total_ber_* columns), so
                # without a BER csv the BLER file would be read as BER - never use them for BER.
                if plot_type == "BER" and (file.endswith("_bler.csv") or file.endswith("_mi.csv")
                                           or file.endswith("_ece.csv")):
                    continue
                match = re.search(search_pattern, file)
                if match:
                    snr = int(match.group(1))
                    if snr not in seen_snr:
                        seen_snr.add(snr)
                        unique_files.append(file)

            if not unique_files:
                continue

            used_seeds_overall.add(seed)
            if title_source_file is None:
                title_source_file = unique_files[0]

            for file in unique_files:
                match = re.search(search_pattern, file)
                if not match:
                    continue

                snr = int(match.group(1))
                if not (MIN_SNR <= snr <= MAX_SNR):
                    continue

                observed_snrs.add(snr)
                safe_file = "\\\\?\\" + os.path.abspath(file) if platform.system() == "Windows" else file
                df = pd.read_csv(safe_file)
                if plot_type == "MI":
                    # ekf.py's per-group _mi.csv: use the MI over all groups together (mi_all_<x>, the same on
                    # every row) in place of the per-group total_ber_<x> - same as compare_track_modes' MI curve
                    for c in [c for c in df.columns if c.startswith("mi_all_")]:
                        df[c.replace("mi_all_", "total_ber_", 1)] = df[c]
                # Every value below is a _col_mean(df[...]): single-row CSVs (the normal
                # case) are unaffected, but multi-row CSVs (e.g. ekf.py's per-group
                # sweeps) are averaged over all rows for this SNR.

                # ---- ESCNN ----
                if "total_ber_1" in df.columns:
                    seed_snr_dict[seed][snr]["ber_1"] = _col_mean(df["total_ber_1"])

                if "total_ber_2" in df.columns:
                    seed_snr_dict[seed][snr]["ber_2"] = _col_mean(df["total_ber_2"])
                elif "total_ber_1" in df.columns:
                    seed_snr_dict[seed][snr]["ber_2"] = _col_mean(df["total_ber_1"])

                if "total_ber_3" in df.columns:
                    seed_snr_dict[seed][snr]["ber_3"] = _col_mean(df["total_ber_3"])
                elif "total_ber_1" in df.columns:
                    seed_snr_dict[seed][snr]["ber_3"] = _col_mean(df["total_ber_1"])

                # ---- JointLLR ----
                joint_col = _get_first_present(df, ["total_ber_jointllr_1", "total_ber_jointllr"])
                if joint_col is not None:
                    seed_snr_dict[seed][snr]["ber_jointllr_1"] = _col_mean(df[joint_col])

                # ---- MHSA ----
                if any(col.startswith("total_ber_mhsa") for col in df.columns):
                    if "total_ber_mhsa" in df.columns and not any(col.startswith("total_ber_mhsa_") for col in df.columns):
                        val = _col_mean(df["total_ber_mhsa"])
                        for key in ["ber_mhsa_1", "ber_mhsa_2", "ber_mhsa_3"]:
                            seed_snr_dict[seed][snr][key] = val
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_mhsa_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_mhsa_{k}"] = _col_mean(df[colname])
                            elif "total_ber_mhsa" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_mhsa_{k}"] = _col_mean(df["total_ber_mhsa"])

                # ---- TDFDCNN (tfdfcnn) ----
                if any(col.startswith("total_ber_tfdfcnn") for col in df.columns):
                    if "total_ber_tfdfcnn" in df.columns and not any(col.startswith("total_ber_tfdfcnn_") for col in df.columns):
                        val = _col_mean(df["total_ber_tfdfcnn"])
                        for key in ["ber_tdfdcnn_1", "ber_tdfdcnn_2", "ber_tdfdcnn_3"]:
                            seed_snr_dict[seed][snr][key] = val
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_tfdfcnn_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_tdfdcnn_{k}"] = _col_mean(df[colname])
                            elif "total_ber_tdfdcnn" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_tdfdcnn_{k}"] = _col_mean(df["total_ber_tfdfcnn"])

                # ---- TDFDCNN (tdfdcnn) ----
                if any(col.startswith("total_ber_tdfdcnn") for col in df.columns):
                    if "total_ber_tdfdcnn" in df.columns and not any(col.startswith("total_ber_tdfdcnn_") for col in df.columns):
                        val = _col_mean(df["total_ber_tdfdcnn"])
                        for key in ["ber_tdfdcnn_1", "ber_tdfdcnn_2", "ber_tdfdcnn_3"]:
                            seed_snr_dict[seed][snr][key] = val
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_tdfdcnn_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_tdfdcnn_{k}"] = _col_mean(df[colname])
                            elif "total_ber_tdfdcnn" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_tdfdcnn_{k}"] = _col_mean(df["total_ber_tdfdcnn"])

                # ---- DeepSIC ----
                if any(col.startswith("total_ber_deepsic") for col in df.columns):
                    if "total_ber_deepsic" in df.columns:
                        for k in [1, 2, 3]:
                            seed_snr_dict[seed][snr][f"ber_deepsic_{k}"] = _col_mean(df["total_ber_deepsic"])
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_deepsic_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepsic_{k}"] = _col_mean(df[colname])
                            elif "total_ber_deepsic_1" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepsic_{k}"] = _col_mean(df["total_ber_deepsic_1"])

                # ---- DeepSIC-MB ----
                if any(col.startswith("total_ber_deepsicmb") for col in df.columns):
                    if "total_ber_deepsicmb" in df.columns:
                        for k in [1, 2, 3]:
                            seed_snr_dict[seed][snr][f"ber_deepsicmb_{k}"] = _col_mean(df["total_ber_deepsicmb"])
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_deepsicmb_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepsicmb_{k}"] = _col_mean(df[colname])
                            elif "total_ber_deepsicmb_1" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepsicmb_{k}"] = _col_mean(df["total_ber_deepsicmb_1"])

                # ---- DeepSTAG ----
                if any(col.startswith("total_ber_deepstag") for col in df.columns):
                    if "total_ber_deepstag" in df.columns:
                        for k in [1, 2, 3]:
                            seed_snr_dict[seed][snr][f"ber_deepstag_{k}"] = _col_mean(df["total_ber_deepstag"])
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_deepstag_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepstag_{k}"] = _col_mean(df[colname])
                            elif "total_ber_deepstag_1" in df.columns:
                                seed_snr_dict[seed][snr][f"ber_deepstag_{k}"] = _col_mean(df["total_ber_deepstag_1"])

                # ---- DeepRx ----
                if "total_ber_deeprx" in df.columns:
                    seed_snr_dict[seed][snr]["ber_deeprx"] = _col_mean(df["total_ber_deeprx"])

                # ---- LMMSE ----
                if "total_ber_lmmse" in df.columns:
                    seed_snr_dict[seed][snr]["ber_lmmse"] = _col_mean(df["total_ber_lmmse"])

                # ---- Sphere ----
                if "total_ber_sphere" in df.columns:
                    seed_snr_dict[seed][snr]["ber_sphere"] = _col_mean(df["total_ber_sphere"])

                # ---- per-user (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) ----
                for u in range(n_users_present):
                    col = f"total_ber_user{u}_1"
                    if col in df.columns:
                        seed_snr_dict[seed][snr][f"ber_user{u}_1"] = _col_mean(df[col])
                    col = f"total_ber_lmmse_user{u}"
                    if col in df.columns:
                        seed_snr_dict[seed][snr][f"ber_lmmse_user{u}"] = _col_mean(df[col])
                    col = f"total_ber_deeprx_user{u}"
                    if col in df.columns:
                        seed_snr_dict[seed][snr][f"ber_deeprx_user{u}"] = _col_mean(df[col])
                    col = f"total_ber_sphere_user{u}"
                    if col in df.columns:
                        seed_snr_dict[seed][snr][f"ber_sphere_user{u}"] = _col_mean(df[col])
                    col = _get_first_present(df, [f"total_ber_deepsic_user{u}_1", f"total_ber_deepsic_user{u}"])
                    if col is not None:
                        seed_snr_dict[seed][snr][f"ber_deepsic_user{u}_1"] = _col_mean(df[col])

                # ---- MI parsing ----
                if plot_type == "MI":
                    if "total_ber_1" in df.columns:
                        seed_snr_dict[seed][snr]["mi_1"] = _col_mean(df["total_ber_1"])

                    if "total_ber_2" in df.columns:
                        seed_snr_dict[seed][snr]["mi_2"] = _col_mean(df["total_ber_2"])
                    elif "total_ber_1" in df.columns:
                        seed_snr_dict[seed][snr]["mi_2"] = _col_mean(df["total_ber_1"])

                    if "total_ber_3" in df.columns:
                        seed_snr_dict[seed][snr]["mi_3"] = _col_mean(df["total_ber_3"])
                    elif "total_ber_1" in df.columns:
                        seed_snr_dict[seed][snr]["mi_3"] = _col_mean(df["total_ber_1"])

                    if "total_ber_lmmse" in df.columns:
                        seed_snr_dict[seed][snr]["mi_lmmse"] = _col_mean(df["total_ber_lmmse"])

                    if "total_ber_sphere" in df.columns:
                        seed_snr_dict[seed][snr]["mi_sphere"] = _col_mean(df["total_ber_sphere"])

                    if "total_ber_deeprx" in df.columns:
                        seed_snr_dict[seed][snr]["mi_deeprx"] = _col_mean(df["total_ber_deeprx"])

                    if "total_ber_deepsic" in df.columns:
                        # ekf.py naming: no iteration suffix (same fallback as the BER/BLER parser)
                        for k in [1, 2, 3]:
                            seed_snr_dict[seed][snr][f"mi_deepsic_{k}"] = _col_mean(df["total_ber_deepsic"])
                    else:
                        for k in [1, 2, 3]:
                            colname = f"total_ber_deepsic_{k}"
                            if colname in df.columns:
                                seed_snr_dict[seed][snr][f"mi_deepsic_{k}"] = _col_mean(df[colname])

                    mi_joint_col = _get_first_present(df, ["total_ber_jointllr_1", "total_ber_jointllr"])
                    if mi_joint_col is not None:
                        seed_snr_dict[seed][snr]["mi_jointllr_1"] = _col_mean(df[mi_joint_col])

                    for u in range(n_users_present):
                        col = f"total_ber_user{u}_1"
                        if col in df.columns:
                            seed_snr_dict[seed][snr][f"mi_user{u}_1"] = _col_mean(df[col])
                        col = f"total_ber_lmmse_user{u}"
                        if col in df.columns:
                            seed_snr_dict[seed][snr][f"mi_lmmse_user{u}"] = _col_mean(df[col])
                        col = f"total_ber_deeprx_user{u}"
                        if col in df.columns:
                            seed_snr_dict[seed][snr][f"mi_deeprx_user{u}"] = _col_mean(df[col])
                        col = f"total_ber_sphere_user{u}"
                        if col in df.columns:
                            seed_snr_dict[seed][snr][f"mi_sphere_user{u}"] = _col_mean(df[col])
                        col = _get_first_present(df, [f"total_ber_deepsic_user{u}_1", f"total_ber_deepsic_user{u}"])
                        if col is not None:
                            seed_snr_dict[seed][snr][f"mi_deepsic_user{u}_1"] = _col_mean(df[col])

        snrs = _build_snr_grid(observed_snrs)

        if len(snrs) == 0:
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylabel_cur)
            if plot_type != "MI":
                ax.set_yscale("log")
            ax.grid(True)
            ax.set_title(f"No matching files found for {plot_type}")
            continue

        if plot_type == "BLER":
            bler_snrs = snrs
        elif plot_type == "BER":
            ber_snrs = snrs
        elif plot_type == "ECE":
            ece_snrs = snrs
        else:  # MI
            mi_snrs = snrs

        def avg(key, use_log_interp):
            curves = []
            interp_report = []
            nonmono_report = []
            extrap_report = []

            for seed in seeds:
                y = []
                for s in snrs:
                    y.append(seed_snr_dict.get(seed, {}).get(s, {}).get(key, np.nan))

                y = np.asarray(y, dtype=float)

                # Step 0: on log-scale quantities, treat exact 0 as unobserved.
                # Log scale can't render it, and isolated zeros between positive
                # neighbors (statistical misses) would otherwise block downstream
                # interpolation because 0.0 is finite, not NaN.
                if CLEANUP_ENABLED and use_log_interp:
                    y = np.where(y == 0, np.nan, y)

                # Step 1: remove isolated non-monotonic points
                if REMOVE_ISOLATED_NONMONO_POINTS and use_log_interp:
                    y_cleaned, removed_idx = _remove_isolated_nonmonotonic_points(
                        snrs, y, max_bad_points=MAX_BAD_POINTS_PER_CURVE
                    )
                    if PRINT_NONMONO_SUMMARY and removed_idx:
                        nonmono_report.append((seed, [snrs[i] for i in removed_idx]))
                    y = y_cleaned

                # Step 2: interpolate the resulting missing points
                if INTERPOLATE_MISSING_PER_SEED:
                    y_filled, filled_idx = _fill_missing_curve(
                        snrs,
                        y,
                        use_log_interp=use_log_interp,
                        max_gap=MAX_INTERP_GAP
                    )
                    if PRINT_INTERP_SUMMARY and filled_idx:
                        interp_report.append((seed, [snrs[i] for i in filled_idx]))
                    y = y_filled

                # Step 3: fill every remaining missing point (interior + endpoints)
                if FILL_ALL_MISSING_PER_SEED:
                    y_filled_all, all_filled_idx = _fill_all_missing_points(
                        snrs,
                        y,
                        use_log_interp=use_log_interp,
                    )
                    if PRINT_FILL_SUMMARY and all_filled_idx:
                        extrap_report.append((seed, [snrs[i] for i in all_filled_idx]))
                    y = y_filled_all

                curves.append(y)

            if PRINT_NONMONO_SUMMARY and nonmono_report:
                pretty = ", ".join([f"seed {seed}: {pts}" for seed, pts in nonmono_report])
                print(f"[INFO] Removed non-monotonic points for key '{key}' in panel '{plot_type}': {pretty}")

            if PRINT_INTERP_SUMMARY and interp_report:
                pretty = ", ".join([f"seed {seed}: {pts}" for seed, pts in interp_report])
                print(f"[INFO] Interpolated missing points for key '{key}' in panel '{plot_type}': {pretty}")

            if PRINT_FILL_SUMMARY and extrap_report:
                pretty = ", ".join([f"seed {seed}: {len(pts)} pts ({min(pts)}..{max(pts)} dB)" for seed, pts in extrap_report])
                print(f"[INFO] Filled missing points (interp+extrap) for key '{key}' in panel '{plot_type}': {pretty}")

            curves = np.asarray(curves, dtype=float)
            with np.errstate(invalid="ignore"):
                mean_curve = np.nanmean(curves, axis=0)

            # Remove isolated non-monotonic spikes from the averaged curve, then interpolate
            if use_log_interp:
                if CLEANUP_ENABLED:
                    mean_curve = np.where(mean_curve == 0, np.nan, mean_curve)
                mean_curve, removed_idx = _remove_isolated_nonmonotonic_points(
                    snrs, mean_curve, max_bad_points=MAX_BAD_POINTS_PER_CURVE
                )
                if PRINT_NONMONO_SUMMARY and removed_idx:
                    print(f"[INFO] Removed non-monotonic points from averaged curve for key '{key}': SNRs={[snrs[i] for i in removed_idx]}")
                mean_curve, _ = _fill_missing_curve(snrs, mean_curve, use_log_interp=True, max_gap=MAX_INTERP_GAP)

            return mean_curve.tolist()

        markers = ["o", "*", "x", "D", "+", "s"]
        dashes = [":", "-.", "--", "-", "-"]

        if plot_type == "ECE":
            # The generic column parser above already put the _ece.csv's total_ber_* columns into the
            # ber_* keys (in this panel they hold ECE values) - read them from there. Pooled lines
            # only (no per-UE ECE figures). Same detectors/colors/markers as the MI panel.
            ece_1 = avg("ber_1", use_log_interp=False)
            ece_2 = avg("ber_2", use_log_interp=False)
            ece_3 = avg("ber_3", use_log_interp=False)
            ece_jointllr_1 = avg("ber_jointllr_1", use_log_interp=False)
            ece_lmmse = avg("ber_lmmse", use_log_interp=False)
            ece_sphere = avg("ber_sphere", use_log_interp=False)
            ece_deeprx = avg("ber_deeprx", use_log_interp=False)
            ece_deepsic_1 = avg("ber_deepsic_1", use_log_interp=False)

            ece_avg_curves = {
                "ece_1":          ece_1,
                "ece_2":          ece_2,
                "ece_3":          ece_3,
                "ece_lmmse":      ece_lmmse,
                "ece_sphere":     ece_sphere,
                "ece_deeprx":     ece_deeprx,
                "ece_deepsic_1":  ece_deepsic_1,
                "ece_jointllr_1": ece_jointllr_1,
            }

            def _has(y):
                a = np.asarray(y, dtype=float)
                return np.isfinite(a).any() and not np.all(a[np.isfinite(a)] == 0)

            ax.semilogy(snrs, ece_1, linestyle=dashes[0] if plot_all_escnn else USER_LINESTYLES[0],
                        marker=markers[0], color="g", label="ESCNN1" if plot_all_escnn else "ESCNN")
            if plot_all_escnn:
                ax.semilogy(snrs, ece_2, linestyle=dashes[1], marker=markers[1], color="g", label="ESCNN2")
                ax.semilogy(snrs, ece_3, linestyle=dashes[2], marker=markers[2], color="g", label="ESCNN3")
            if _has(ece_jointllr_1):
                ax.semilogy(snrs, ece_jointllr_1, linestyle="-", marker=markers[5], color="b", label="JointLLR1")
            if _has(ece_lmmse):
                ax.semilogy(snrs, ece_lmmse, linestyle=USER_LINESTYLES[0], marker=markers[0], color="r", label="LMMSE")
            if show_sphere and _has(ece_sphere):
                ax.semilogy(snrs, ece_sphere, linestyle=dashes[4], marker=markers[4], color="brown", label="Sphere")
            if _has(ece_deepsic_1):
                ax.semilogy(snrs, ece_deepsic_1, linestyle=dashes[0], marker=markers[0], color="purple", label="DeepSIC1")
            if _has(ece_deeprx):
                ax.semilogy(snrs, ece_deeprx, linestyle=dashes[3], marker=markers[3], color="cyan", label="DeepRx")

            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylabel_cur)
            ax.grid(True, which="both")
            # ECE usually spans < 2 decades - label the minor ticks so values can be read off
            from matplotlib.ticker import LogFormatterSciNotation
            ax.yaxis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False, minor_thresholds=(2, 0.5)))
            _grouped_legend(ax)

        elif plot_type == "MI":
            # MI is bounded at 1 bit/symbol; values above are numerical artifacts.
            def _clip_mi(v):
                arr = np.asarray(v, dtype=float)
                return np.minimum(arr, 1.0).tolist()

            mi_1 = _clip_mi(avg("mi_1", use_log_interp=False))
            mi_2 = _clip_mi(avg("mi_2", use_log_interp=False))
            mi_3 = _clip_mi(avg("mi_3", use_log_interp=False))
            mi_jointllr_1 = _clip_mi(avg("mi_jointllr_1", use_log_interp=False))
            mi_lmmse = _clip_mi(avg("mi_lmmse", use_log_interp=False))
            mi_sphere = _clip_mi(avg("mi_sphere", use_log_interp=False))
            mi_deeprx = _clip_mi(avg("mi_deeprx", use_log_interp=False))
            mi_deepsic_1 = _clip_mi(avg("mi_deepsic_1", use_log_interp=False))

            mi_avg_curves = {
                "mi_1":           mi_1,
                "mi_2":           mi_2,
                "mi_3":           mi_3,
                "mi_lmmse":       mi_lmmse,
                "mi_sphere":      mi_sphere,
                "mi_deeprx":      mi_deeprx,
                "mi_deepsic_1":   mi_deepsic_1,
                "mi_jointllr_1":  mi_jointllr_1,
            }

            # Pooled ESCNN <-> ESCNN-UE0 swap their marker/linestyle (see the
            # matching swap in the per-user loop below) -- only when showing
            # ESCNN as a single line; with plot_all_iters the 1/2/3 markers
            # still disambiguate iterations as before.
            ax.plot(snrs, mi_1, linestyle=dashes[0] if plot_all_escnn else USER_LINESTYLES[0],
                    marker=markers[0], color="g",
                    label="ESCNN1" if plot_all_escnn else "ESCNN")
            if plot_all_escnn:
                ax.plot(snrs, mi_2, linestyle=dashes[1], marker=markers[1], color="g", label="ESCNN2")
                ax.plot(snrs, mi_3, linestyle=dashes[2], marker=markers[2], color="g", label="ESCNN3")

            mi_joint_arr = np.asarray(mi_jointllr_1, dtype=float)
            if np.isfinite(mi_joint_arr).any():
                ax.plot(snrs, mi_jointllr_1, linestyle="-", marker=markers[5], color="b", label="JointLLR1")

            mi_lmmse_arr = np.asarray(mi_lmmse, dtype=float)
            if np.isfinite(mi_lmmse_arr).any():
                # Pooled LMMSE <-> LMMSE-UE0 swap their marker (linestyle is "-" either way).
                ax.plot(snrs, mi_lmmse, linestyle=USER_LINESTYLES[0], marker=markers[0], color="r", label="LMMSE")

            if show_sphere:
                mi_sphere_arr = np.asarray(mi_sphere, dtype=float)
                if np.isfinite(mi_sphere_arr).any():
                    ax.plot(snrs, mi_sphere, linestyle=dashes[4], marker=markers[4], color="brown", label="Sphere")

            mi_deepsic_arr = np.asarray(mi_deepsic_1, dtype=float)
            if np.isfinite(mi_deepsic_arr).any() and not np.all(mi_deepsic_arr[np.isfinite(mi_deepsic_arr)] == 0):
                ax.plot(snrs, mi_deepsic_1, linestyle=dashes[0], marker=markers[0], color="purple", label="DeepSIC1")

            mi_deeprx_arr = np.asarray(mi_deeprx, dtype=float)
            if np.isfinite(mi_deeprx_arr).any() and not np.all(mi_deeprx_arr[np.isfinite(mi_deeprx_arr)] == 0):
                ax.plot(snrs, mi_deeprx, linestyle=dashes[3], marker=markers[3], color="cyan", label="DeepRx")

            # Plots a per-user line on both the combined "all UEs" axis and
            # that user's own individual axis.
            def _plot_ue_all(u, *args, **kwargs):
                if ax_ue is not None:
                    ax_ue.plot(*args, **kwargs)
                ax_ue_by_user[u].plot(*args, **kwargs)

            # ---- per-user (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) ----
            # Color stays tied to the detector (same hue as its pooled line);
            # user index varies lightness (shade) and linestyle instead.
            for u in range(n_users_for_ue_plots):
                ls_u = USER_LINESTYLES[u % len(USER_LINESTYLES)]
                marker_u = markers[u % len(markers)]
                # UE0 swaps marker/linestyle with the pooled line (see above) for
                # ESCNN and LMMSE specifically -- everything else uses the plain cycle.
                ls_escnn_u = dashes[0] if u == 0 else ls_u
                # "P" (bold filled plus) instead of thin "+" -- much easier to spot
                # against gridlines/other thin strokes.
                marker_escnn_u = "P" if u == 0 else marker_u
                marker_lmmse_u = "P" if u == 0 else marker_u

                mi_esc_u = _clip_mi(avg(f"mi_user{u}_1", use_log_interp=False))
                arr = np.asarray(mi_esc_u, dtype=float)
                if np.isfinite(arr).any():
                    _plot_ue_all(u, snrs, mi_esc_u, linestyle=ls_escnn_u, marker=marker_escnn_u,
                                 color=_user_shade("g", u, n_users_present), label=f"ESCNN UE{u}")

                mi_lmmse_u = _clip_mi(avg(f"mi_lmmse_user{u}", use_log_interp=False))
                arr = np.asarray(mi_lmmse_u, dtype=float)
                if np.isfinite(arr).any():
                    _plot_ue_all(u, snrs, mi_lmmse_u, linestyle=ls_u, marker=marker_lmmse_u,
                                 color=_user_shade("r", u, n_users_present), label=f"LMMSE UE{u}")

                if show_sphere:
                    mi_sphere_u = _clip_mi(avg(f"mi_sphere_user{u}", use_log_interp=False))
                    arr = np.asarray(mi_sphere_u, dtype=float)
                    if np.isfinite(arr).any():
                        _plot_ue_all(u, snrs, mi_sphere_u, linestyle=ls_u, marker=markers[u % len(markers)],
                                     color=_user_shade("brown", u, n_users_present), label=f"Sphere UE{u}")

                mi_deeprx_u = _clip_mi(avg(f"mi_deeprx_user{u}", use_log_interp=False))
                arr = np.asarray(mi_deeprx_u, dtype=float)
                if np.isfinite(arr).any():
                    _plot_ue_all(u, snrs, mi_deeprx_u, linestyle=ls_u, marker=markers[u % len(markers)],
                                 color=_user_shade("cyan", u, n_users_present), label=f"DeepRx UE{u}")

                mi_deepsic_u = _clip_mi(avg(f"mi_deepsic_user{u}_1", use_log_interp=False))
                arr = np.asarray(mi_deepsic_u, dtype=float)
                if np.isfinite(arr).any() and not np.all(arr[np.isfinite(arr)] == 0):
                    _plot_ue_all(u, snrs, mi_deepsic_u, linestyle=ls_u, marker=markers[u % len(markers)],
                                 color=_user_shade("purple", u, n_users_present), label=f"DeepSIC UE{u}")

            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylabel_cur)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True)
            _grouped_legend(ax)

            if ax_ue is not None:
                ax_ue.set_xlabel("SNR (dB)")
                ax_ue.set_ylabel(ylabel_cur)
                ax_ue.set_ylim(0.0, 1.0)
                ax_ue.grid(True)
                _grouped_legend(ax_ue)

            for u, ax_u in enumerate(ax_ue_by_user):
                ax_u.set_xlabel("SNR (dB)")
                ax_u.set_ylabel(ylabel_cur)
                ax_u.set_ylim(0.0, 1.0)
                ax_u.grid(True)
                _grouped_legend(ax_u)

        else:
            ber_1 = avg("ber_1", use_log_interp=use_log_interp_for_missing)
            ber_2 = avg("ber_2", use_log_interp=use_log_interp_for_missing)
            ber_3 = avg("ber_3", use_log_interp=use_log_interp_for_missing)
            ber_jointllr_1 = avg("ber_jointllr_1", use_log_interp=use_log_interp_for_missing)
            ber_lmmse = avg("ber_lmmse", use_log_interp=use_log_interp_for_missing)
            ber_sphere = avg("ber_sphere", use_log_interp=use_log_interp_for_missing)

            def _plot(y, *args, target_ax=None, **kwargs):
                target_axes = [ax] if target_ax is None else (
                    target_ax if isinstance(target_ax, (list, tuple)) else [target_ax])
                for a in target_axes:
                    if PLOT_BER_AS_GFMI and plot_type == "BER":
                        a.plot(*args, y, **kwargs)
                    else:
                        a.semilogy(*args, y, **kwargs)

            snr_target_1 = _safe_interp_x_to_y(ber_1, snrs, target_y)
            escnn1_name = "ESCNN1" if plot_all_escnn else "ESCNN"
            lbl1 = escnn1_name if PLOT_BER_AS_GFMI and plot_type == "BER" else f"{escnn1_name} @ {round(100 * target_y)}% = {snr_target_1}"
            # Pooled ESCNN <-> ESCNN-UE0 swap their marker/linestyle -- see the
            # matching swap in the per-user loop below and the MI branch above.
            _plot(ber_1, snrs, linestyle=dashes[0] if plot_all_escnn else USER_LINESTYLES[0],
                  marker=markers[0], color="g", label=lbl1)

            if plot_all_escnn:
                snr_target_2 = _safe_interp_x_to_y(ber_2, snrs, target_y)
                lbl2 = "ESCNN2" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"ESCNN2 @ {round(100 * target_y)}% = {snr_target_2}"
                _plot(ber_2, snrs, linestyle=dashes[1], marker=markers[1], color="g", label=lbl2)

                snr_target_3 = _safe_interp_x_to_y(ber_3, snrs, target_y)
                lbl3 = "ESCNN3" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"ESCNN3 @ {round(100 * target_y)}% = {snr_target_3}"
                _plot(ber_3, snrs, linestyle=dashes[2], marker=markers[2], color="g", label=lbl3)

            joint_arr = np.asarray(ber_jointllr_1, dtype=float)
            if np.isfinite(joint_arr).any() and not np.all(joint_arr[np.isfinite(joint_arr)] == 0):
                snr_target_joint = _safe_interp_x_to_y(ber_jointllr_1, snrs, target_y)
                lbl_joint = "JointLLR1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"JointLLR1 @ {round(100 * target_y)}% = {snr_target_joint}"
                _plot(ber_jointllr_1, snrs, linestyle="-", marker=markers[5], color="b", label=lbl_joint)

            snr_target_lmmse = _safe_interp_x_to_y(ber_lmmse, snrs, target_y)
            lbl_lmmse = "LMMSE" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"LMMSE @ {round(100 * target_y)}% = {snr_target_lmmse}"
            # Pooled LMMSE <-> LMMSE-UE0 swap their marker (linestyle is "-" either way).
            _plot(ber_lmmse, snrs, linestyle=USER_LINESTYLES[0], marker=markers[0], color="r", label=lbl_lmmse)

            if show_sphere:
                sphere_arr = np.asarray(ber_sphere, dtype=float)
                if np.isfinite(sphere_arr).any() and not np.all(sphere_arr[np.isfinite(sphere_arr)] == 0):
                    snr_target_sphere = _safe_interp_x_to_y(ber_sphere, snrs, target_y)
                    lbl_sphere = "Sphere" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"Sphere @ {round(100 * target_y)}% = {snr_target_sphere}"
                    _plot(ber_sphere, snrs, linestyle=dashes[4], marker=markers[4], color="brown", label=lbl_sphere)

            ber_deepsic_1 = avg("ber_deepsic_1", use_log_interp=use_log_interp_for_missing)
            deepsic_arr = np.asarray(ber_deepsic_1, dtype=float)
            if np.isfinite(deepsic_arr).any() and not np.all(deepsic_arr[np.isfinite(deepsic_arr)] == 0):
                snr_target_deepsic = _safe_interp_x_to_y(ber_deepsic_1, snrs, target_y)
                lbl_ds = "DeepSIC1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepSIC1 @ {round(100 * target_y)}% = {snr_target_deepsic}"
                _plot(ber_deepsic_1, snrs, linestyle=dashes[0], marker=markers[0], color="purple", label=lbl_ds)

            if plot_all_escnn:
                ber_deepsic_2 = avg("ber_deepsic_2", use_log_interp=use_log_interp_for_missing)
                deepsic2_arr = np.asarray(ber_deepsic_2, dtype=float)
                if np.isfinite(deepsic2_arr).any() and not np.all(deepsic2_arr[np.isfinite(deepsic2_arr)] == 0):
                    snr_target_deepsic2 = _safe_interp_x_to_y(ber_deepsic_2, snrs, target_y)
                    lbl_ds2 = "DeepSIC2" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepSIC2 @ {round(100 * target_y)}% = {snr_target_deepsic2}"
                    _plot(ber_deepsic_2, snrs, linestyle=dashes[1], marker=markers[1], color="purple", label=lbl_ds2)

                ber_deepsic_3 = avg("ber_deepsic_3", use_log_interp=use_log_interp_for_missing)
                deepsic3_arr = np.asarray(ber_deepsic_3, dtype=float)
                if np.isfinite(deepsic3_arr).any() and not np.all(deepsic3_arr[np.isfinite(deepsic3_arr)] == 0):
                    snr_target_deepsic3 = _safe_interp_x_to_y(ber_deepsic_3, snrs, target_y)
                    lbl_ds3 = "DeepSIC3" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepSIC3 @ {round(100 * target_y)}% = {snr_target_deepsic3}"
                    _plot(ber_deepsic_3, snrs, linestyle=dashes[2], marker=markers[2], color="purple", label=lbl_ds3)

            ber_deeprx = avg("ber_deeprx", use_log_interp=use_log_interp_for_missing)
            deeprx_arr = np.asarray(ber_deeprx, dtype=float)
            if np.isfinite(deeprx_arr).any() and not np.all(deeprx_arr[np.isfinite(deeprx_arr)] == 0):
                snr_target_deeprx = _safe_interp_x_to_y(ber_deeprx, snrs, target_y)
                lbl_drx = "DeepRx" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepRx @ {round(100 * target_y)}% = {snr_target_deeprx}"
                _plot(ber_deeprx, snrs, linestyle=dashes[3], marker=markers[3], color="cyan", label=lbl_drx)

            ber_mhsa_1 = avg("ber_mhsa_1", use_log_interp=use_log_interp_for_missing)
            mhsa_arr = np.asarray(ber_mhsa_1, dtype=float)
            if np.isfinite(mhsa_arr).any() and not np.all(mhsa_arr[np.isfinite(mhsa_arr)] == 0):
                snr_target_mhsa = _safe_interp_x_to_y(ber_mhsa_1, snrs, target_y)
                lbl_mhsa = "MHSA1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"MHSA1 @ {round(100 * target_y)}% = {snr_target_mhsa}"
                _plot(ber_mhsa_1, snrs, linestyle=dashes[0], marker=markers[0], color="orange", label=lbl_mhsa)

            ber_tdfdcnn_1 = avg("ber_tdfdcnn_1", use_log_interp=use_log_interp_for_missing)
            tdfdcnn_arr = np.asarray(ber_tdfdcnn_1, dtype=float)
            if np.isfinite(tdfdcnn_arr).any() and not np.all(tdfdcnn_arr[np.isfinite(tdfdcnn_arr)] == 0):
                snr_target_tdfdcnn = _safe_interp_x_to_y(ber_tdfdcnn_1, snrs, target_y)
                lbl_tdf = "TDFDCNN1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"TDFDCNN1 @ {round(100 * target_y)}% = {snr_target_tdfdcnn}"
                _plot(ber_tdfdcnn_1, snrs, linestyle=dashes[1], marker=markers[1], color="olive", label=lbl_tdf)

            ber_deepsicmb_1 = avg("ber_deepsicmb_1", use_log_interp=use_log_interp_for_missing)
            deepsicmb_arr = np.asarray(ber_deepsicmb_1, dtype=float)
            if np.isfinite(deepsicmb_arr).any() and not np.all(deepsicmb_arr[np.isfinite(deepsicmb_arr)] == 0):
                snr_target_deepsicmb = _safe_interp_x_to_y(ber_deepsicmb_1, snrs, target_y)
                lbl_mb = "DeepSIC-MB1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepSIC-MB1 @ {round(100 * target_y)}% = {snr_target_deepsicmb}"
                _plot(ber_deepsicmb_1, snrs, linestyle=dashes[2], marker=markers[2], color="magenta", label=lbl_mb)

            ber_deepstag_1 = avg("ber_deepstag_1", use_log_interp=use_log_interp_for_missing)
            deepstag_arr = np.asarray(ber_deepstag_1, dtype=float)
            if np.isfinite(deepstag_arr).any() and not np.all(deepstag_arr[np.isfinite(deepstag_arr)] == 0):
                snr_target_deepstag = _safe_interp_x_to_y(ber_deepstag_1, snrs, target_y)
                lbl_stag = "DeepSTAG1" if PLOT_BER_AS_GFMI and plot_type == "BER" else f"DeepSTAG1 @ {round(100 * target_y)}% = {snr_target_deepstag}"
                _plot(ber_deepstag_1, snrs, linestyle=dashes[3], marker=markers[5], color="teal", label=lbl_stag)

            # ---- per-user (ESCNN, LMMSE, DeepRx, DeepSIC, Sphere) ----
            # Color stays tied to the detector (same hue as its pooled line);
            # user index varies lightness (shade) and linestyle instead.
            def _plot_user(key, det_name, u, base_color, zero_check=False, linestyle=None, marker=None):
                y = avg(key, use_log_interp=use_log_interp_for_missing)
                arr = np.asarray(y, dtype=float)
                if not np.isfinite(arr).any():
                    return
                if zero_check and np.all(arr[np.isfinite(arr)] == 0):
                    return
                snr_target_u = _safe_interp_x_to_y(y, snrs, target_y)
                lbl_u = f"{det_name} UE{u}" if PLOT_BER_AS_GFMI and plot_type == "BER" \
                    else f"{det_name} UE{u} @ {round(100 * target_y)}% = {snr_target_u}"
                ls = linestyle if linestyle is not None else USER_LINESTYLES[u % len(USER_LINESTYLES)]
                mk = marker if marker is not None else markers[u % len(markers)]
                target_axes = ([ax_ue] if ax_ue is not None else []) + [ax_ue_by_user[u]]
                _plot(y, snrs, linestyle=ls, marker=mk, target_ax=target_axes,
                      color=_user_shade(base_color, u, n_users_present), label=lbl_u)

            for u in range(n_users_for_ue_plots):
                # UE0 swaps marker/linestyle with the pooled line for ESCNN and
                # LMMSE specifically (see the pooled plot calls above).
                _plot_user(f"ber_user{u}_1", "ESCNN", u, "g",
                           linestyle=dashes[0] if u == 0 else None, marker="P" if u == 0 else None)
                _plot_user(f"ber_lmmse_user{u}", "LMMSE", u, "r",
                           marker="P" if u == 0 else None)
                if show_sphere:
                    _plot_user(f"ber_sphere_user{u}", "Sphere", u, "brown")
                _plot_user(f"ber_deeprx_user{u}", "DeepRx", u, "cyan")
                _plot_user(f"ber_deepsic_user{u}_1", "DeepSIC", u, "purple", zero_check=True)

            if plot_type == "BLER":
                bler_avg_curves = {
                    "ber_1":         ber_1,
                    "ber_2":         ber_2,
                    "ber_3":         ber_3,
                    "ber_lmmse":     ber_lmmse,
                    "ber_sphere":    ber_sphere,
                    "ber_deeprx":    ber_deeprx,
                    "ber_deepsic_1": ber_deepsic_1,
                    "ber_mhsa_1":    ber_mhsa_1,
                    "ber_jointllr_1":ber_jointllr_1,
                }
            elif plot_type == "BER":
                ber_avg_curves = {
                    "ber_1":         ber_1,
                    "ber_2":         ber_2,
                    "ber_3":         ber_3,
                    "ber_lmmse":     ber_lmmse,
                    "ber_sphere":    ber_sphere,
                    "ber_deeprx":    ber_deeprx,
                    "ber_deepsic_1": ber_deepsic_1,
                    "ber_mhsa_1":    ber_mhsa_1,
                    "ber_jointllr_1":ber_jointllr_1,
                }

            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylabel_cur)
            if PLOT_BER_AS_GFMI and plot_type == "BER":
                ax.set_ylim(0.0, 1.0)
            else:
                ax.set_yscale("log")
                _apply_bler_floor(ax, plot_type)
            ax.grid(True)
            _grouped_legend(ax)

            if ax_ue is not None:
                ax_ue.set_xlabel("SNR (dB)")
                ax_ue.set_ylabel(ylabel_cur)
                if PLOT_BER_AS_GFMI and plot_type == "BER":
                    ax_ue.set_ylim(0.0, 1.0)
                else:
                    ax_ue.set_yscale("log")
                    _apply_bler_floor(ax_ue, plot_type)
                ax_ue.grid(True)
                _grouped_legend(ax_ue)

            for ax_u in ax_ue_by_user:
                ax_u.set_xlabel("SNR (dB)")
                ax_u.set_ylabel(ylabel_cur)
                if PLOT_BER_AS_GFMI and plot_type == "BER":
                    ax_u.set_ylim(0.0, 1.0)
                else:
                    ax_u.set_yscale("log")
                    _apply_bler_floor(ax_u, plot_type)
                ax_u.grid(True)
                _grouped_legend(ax_u)

    used_seeds_sorted = sorted(used_seeds_overall)
    if title_source_file is not None:
        original_name = os.path.basename(title_source_file)
        cleaned_name = build_cleaned_title_from_filename(original_name)
    else:
        cleaned_name = "(No files found)"

    global_title_text = "Averaged across seeds actually used: " + ", ".join(map(str, used_seeds_sorted)) + "\n" + cleaned_name

    fig.suptitle(global_title_text, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92 if fig.get_figheight() < 10 else 0.96])

    save_path = os.path.join(CSV_DIR, "plot_output.png")
    fig.savefig(save_path, dpi=180)
    print(f"[INFO] Plot saved to: {save_path}")

    if fig_ue is not None:
        fig_ue.suptitle(global_title_text + "\n(per-UE)", fontsize=12)
        fig_ue.tight_layout(rect=[0, 0, 1, 0.90])
        save_path_ue = os.path.join(CSV_DIR, "plot_output_peruser.png")
        fig_ue.savefig(save_path_ue, dpi=180)
        print(f"[INFO] Per-user plot saved to: {save_path_ue}")

    for u, fig_u in enumerate(figs_ue_by_user):
        fig_u.suptitle(global_title_text + f"\n(UE{u})", fontsize=12)
        fig_u.tight_layout(rect=[0, 0, 1, 0.90])
        save_path_u = os.path.join(CSV_DIR, f"plot_output_ue{u}.png")
        fig_u.savefig(save_path_u, dpi=180)
        print(f"[INFO] UE{u} plot saved to: {save_path_u}")

    plt.show()

    # ---- Save averaged BLER/BER/MI curves to .mat file ----
    if bler_avg_curves is not None and bler_snrs is not None:
        def _a_bler(key):
            return np.asarray(bler_avg_curves.get(key, [np.nan] * len(bler_snrs)), dtype=float)

        def _a_ber(key):
            if ber_avg_curves is None:
                return np.full(len(bler_snrs), np.nan)
            src_len = len(ber_snrs) if ber_snrs is not None else len(bler_snrs)
            return np.asarray(ber_avg_curves.get(key, [np.nan] * src_len), dtype=float)

        def _a_mi(key):
            if mi_avg_curves is None:
                return np.full(len(bler_snrs), np.nan)
            src_len = len(mi_snrs) if mi_snrs is not None else len(bler_snrs)
            return np.asarray(mi_avg_curves.get(key, [np.nan] * src_len), dtype=float)

        # BLER arrays (pulled from BLER iteration)
        bler_escnn_arr   = _a_bler("ber_1")
        bler_escnn_2_arr = _a_bler("ber_2")
        bler_escnn_3_arr = _a_bler("ber_3")
        bler_lmmse_arr   = _a_bler("ber_lmmse")
        bler_sphere_arr  = _a_bler("ber_sphere")
        bler_deeprx_arr  = _a_bler("ber_deeprx")
        bler_deepsic_arr = _a_bler("ber_deepsic_1")
        bler_mhsa_arr    = _a_bler("ber_mhsa_1")
        bler_jointllr_arr= _a_bler("ber_jointllr_1")

        # Real BER arrays (pulled from BER iteration)
        ber_escnn_arr    = _a_ber("ber_1")
        ber_escnn_2_arr  = _a_ber("ber_2")
        ber_escnn_3_arr  = _a_ber("ber_3")
        ber_lmmse_arr    = _a_ber("ber_lmmse")
        ber_sphere_arr   = _a_ber("ber_sphere")
        ber_deeprx_arr   = _a_ber("ber_deeprx")
        ber_deepsic_arr  = _a_ber("ber_deepsic_1")
        ber_mhsa_arr     = _a_ber("ber_mhsa_1")
        ber_jointllr_arr = _a_ber("ber_jointllr_1")

        # MI arrays (pulled from MI iteration)
        mi_escnn_arr     = _a_mi("mi_1")
        mi_escnn_2_arr   = _a_mi("mi_2")
        mi_escnn_3_arr   = _a_mi("mi_3")
        mi_lmmse_arr     = _a_mi("mi_lmmse")
        mi_sphere_arr    = _a_mi("mi_sphere")
        mi_deeprx_arr    = _a_mi("mi_deeprx")
        mi_deepsic_arr   = _a_mi("mi_deepsic_1")
        mi_jointllr_arr  = _a_mi("mi_jointllr_1")

        # ECE arrays (pulled from ECE iteration; all-NaN when the run wrote no _ece.csv)
        def _a_ece(key):
            if ece_avg_curves is None:
                return np.full(len(bler_snrs), np.nan)
            return np.asarray(ece_avg_curves.get(key, [np.nan] * len(ece_snrs)), dtype=float)

        ece_escnn_arr    = _a_ece("ece_1")
        ece_escnn_2_arr  = _a_ece("ece_2")
        ece_escnn_3_arr  = _a_ece("ece_3")
        ece_lmmse_arr    = _a_ece("ece_lmmse")
        ece_sphere_arr   = _a_ece("ece_sphere")
        ece_deeprx_arr   = _a_ece("ece_deeprx")
        ece_deepsic_arr  = _a_ece("ece_deepsic_1")
        ece_jointllr_arr = _a_ece("ece_jointllr_1")

        snrs_arr = np.array(bler_snrs)
        ece_snrs_arr = np.array(ece_snrs) if ece_snrs is not None else snrs_arr
        ber_snrs_arr = np.array(ber_snrs) if ber_snrs is not None else snrs_arr
        mi_snrs_arr  = np.array(mi_snrs)  if mi_snrs  is not None else snrs_arr
        bler_target_mat = 0.1

        _aug_type_detected = detect_aug_type(title_source_file)
        aug_type = _aug_type_detected or "LMMSE"
        aug_match = _aug_type_detected is not None

        bler_no_aug_map = {
            "LMMSE":   bler_lmmse_arr,
            "SPHERE":  bler_sphere_arr,
            "DEEPRX":  bler_deeprx_arr,
            "DEEPSIC": bler_deepsic_arr,
        }
        if aug_type not in bler_no_aug_map:
            raise ValueError(
                f"plot_multiple_csvs: unknown aug_type {aug_type!r} for BLER no-aug; "
                f"supported: {sorted(bler_no_aug_map)}. Refusing to silently fall back."
            )
        bler_no_aug_arr = bler_no_aug_map[aug_type]

        mi_no_aug_map = {
            "LMMSE":   mi_lmmse_arr,
            "SPHERE":  mi_sphere_arr,
            "DEEPRX":  mi_deeprx_arr,
            "DEEPSIC": mi_deepsic_arr,
        }
        if aug_type not in mi_no_aug_map:
            raise ValueError(
                f"plot_multiple_csvs: unknown aug_type {aug_type!r} for MI no-aug; "
                f"supported: {sorted(mi_no_aug_map)}. Refusing to silently fall back."
            )
        mi_no_aug_arr = mi_no_aug_map[aug_type]

        ece_no_aug_arr = {
            "LMMSE":   ece_lmmse_arr,
            "SPHERE":  ece_sphere_arr,
            "DEEPRX":  ece_deeprx_arr,
            "DEEPSIC": ece_deepsic_arr,
        }[aug_type]   # aug_type already validated by the BLER/MI maps above

        def _snr_target(arr):
            return _safe_interp_x_to_y(arr.tolist(), snrs_arr.tolist(), bler_target_mat)

        mat_data = {
            "snrs":              snrs_arr,
            "ber_snrs":          ber_snrs_arr,
            "mi_snrs":           mi_snrs_arr,

            # Real BER curves
            "ber_escnn":         ber_escnn_arr,
            "ber_escnn_2":       ber_escnn_2_arr,
            "ber_escnn_3":       ber_escnn_3_arr,
            "ber_lmmse":         ber_lmmse_arr,
            "ber_sphere":        ber_sphere_arr,
            "ber_deeprx":        ber_deeprx_arr,
            "ber_deepsic":       ber_deepsic_arr,
            "ber_mhsa":          ber_mhsa_arr,
            "ber_jointllr":      ber_jointllr_arr,

            # BLER curves
            "bler_escnn":        bler_escnn_arr,
            "bler_escnn_2":      bler_escnn_2_arr,
            "bler_escnn_3":      bler_escnn_3_arr,
            "bler_lmmse":        bler_lmmse_arr,
            "bler_sphere":       bler_sphere_arr,
            "bler_deeprx":       bler_deeprx_arr,
            "bler_deepsic":      bler_deepsic_arr,
            "bler_mhsa":         bler_mhsa_arr,
            "bler_jointllr":     bler_jointllr_arr,
            "bler_aug":          bler_escnn_arr,
            "bler_aug_1":        bler_escnn_arr,
            "bler_aug_2":        bler_escnn_2_arr,
            "bler_aug_3":        bler_escnn_3_arr,
            "bler_no_aug":       bler_no_aug_arr,

            # MI curves
            "mi_escnn":          mi_escnn_arr,
            "mi_escnn_2":        mi_escnn_2_arr,
            "mi_escnn_3":        mi_escnn_3_arr,
            "mi_lmmse":          mi_lmmse_arr,
            "mi_sphere":         mi_sphere_arr,
            "mi_deeprx":         mi_deeprx_arr,
            "mi_deepsic":        mi_deepsic_arr,
            "mi_jointllr":       mi_jointllr_arr,
            "mi_aug":            mi_escnn_arr,
            "mi_aug_1":          mi_escnn_arr,
            "mi_aug_2":          mi_escnn_2_arr,
            "mi_aug_3":          mi_escnn_3_arr,
            "mi_no_aug":         mi_no_aug_arr,

            # ECE curves (on ece_snrs; all-NaN when no _ece.csv)
            "ece_snrs":          ece_snrs_arr,
            "ece_escnn":         ece_escnn_arr,
            "ece_escnn_2":       ece_escnn_2_arr,
            "ece_escnn_3":       ece_escnn_3_arr,
            "ece_lmmse":         ece_lmmse_arr,
            "ece_sphere":        ece_sphere_arr,
            "ece_deeprx":        ece_deeprx_arr,
            "ece_deepsic":       ece_deepsic_arr,
            "ece_jointllr":      ece_jointllr_arr,
            "ece_aug":           ece_escnn_arr,
            "ece_no_aug":        ece_no_aug_arr,

            # SNR targets (BLER @ 10%)
            "snr_target_aug":    _snr_target(bler_escnn_arr),
            "snr_target_aug_1":  _snr_target(bler_escnn_arr),
            "snr_target_aug_2":  _snr_target(bler_escnn_2_arr),
            "snr_target_aug_3":  _snr_target(bler_escnn_3_arr),
            "snr_target_no_aug": _snr_target(bler_no_aug_arr),
            "titletext":         build_cleaned_title_from_filename(os.path.basename(title_source_file)) if title_source_file else "",
        }
        if mat_extra:
            mat_data.update(mat_extra)

        mat_output_dir = mat_out_dir or os.path.join(CSV_DIR, "mat_files")
        os.makedirs(mat_output_dir, exist_ok=True)
        mat_basename = mat_name or (aug_type.lower() if aug_match else "results")
        mat_path = os.path.join(mat_output_dir, mat_basename + ".mat")
        savemat(mat_path, mat_data)
        print(f"[INFO] Mat file saved to: {mat_path}")


if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else None
    plot_all_iters = "plot_all_iters" in sys.argv[2:] if len(sys.argv) > 2 else False
    plot_csvs(pattern, plot_all_iters=plot_all_iters)
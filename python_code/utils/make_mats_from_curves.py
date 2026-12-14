"""
make_mats_from_curves.py - build one .mat per *curve* for master_plot_mi_bler_curves.m,
where each curve is (archive, detector, increase_prime_modulation) and different
curves may come from different archives (e.g. LMMSE and CBSD from fig9.gz,
fast CBSD from fi9f.gz).

Same pipeline as make_mats_from_archive.py (extraction, CSV name parsing and the
averaging in plot_multiple_csvs.plot_csvs are reused, not re-implemented). The
differences:
  - a curve selects one detector AND one ip value (_ip_<0|1>_ in the file name),
    so CBSD (ip=0) and RBSD (ip=1) from the same archive are separate curves
  - default (no --fill-missing): per curve, only SNRs that every seed has are
    kept, so every plotted point is an all-seed average (no interpolation).
    Dropped (seed, SNR) points are printed.
  - --fill-missing (opt-in): keep every SNR any seed has, and fill each seed's
    missing SNRs before averaging with plot_multiple_csvs' existing
    FILL_ALL_MISSING_PER_SEED (log10 for BER/BLER, linear for MI). Filled
    (seed, SNR) points are printed.
  - --trn N: use only runs with #TRN=N. Without it, a curve whose CSVs mix
    several #TRN values is refused (they would be treated as duplicate runs).
  - all curves must have the same seed set (refuses to compare curves that
    average different seeds)

Usage:
  python make_mats_from_curves.py <work_dir> <mat_out_dir>
         --curve <archive.gz> <DET> <ip> <mat_name> [--curve ...]
         [--seeds ...] [--trn N] [--fill-missing]
  DET in LMMSE / SPHERE / DEEPRX / DEEPSIC
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

REPO_UTILS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_UTILS)
from make_mats_from_archive import NAME_RE, DETECTORS, _long  # noqa: E402

IP_RE = re.compile(r"_ip_(\d+)_")
TRN_RE = re.compile(r"_#TRN=(\d+)_")


def _extract(archive, extract_dir):
    if os.path.isdir(extract_dir):
        shutil.rmtree(_long(extract_dir))
    os.makedirs(extract_dir)
    subprocess.run(["tar", "-xzf", archive, "-C", extract_dir], check=True)
    files = [os.path.basename(f) for f in glob.glob(os.path.join(extract_dir, "*.csv"))]
    print(f"[INFO] Extracted {len(files)} csv files from {archive}")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir")
    ap.add_argument("mat_out_dir")
    ap.add_argument("--curve", nargs=4, action="append", required=True,
                    metavar=("ARCHIVE", "DET", "IP", "MAT_NAME"))
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="use only these seeds (e.g. a per-seed plot); default: all seeds in the archives")
    ap.add_argument("--trn", type=int, default=None,
                    help="use only runs with #TRN=<this>; default: all, but a curve mixing #TRN values is refused")
    ap.add_argument("--fill-missing", action="store_true",
                    help="fill each seed's missing SNRs (FILL_ALL_MISSING_PER_SEED) instead of dropping them")
    args = ap.parse_args()

    # ---- 1. extract each archive once ----
    extracted = {}   # archive -> (dir, files)
    for archive, det, ip, mat_name in args.curve:
        if det not in DETECTORS:
            raise RuntimeError(f"Unknown detector {det}; expected one of {list(DETECTORS)}")
        if archive not in extracted:
            stem = os.path.splitext(os.path.basename(archive))[0]
            d = os.path.join(args.work_dir, "csv_" + stem)
            extracted[archive] = (d, _extract(archive, d))

    # ---- 2. per curve: select det+ip, check seeds, keep SNRs every seed has ----
    plans = []
    ref_seeds = None
    cfos = set()
    for archive, det, ip, mat_name in args.curve:
        src_dir, files = extracted[archive]
        sel = []
        trns = set()
        table = {}   # seed -> kind -> set(snr)
        for f in files:
            m = NAME_RE.search(f)
            if not m:
                raise RuntimeError(f"Unparsed file name: {f}")
            mi = IP_RE.search(f)
            if m.group(1) != det or mi is None or mi.group(1) != ip:
                continue
            seed, snr, kind = int(m.group(2)), int(m.group(3)), (m.group(4) or "_ber")
            if args.seeds is not None and seed not in args.seeds:
                continue
            mt = TRN_RE.search(f)
            trn = int(mt.group(1)) if mt else None
            if args.trn is not None and trn != args.trn:
                continue
            trns.add(trn)
            table.setdefault(seed, {}).setdefault(kind, set()).add(snr)
            sel.append((f, seed, snr))
            c = re.search(r"_cfo=([\d.]+)_", f)
            if c:
                cfos.add(float(c.group(1)))
        if not sel:
            raise RuntimeError(f"{mat_name}: no CSVs for det={det} ip={ip} in {archive}"
                               + ("" if args.trn is None else f" with #TRN={args.trn}"))
        if len(trns) > 1:
            raise RuntimeError(f"{mat_name}: CSVs mix #TRN values {sorted(trns, key=str)} - pass --trn to pick one")

        seeds = sorted(table)
        if ref_seeds is None:
            ref_seeds = seeds
        elif seeds != ref_seeds:
            raise RuntimeError(f"{mat_name}: seeds {seeds} differ from {ref_seeds} - "
                               f"refusing to compare curves averaged over different seed sets")

        all_snrs = sorted({s for by_kind in table.values() for v in by_kind.values() for s in v})
        common = set(all_snrs)
        for seed, by_kind in table.items():
            for kind in ("_ber", "_bler", "_mi"):
                common &= by_kind.get(kind, set())
        for seed, by_kind in sorted(table.items()):
            have = set.intersection(*[by_kind.get(k, set()) for k in ("_ber", "_bler", "_mi")])
            missing = sorted(set(all_snrs) - have)
            if missing and args.fill_missing:
                print(f"[FILL] {mat_name} ({det} ip={ip}): seed {seed} lacks SNR {missing} "
                      f"-> filled for this seed before averaging")
            elif missing:
                print(f"[DROP] {mat_name} ({det} ip={ip}): seed {seed} lacks SNR {missing} "
                      f"-> those SNRs are dropped from this curve for all seeds")
        common = sorted(all_snrs if args.fill_missing else common)
        print(f"[INFO] {mat_name} ({det} ip={ip}, {os.path.basename(archive)}): seeds {seeds}, "
              f"{len(common)} SNRs {common[0]}..{common[-1]}"
              + ("" if len(common) == common[-1] - common[0] + 1 else
                 f" (missing {sorted(set(range(common[0], common[-1] + 1)) - set(common))})"))

        # duplicate runs for the same (seed, SNR): plot_csvs keeps the first in sorted order
        dup = {}
        for f, seed, snr in sorted(sel):
            if not NAME_RE.search(f).group(4):
                dup.setdefault((seed, snr), []).append(f[:13])
        for (seed, snr), stamps in dup.items():
            if len(stamps) > 1:
                print(f"[WARN] {mat_name} seed {seed} SNR {snr}: {len(stamps)} runs {stamps} -> using {stamps[0]}")

        # fill only curves that have gaps: the fill also zero-locks a seed's tail after its
        # first observed 0, which would alter measured points of a complete curve
        has_gaps = any(set(all_snrs) - set.intersection(*[bk.get(k, set()) for k in ("_ber", "_bler", "_mi")])
                       for bk in table.values())
        plans.append((det, mat_name, src_dir, [f for f, seed, snr in sel if snr in common],
                      args.fill_missing and has_gaps))

    if len(cfos) > 1:
        raise RuntimeError(f"Curves mix several CFO values {sorted(cfos)} - one figure needs one CFO")

    # ---- 3. per-curve CSV dir with the kept files, then reuse plot_csvs ----
    import plot_multiple_csvs as pmc
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None          # plot_csvs calls plt.show() before savemat
    grid0, fill0 = pmc.USE_FULL_INTEGER_SNR_GRID, pmc.FILL_ALL_MISSING_PER_SEED
    os.makedirs(args.mat_out_dir, exist_ok=True)
    for det, mat_name, src_dir, keep, fill in plans:
        # existing per-seed fill in plot_multiple_csvs; it needs the integer SNR grid
        # (the module ties the two flags at import time, so set both per curve here)
        pmc.FILL_ALL_MISSING_PER_SEED = fill or fill0
        pmc.USE_FULL_INTEGER_SNR_GRID = fill or grid0
        cdir = os.path.join(args.work_dir, "csv_curve_" + mat_name)
        if os.path.isdir(cdir):
            shutil.rmtree(_long(cdir))
        os.makedirs(cdir)
        for f in keep:
            shutil.copyfile(_long(os.path.join(src_dir, f)), _long(os.path.join(cdir, f)))
        pmc.CSV_DIR = cdir
        pmc.plot_csvs(f"*_a{det}_*.csv", mat_out_dir=args.mat_out_dir, mat_name=mat_name, seed_list=ref_seeds)
        plt.close("all")


if __name__ == "__main__":
    main()

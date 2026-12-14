"""Epoch extraction and band-power features for ds004504 (AHEPA EEG).

What the raw data already is (verified from sub-001's eeg.json, 2026-12-10):
    19 EEG channels, 500 Hz, 599.8 s per subject, reference A1-A2,
    SoftwareFilters: 0.4-50 Hz (i.e. ALREADY bandpass filtered), 50 Hz line,
    no EOG / ECG / EMG channels.

Consequences that shape this pipeline:
    * "full preprocessing from scratch" is not available — the data arrives
      filtered and re-referenced. Do not claim otherwise in the writeup.
    * no artifact channels => ICA rejection is not possible; either accept the
      artifacts or use ASR/autoreject and say so.
    * band power in 1-45 Hz is unaffected by the existing 0.4-50 Hz filter, so
      the leakage measurement below is untouched by this limitation.

Epoching follows the dataset paper: 4 s windows, 50% overlap. One row = one
epoch. Labels live at the SUBJECT level (that is the whole point of the project).

Caching
-------
One feature table per subject is written to `data/cache/<sub>.csv` and reused on
later runs. An 88-subject run interrupted at subject 80 therefore loses nothing,
and the raw data is never re-read for subjects already cached. `--force`
recomputes everything; deleting data/cache is always safe.

Usage
    python src/features.py                  # all downloaded subjects
    python src/features.py --jobs 8         # desktop: parallel, one process per core
    python src/features.py --limit 4        # smoke test
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DEFAULT_CACHE = ROOT / "data" / "cache"

EPOCH_S = 4.0
OVERLAP_S = 2.0
FMIN, FMAX = 1.0, 45.0
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}
GROUP_NAMES = {"A": "AD", "F": "FTD", "C": "CN"}
mne.set_log_level("ERROR")


def n_ch_cols(df: pd.DataFrame) -> int:
    return len([c for c in df.columns if c.startswith(("rel_", "log_"))])


def load_labels() -> pd.DataFrame:
    pt = RAW / "participants.tsv"
    if not pt.exists():
        raise SystemExit(f"missing {pt} — run `python src/download.py --all` first")
    df = pd.read_csv(pt, sep="\t")
    df["label"] = df["Group"].map(GROUP_NAMES)
    return df.set_index("participant_id")


def subject_features(path: Path) -> pd.DataFrame:
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    raw.pick("eeg")
    sfreq = raw.info["sfreq"]
    n_ch = len(raw.ch_names)

    epochs = mne.make_fixed_length_epochs(
        raw, duration=EPOCH_S, overlap=OVERLAP_S, preload=True, verbose="ERROR"
    )
    psd = epochs.compute_psd(
        method="welch",
        fmin=FMIN,
        fmax=FMAX,
        n_fft=int(EPOCH_S * sfreq),
        n_overlap=int(OVERLAP_S * sfreq),
        verbose="ERROR",
    )
    freqs = psd.freqs
    # MNE reads the .set in SI units (FIFF_UNIT_V), so these are V^2/Hz, not uV^2/Hz.
    # It only shifts the log features by a constant, which standardization removes.
    power = psd.get_data()  # (n_epochs, n_channels, n_freqs), V^2/Hz
    # Mean PSD over all 177 analysed bins (1-45 Hz), not the integral. That choice is
    # what makes rel_ a ratio of means below instead of a fraction of total power.
    total = power.mean(axis=2)  # mean over the analysed band, per channel

    masks = {}
    for band, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            raise SystemExit(f"band {band} empty at freq resolution {freqs[1] - freqs[0]:.3f} Hz")
        masks[band] = m

    # Wide layout: one row per epoch, one column per (band, channel). Channel
    # identity is kept as a feature because the spatial distribution of slowing
    # is the physiological signal in dementia EEG — a long-format table that
    # stacks channels as rows would throw that away.
    cols: dict[str, np.ndarray] = {}
    for ch_i, ch in enumerate(epochs.ch_names):
        for band, m in masks.items():
            abs_p = power[:, ch_i, :][:, m].mean(axis=1)
            # Band power over the spectrum-average power: mean over the band's bins
            # divided by the mean over all bins. Scale-free, so impedance differences
            # between subjects cancel. NOT a proportion: the bands have different bin
            # counts (12 to 68 of the 177), so the five values sum to ~13.6, not to 1.
            # The true proportion is this value times n_bins_in_band / 177.
            # Nothing downstream depends on which convention is used: every protocol
            # and every task consumes the same features, and the warp is a fixed
            # positive factor per band and channel.
            cols[f"rel_{band}_{ch}"] = abs_p / total[:, ch_i]
            cols[f"log_{band}_{ch}"] = np.log10(abs_p + 1e-12)

    df = pd.DataFrame(cols)
    df.insert(0, "epoch", np.arange(power.shape[0]))
    return df


def cached_path(sub: str, cache_dir: Path) -> Path:
    return cache_dir / f"{sub}.csv"


def load_or_extract(path_str: str, force: bool, cache_dir: str) -> tuple[str, pd.DataFrame, bool]:
    """Return (subject, features, was_cached).

    The cache directory is passed explicitly: Python 3.14 starts worker processes
    with forkserver, so module globals set in the parent are NOT inherited.
    """
    path = Path(path_str)
    sub = path.parent.name
    cache = Path(cache_dir)
    cp = cached_path(sub, cache)
    if cp.exists() and not force:
        return sub, pd.read_csv(cp), True
    df = subject_features(path)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".csv.part")
    df.to_csv(tmp, index=False)
    tmp.replace(cp)  # a killed run never leaves a half-written cache file
    return sub, df, False


def main() -> int:
    ap = argparse.ArgumentParser(description="build epoch-level band-power features")
    ap.add_argument("--limit", type=int, default=None, help="only the first N subjects")
    ap.add_argument("--out", default=str(ROOT / "data" / "features.csv"))
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="per-subject cached feature tables")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                    help="worker processes (default: all cores)")
    ap.add_argument("--force", action="store_true", help="ignore and rewrite the cache")
    args = ap.parse_args()

    labels = load_labels()
    paths = sorted(RAW.glob("sub-*/**/*_task-eyesclosed_eeg.set"))
    if not paths:
        raise SystemExit("no .set files — run `python src/download.py --all` first")
    if args.limit:
        paths = paths[: args.limit]
    known = [p for p in paths if p.parent.name in labels.index]
    for p in set(paths) - set(known):
        print(f"skip {p.parent.name}: not in participants.tsv", file=sys.stderr)

    t0 = time.time()
    frames = []
    if args.jobs > 1 and len(known) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            it = pool.map(load_or_extract, [str(p) for p in known], [args.force] * len(known),
                          [args.cache] * len(known))
            for i, (sub, df, was_cached) in enumerate(it, 1):
                frames.append((sub, df))
                tag = "cached" if was_cached else f"{len(df)} epochs"
                print(f"[{i}/{len(known)}] {sub} {tag}  ({time.time() - t0:.0f}s)", flush=True)
    else:
        for i, p in enumerate(known, 1):
            sub, df, was_cached = load_or_extract(str(p), args.force, args.cache)
            frames.append((sub, df))
            tag = "cached" if was_cached else f"{len(df)} epochs"
            print(f"[{i}/{len(known)}] {sub} {tag}  ({time.time() - t0:.0f}s)", flush=True)

    # Sorted by subject so the output file is byte-identical regardless of
    # --jobs or cache state. Everything downstream assumes stable row order.
    frames.sort(key=lambda kv: kv[0])
    out_frames = []
    for sub, df in frames:
        df = df.copy()
        df.insert(0, "subject", sub)
        df["label"] = labels.at[sub, "label"]
        out_frames.append(df)
    all_df = pd.concat(out_frames, ignore_index=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out, index=False)
    print(f"\nwrote {out} — {len(all_df):,} rows, {all_df['subject'].nunique()} subjects, "
          f"{n_ch_cols(all_df)} features, {out.stat().st_size / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f}s")
    print(all_df["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

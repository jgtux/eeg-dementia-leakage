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

Usage
    python src/features.py                  # all downloaded subjects
    python src/features.py --limit 4        # smoke test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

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
    power = psd.get_data()  # (n_epochs, n_channels, n_freqs), uV^2/Hz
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
            # relative power: band / total analysed band. Scale-free, so it
            # survives impedance differences between subjects.
            cols[f"rel_{band}_{ch}"] = abs_p / total[:, ch_i]
            cols[f"log_{band}_{ch}"] = np.log10(abs_p + 1e-12)

    df = pd.DataFrame(cols)
    df.insert(0, "epoch", np.arange(power.shape[0]))
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description="build epoch-level band-power features")
    ap.add_argument("--limit", type=int, default=None, help="only the first N subjects")
    ap.add_argument("--out", default=str(ROOT / "data" / "features.csv"))
    args = ap.parse_args()

    labels = load_labels()
    paths = sorted(RAW.glob("sub-*/**/*_task-eyesclosed_eeg.set"))
    if not paths:
        raise SystemExit("no .set files — run `python src/download.py --all` first")
    if args.limit:
        paths = paths[: args.limit]

    frames = []
    for i, path in enumerate(paths, 1):
        sub = path.parent.name
        if sub not in labels.index:
            print(f"skip {sub}: not in participants.tsv", file=sys.stderr)
            continue
        df = subject_features(path)
        df.insert(0, "subject", sub)
        df["label"] = labels.at[sub, "label"]
        frames.append(df)
        print(f"[{i}/{len(paths)}] {sub} {len(df)} epochs x {n_ch_cols(df)} feature cols")

    all_df = pd.concat(frames, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(out, index=False)
    print(f"\nwrote {out} — {len(all_df):,} rows, {all_df['subject'].nunique()} subjects, {out.stat().st_size / 1e6:.1f} MB")
    print(all_df["label"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

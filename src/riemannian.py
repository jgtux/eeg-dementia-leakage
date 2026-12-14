"""Riemannian tangent space on the same 88 subjects, same splits, same scoring.

The 190 band-power features are per channel and per band: they keep how much power each
electrode has in each frequency range and throw away the phase relation between channels.
A covariance matrix keeps it. Every epoch becomes a 19 x 19 channel covariance, that matrix
is mapped to the tangent space at the Riemannian (geometry-aware, not arithmetic) mean of
the training epochs, and the tangent vector is flattened to 19 * 20 / 2 = 190 numbers. The
same count as the band-power set, from a completely different representation.

Fold hygiene is the whole point of this repo, so the reference mean is estimated on the
training rows of each fold only. Fitting the tangent space once on all epochs would be an
unsupervised leak: every test epoch would contribute to the point it is described relative
to, and the honest number would move for reasons that have nothing to do with the label.

Two stages:

  covariances  one OAS-shrunk covariance per epoch, cached per subject in data/cov/, the same
               cache idea as features.py. Reading 2.83 GB of raw EEG is the slow half and it
               does not depend on the split, the model or the label.
  evaluation   the three protocols from baseline.py, the same subject-level aggregation
               (mean of the epoch probabilities, then argmax), the same metrics.

Usage
    .venv/bin/python src/riemannian.py                     # build cache if needed, then run
    .venv/bin/python src/riemannian.py --limit-subjects 9   # smoke test
    .venv/bin/python src/riemannian.py --cov-only          # just the cache
    .venv/bin/python src/riemannian.py --force             # rebuild covariances
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib.parallel import parallel_config
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

import mne  # noqa: E402
from pyriemann.estimation import Covariances  # noqa: E402
from pyriemann.tangentspace import TangentSpace  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features.csv"
RAW = ROOT / "data" / "raw"
COV_DIR = ROOT / "data" / "cov"
OUT = ROOT / "outputs"
SEED = 42
CLASSES = ["AD", "FTD", "CN"]
CODES = np.arange(len(CLASSES))

# Same epoching as features.py. The rows have to line up with data/features.csv or the
# labels would be attached to the wrong epoch, so the counts are asserted at load time.
EPOCH_S, OVERLAP_S = 4.0, 2.0
mne.set_log_level("ERROR")

SPLITTERS = {
    "naive_epoch": lambda: StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    "group_5fold": lambda: StratifiedGroupKFold(n_splits=5),
    "loso": lambda: LeaveOneGroupOut(),
}


# --------------------------------------------------------------------------------------
# stage 1: one covariance per epoch


def subject_covariances(path: Path) -> np.ndarray:
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    raw.pick("eeg")
    epochs = mne.make_fixed_length_epochs(raw, duration=EPOCH_S, overlap=OVERLAP_S,
                                          preload=True, verbose="ERROR")
    X = epochs.get_data()  # (n_epochs, 19, n_times)
    # 2000 samples for 19 channels is well over-determined, so shrinkage is mild, but OAS is
    # the right default on EEG covariance and it keeps the matrices invertible for any epoch
    # with a flat channel.
    covs = Covariances(estimator="oas").fit_transform(X)
    return covs.astype(np.float32)


def build_cache(subjects: list[str], force: bool) -> None:
    COV_DIR.mkdir(parents=True, exist_ok=True)
    for i, sub in enumerate(subjects, 1):
        slot = COV_DIR / f"{sub}.npy"
        if slot.exists() and not force:
            continue
        path = next(RAW.glob(f"{sub}/*_task-eyesclosed_eeg.set"))
        t0 = time.time()
        covs = subject_covariances(path)
        np.save(slot, covs)
        print(f"[{i}/{len(subjects)}] {sub} {covs.shape[0]} epochs "
              f"({time.time() - t0:.1f}s)", flush=True)


def load(features: Path, limit: int | None, jobs: int):
    df = pd.read_csv(features, usecols=["subject", "epoch", "label"])
    label_col = "label" if "label" in df.columns else "group"
    if limit:
        per_class = max(1, limit // len(CLASSES))
        by_class = df.groupby(label_col)["subject"].unique()
        keep = [s for c in CLASSES if c in by_class.index for s in sorted(by_class[c])[:per_class]]
        df = df[df["subject"].isin(keep)].reset_index(drop=True)
        print(f"smoke test: {len(keep)} subjects, numbers below are NOT the study's")
    subjects = sorted(df["subject"].unique())
    build_cache(subjects, force=False)
    parts = []
    for sub in subjects:
        c = np.load(COV_DIR / f"{sub}.npy")
        n_expected = int((df["subject"] == sub).sum())
        if c.shape[0] != n_expected:
            raise SystemExit(f"{sub}: {c.shape[0]} covariances against {n_expected} rows in "
                             f"features.csv; epoching drifted, delete data/cov/{sub}.npy")
        parts.append(c)
        # epoch order inside a subject is 0..n-1 in both files, subjects sorted in both
    C = np.concatenate(parts, axis=0)
    y = np.array([CLASSES.index(v) for v in df[label_col]], dtype=int)
    groups = df["subject"].to_numpy()
    return C, y, groups


# --------------------------------------------------------------------------------------
# stage 2: fold-aware tangent space plus the baseline classifier


def _fit_fold(C, y, tr, te, inner_jobs):
    # Fold workers do not always inherit the parent's warning filters.
    warnings.filterwarnings("ignore", message=r".*'C' was deprecated.*", category=FutureWarning)
    # The tangent space is fitted on the training rows of this fold and nothing else.
    ts = TangentSpace(metric="riemann")
    ts.fit(C[tr])
    train = ts.transform(C[tr])
    test = ts.transform(C[te])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced",
                           random_state=SEED),
    )
    model.fit(train, y[tr])
    return te, model.predict_proba(test)


def oof_proba(C, y, groups, splitter, jobs: int):
    proba = np.full((len(y), len(CLASSES)), np.nan)
    splits = list(splitter.split(np.zeros((len(y), 1)), y, groups))
    inner_jobs = 1 if jobs > 1 else -1
    if jobs > 1 and len(splits) > 1:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            out = Parallel(n_jobs=min(jobs, len(splits)))(
                delayed(_fit_fold)(C, y, tr, te, inner_jobs) for tr, te in splits)
    else:
        out = [_fit_fold(C, y, tr, te, inner_jobs) for tr, te in splits]
    for te, p in out:
        proba[te] = p
    if np.isnan(proba).any():
        raise SystemExit("some epochs got no out-of-fold prediction")
    return proba


def subject_table(proba, y, groups) -> pd.DataFrame:
    frame = pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES])
    frame["subject"] = groups
    per_sub = frame.groupby("subject", sort=True).mean()
    true = pd.Series(y, index=groups).groupby(level=0, sort=True).first()
    out = pd.DataFrame({"subject": per_sub.index.to_numpy(), "y": true.to_numpy(),
                        "pred": per_sub[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(axis=1)})
    out["correct"] = out["y"] == out["pred"]
    return out.reset_index(drop=True)


def bootstrap_balanced_ci(correct: np.ndarray, y_sub: np.ndarray, n_boot: int = 2000) -> list:
    """Within-class percentile bootstrap, the same fix as baseline.py (D18)."""
    rng = np.random.default_rng(0)
    by_class = [np.flatnonzero(y_sub == c) for c in np.unique(y_sub)]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = np.mean([correct[idx[rng.integers(0, len(idx), len(idx))]].mean()
                            for idx in by_class])
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def score(sub: pd.DataFrame) -> dict:
    recalls = recall_score(sub["y"], sub["pred"], labels=CODES, average=None, zero_division=0)
    return {
        "subject_balanced_acc": round(float(balanced_accuracy_score(sub["y"], sub["pred"])), 4),
        "subject_accuracy": round(float(accuracy_score(sub["y"], sub["pred"])), 4),
        "subject_balanced_acc_ci95": bootstrap_balanced_ci(
            sub["correct"].to_numpy(float), sub["y"].to_numpy()),
        **{f"recall_{c}": round(float(r), 4) for c, r in zip(CLASSES, recalls)},
        "n_subjects": int(len(sub)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Riemannian tangent space on ds004504")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--limit-subjects", type=int, default=None)
    ap.add_argument("--cov-only", action="store_true", help="build the cache and stop")
    ap.add_argument("--force", action="store_true", help="rebuild the covariance cache")
    args = ap.parse_args()

    t0 = time.time()
    C, y, groups = load(Path(args.features), args.limit_subjects, args.jobs)
    print(f"{len(y):,} epochs, {C.shape[1]} channels, {len(set(groups))} subjects, "
          f"tangent dim {C.shape[1] * (C.shape[1] + 1) // 2} "
          f"(covariances ready in {time.time() - t0:.0f}s)")
    if args.cov_only:
        return 0

    results, subject_rows = [], []
    for name, factory in SPLITTERS.items():
        t1 = time.time()
        proba = oof_proba(C, y, groups, factory(), args.jobs)
        sub = subject_table(proba, y, groups)
        sub.insert(0, "protocol", name)
        sub.insert(0, "model", "riemann_ts")
        subject_rows.append(sub)
        r = {"protocol": name, "seconds": round(time.time() - t1, 1), **score(sub)}
        results.append(r)
        print(f"  {name:12s} subject bal.acc {r['subject_balanced_acc']:.4f} "
              f"CI {r['subject_balanced_acc_ci95']} ({r['seconds']:.0f}s)", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_smoke{args.limit_subjects}" if args.limit_subjects else ""
    pd.DataFrame(results).to_csv(out / f"riemannian_3class{suffix}.csv", index=False)
    pd.concat(subject_rows, ignore_index=True).to_csv(
        out / f"riemannian_subject_scores{suffix}.csv", index=False)
    payload = {"task": "3class", "representation": "riemannian tangent space, OAS covariance",
               "classes": CLASSES, "seed": SEED, "n_epochs": int(len(y)),
               "n_subjects": int(len(set(groups))), "n_channels": int(C.shape[1]),
               "results": results}
    (out / f"riemannian_3class{suffix}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {out / f'riemannian_3class{suffix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

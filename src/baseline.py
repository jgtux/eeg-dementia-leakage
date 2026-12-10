"""How much of the reported accuracy on ds004504 survives a subject-respecting split?

Three protocols on the same features and the same estimator:

    naive_epoch   StratifiedKFold over epochs, subjects ignored  <- the leak
    group_5fold   StratifiedGroupKFold, group = subject          <- honest, cheap
    loso          LeaveOneGroupOut, group = subject              <- dataset-paper protocol

Metrics are computed on the POOLED out-of-fold predictions, not averaged per
fold. That matters for LOSO: each fold's test set is a single subject with a
single label, so a per-fold AUROC is undefined and a per-fold balanced accuracy
is a coin flip. Pooling is the only defensible way to score it.

Reported per protocol:
    epoch_balanced_acc / epoch_auc_macro   pooled epoch-level
    subject_balanced_acc                   one prediction per subject (mean of
                                           its epoch probabilities) + bootstrap CI

Why this is the finding, not a leaderboard entry: the dataset's own paper reports
71-77% (AD vs CN) under leave-one-subject-out, while later deep models on the same
88 subjects report up to ~96%. The naive_epoch vs loso gap measures how much of
that published spread is validation methodology rather than modelling.

Usage
    python src/baseline.py --task 3class
    python src/baseline.py --task ad-cn     # drop FTD
    python src/baseline.py --task ftd-cn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features.csv"
OUT = ROOT / "outputs"
N_BOOT = 2000


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("rel_", "log_"))]


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
    )


def _auc(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def _bootstrap_ci(values: np.ndarray, seed: int = 0) -> list[float]:
    """Percentile bootstrap over independent units (subjects or folds)."""
    rng = np.random.default_rng(seed)
    boots = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def run_protocol(
    name: str, df: pd.DataFrame, X: np.ndarray, y: np.ndarray, groups: np.ndarray, splitter
) -> dict:
    classes = np.unique(y)
    oof = np.full((len(y), len(classes)), np.nan)
    fold_acc: list[float] = []

    for tr, te in splitter.split(X, y, groups):
        model = make_model().fit(X[tr], y[tr])
        p = model.predict_proba(X[te])
        aligned = np.zeros((len(te), len(classes)))
        for j, c in enumerate(model.classes_):
            aligned[:, np.flatnonzero(classes == c)[0]] = p[:, j]
        oof[te] = aligned
        if len(np.unique(y[te])) > 1:  # single-subject folds have no meaningful acc
            fold_acc.append(balanced_accuracy_score(y[te], classes[np.argmax(aligned, axis=1)]))

    scored = ~np.isnan(oof).any(axis=1)
    y_s, oof_s, g_s = y[scored], oof[scored], groups[scored]
    pred_epoch = classes[np.argmax(oof_s, axis=1)]

    # Subject level: average the epoch probabilities within each subject.
    per_sub = pd.DataFrame(oof_s, columns=classes).groupby(g_s, sort=True).mean()
    true_sub = pd.Series(y_s, index=g_s).groupby(level=0, sort=True).first()
    pred_sub = per_sub.idxmax(axis=1)
    correct = (pred_sub.values == true_sub.loc[pred_sub.index].values).astype(float)

    # Per-subject balanced accuracy: average of per-class recall over subjects.
    recalls = [
        correct[true_sub.loc[pred_sub.index].values == c].mean() for c in classes
        if (true_sub.loc[pred_sub.index].values == c).any()
    ]

    return {
        "protocol": name,
        "n_folds": int(splitter.get_n_splits(groups=groups)),
        "n_folds_scorable": len(fold_acc),
        "epoch_balanced_acc": round(float(balanced_accuracy_score(y_s, pred_epoch)), 4),
        "epoch_auc_macro": round(_auc(y_s, oof_s, classes), 4),
        "epoch_balanced_acc_ci95": _bootstrap_ci(np.array(fold_acc)) if len(fold_acc) > 1 else [None, None],
        "subject_balanced_acc": round(float(np.mean(recalls)), 4),
        "subject_accuracy": round(float(correct.mean()), 4),
        "subject_balanced_acc_ci95": _bootstrap_ci(correct),
        "n_subjects": int(len(correct)),
        "n_epochs": int(scored.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="leakage protocols on ds004504")
    ap.add_argument("--task", choices=["3class", "ad-cn", "ftd-cn"], default="3class")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    df = pd.read_csv(args.features)
    if args.task == "ad-cn":
        df = df[df["label"].isin(["AD", "CN"])]
    elif args.task == "ftd-cn":
        df = df[df["label"].isin(["FTD", "CN"])]
    df = df.dropna(subset=["label"]).reset_index(drop=True)

    cols = feature_cols(df)
    X = df[cols].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy()
    groups = df["subject"].to_numpy()

    print(f"task={args.task}  rows={len(df):,}  subjects={df['subject'].nunique()}  features={len(cols)}")
    print(df.groupby("label")["subject"].nunique().to_string(), "\n")

    splitters = {
        "naive_epoch": StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
        "group_5fold": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0),
        "loso": LeaveOneGroupOut(),
    }
    results = [run_protocol(n, df, X, y, groups, sp) for n, sp in splitters.items()]

    table = pd.DataFrame(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"protocols_{args.task}.csv", index=False)
    (out / f"protocols_{args.task}.json").write_text(
        json.dumps(
            {"task": args.task, "rows": int(len(df)), "n_features": len(cols),
             "feature_names": cols, "results": results},
            indent=2,
        )
    )

    show = table[[
        "protocol", "n_folds", "epoch_balanced_acc", "epoch_auc_macro",
        "subject_balanced_acc", "subject_balanced_acc_ci95", "n_subjects",
    ]]
    print(show.to_string(index=False))

    t = table.set_index("protocol")
    print(
        f"\nleak (naive_epoch minus loso, subject-level balanced acc): "
        f"{t.loc['naive_epoch', 'subject_balanced_acc'] - t.loc['loso', 'subject_balanced_acc']:+.3f}"
    )
    print(
        f"leak (naive_epoch minus loso, epoch-level balanced acc):   "
        f"{t.loc['naive_epoch', 'epoch_balanced_acc'] - t.loc['loso', 'epoch_balanced_acc']:+.3f}"
    )
    print(f"wrote {out / f'protocols_{args.task}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

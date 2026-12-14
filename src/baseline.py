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
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from joblib.parallel import parallel_config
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
    # C is left at its default (1.0). Spelling it out explicitly is equivalent but
    # triggers a FutureWarning on scikit-learn 1.10, where C is deprecated in favour
    # of alpha (alpha = 1/C). The default keeps this file runnable on 1.4 through 1.10.
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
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


def _bootstrap_balanced_ci(correct: np.ndarray, y_sub: np.ndarray, seed: int = 0) -> list[float]:
    """Percentile bootstrap for balanced accuracy, resampling WITHIN each class.

    Resampling the pooled per-subject correctness (what the old code did) gives an
    interval for plain accuracy, not for balanced accuracy: with 36 AD / 23 FTD /
    29 CN the majority class dominates the resample, so the interval can sit
    entirely above a balanced accuracy that is dominated by the worst class.
    """
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y_sub == c) for c in np.unique(y_sub)]
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        boots[b] = np.mean([
            correct[idx[rng.integers(0, len(idx), len(idx))]].mean() for idx in by_class
        ])
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def _fit_fold(X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, classes: np.ndarray):
    """Train on `tr`, predict `te`. Module-level so loky can pickle it."""
    model = make_model().fit(X[tr], y[tr])
    p = model.predict_proba(X[te])
    aligned = np.zeros((len(te), len(classes)))
    for j, c in enumerate(model.classes_):
        aligned[:, np.flatnonzero(classes == c)[0]] = p[:, j]
    # Single-subject folds have a single label: balanced acc there is a coin flip.
    acc = None
    if len(np.unique(y[te])) > 1:
        acc = balanced_accuracy_score(y[te], classes[np.argmax(aligned, axis=1)])
    return te, aligned, acc


def run_protocol(
    name: str, df: pd.DataFrame, X: np.ndarray, y: np.ndarray, groups: np.ndarray, splitter,
    fold_jobs: int = 1,
) -> tuple[dict, pd.DataFrame]:
    """Score one split protocol.

    Returns the aggregate metrics dict (what the JSON holds) and a per-subject table
    (what `outputs/subject_scores_<task>.csv` holds), one row per subject, so the
    aggregate and the figure drawn from it cannot be computed from different runs.
    """
    classes = np.unique(y)
    oof = np.full((len(y), len(classes)), np.nan)
    fold_acc: list[float] = []
    t0 = time.time()

    splits = list(splitter.split(X, y, groups))
    if fold_jobs > 1 and len(splits) > 1:
        # Folds are independent, so this changes nothing about the result — only
        # wall time. One BLAS thread per worker: n_jobs processes already fill
        # the cores, and a multithreaded lbfgs per fold would only fight itself.
        with parallel_config(backend="loky", inner_max_num_threads=1):
            outputs = Parallel(n_jobs=min(fold_jobs, len(splits)))(
                delayed(_fit_fold)(X, y, tr, te, classes) for tr, te in splits
            )
    else:
        outputs = [_fit_fold(X, y, tr, te, classes) for tr, te in splits]

    for te, aligned, acc in outputs:
        oof[te] = aligned
        if acc is not None:
            fold_acc.append(acc)

    scored = ~np.isnan(oof).any(axis=1)
    y_s, oof_s, g_s = y[scored], oof[scored], groups[scored]
    pred_epoch = classes[np.argmax(oof_s, axis=1)]

    # Subject level: average the epoch probabilities within each subject.
    per_sub = pd.DataFrame(oof_s, columns=classes).groupby(g_s, sort=True).mean()
    true_sub = pd.Series(y_s, index=g_s).groupby(level=0, sort=True).first()
    pred_sub = per_sub.idxmax(axis=1)
    y_sub = true_sub.loc[pred_sub.index].values
    correct = (pred_sub.values == y_sub).astype(float)

    # Per-subject balanced accuracy: average of per-class recall over subjects.
    recalls = [
        correct[y_sub == c].mean() for c in classes if (y_sub == c).any()
    ]

    # One row per subject: the pooled probability, its argmax, and how many epochs
    # it was averaged over. Written to CSV beside the aggregate JSON so a single
    # subject's contribution (and the spread behind the point estimate) is
    # inspectable without re-running anything. This is what the per-subject figure
    # is drawn from — the aggregate table alone cannot support that plot.
    n_epochs_sub = pd.Series(1, index=g_s).groupby(level=0, sort=True).sum()
    subject_rows = pd.DataFrame(per_sub, columns=classes)
    subject_rows.columns = [f"p_{c}" for c in classes]
    subject_rows.insert(0, "subject", pred_sub.index.to_numpy())
    subject_rows.insert(1, "label", y_sub)
    subject_rows.insert(2, "pred", pred_sub.to_numpy())
    subject_rows.insert(3, "n_epochs", n_epochs_sub.loc[pred_sub.index].to_numpy())
    subject_rows.insert(4, "correct", correct.astype(bool))
    subject_rows.insert(5, "protocol", name)

    return {
        "protocol": name,
        "n_folds": int(splitter.get_n_splits(groups=groups)),
        "seconds": round(time.time() - t0, 1),
        "n_folds_scorable": len(fold_acc),
        "epoch_balanced_acc": round(float(balanced_accuracy_score(y_s, pred_epoch)), 4),
        "epoch_auc_macro": round(_auc(y_s, oof_s, classes), 4),
        "epoch_balanced_acc_ci95": _bootstrap_ci(np.array(fold_acc)) if len(fold_acc) > 1 else [None, None],
        "subject_balanced_acc": round(float(np.mean(recalls)), 4),
        "subject_accuracy": round(float(correct.mean()), 4),
        "subject_accuracy_ci95": _bootstrap_ci(correct),
        "subject_balanced_acc_ci95": _bootstrap_balanced_ci(correct, y_sub),
        "n_subjects": int(len(correct)),
        "n_epochs": int(scored.sum()),
    }, subject_rows


def main() -> int:
    ap = argparse.ArgumentParser(description="leakage protocols on ds004504")
    ap.add_argument("--task", choices=["3class", "ad-cn", "ftd-cn"], default="3class")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--protocols", default="naive_epoch,group_5fold,loso",
                    help="comma-separated subset; loso is the slow one")
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel folds (default 1); results are identical either way")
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

    # LOSO trains on every subject but one: a class with a single subject
    # disappears from that fold's training set and lbfgs raises mid-run.
    if any(p.strip() == "loso" for p in args.protocols.split(",")):
        per_class = df.groupby("label")["subject"].nunique()
        thin = per_class[per_class < 2]
        if len(thin):
            raise SystemExit(
                f"task {args.task}: classes with <2 subjects cannot be scored under LOSO: "
                f"{thin.to_dict()} — use --protocols naive_epoch,group_5fold"
            )

    splitters = {
        "naive_epoch": StratifiedKFold(n_splits=5, shuffle=True, random_state=0),
        "group_5fold": StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0),
        "loso": LeaveOneGroupOut(),
    }
    wanted = [p.strip() for p in args.protocols.split(",") if p.strip()]
    unknown = [p for p in wanted if p not in splitters]
    if unknown:
        raise SystemExit(f"unknown protocol(s) {unknown}; choose from {list(splitters)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    subject_tables = []
    for n in wanted:
        t0 = time.time()
        res, subj = run_protocol(n, df, X, y, groups, splitters[n], fold_jobs=args.jobs)
        results.append(res)
        subject_tables.append(subj)
        print(f"  {n}: {time.time() - t0:.0f}s\n", flush=True)
        # Written after every protocol: a kill during the 40-minute LOSO keeps
        # the cheap protocols' results instead of losing the whole run.
        (out / f"protocols_{args.task}.partial.json").write_text(
            json.dumps({"task": args.task, "n_features": len(cols), "results": results}, indent=2)
        )

    table = pd.DataFrame(results)
    table.to_csv(out / f"protocols_{args.task}.csv", index=False)
    pd.concat(subject_tables, ignore_index=True).to_csv(
        out / f"subject_scores_{args.task}.csv", index=False
    )
    (out / f"protocols_{args.task}.json").write_text(
        json.dumps(
            {"task": args.task, "rows": int(len(df)), "n_features": len(cols),
             "feature_names": cols, "results": results},
            indent=2,
        )
    )

    show = table[[
        "protocol", "n_folds", "seconds", "epoch_balanced_acc", "epoch_auc_macro",
        "subject_balanced_acc", "subject_balanced_acc_ci95", "n_subjects",
    ]]
    print(show.to_string(index=False))

    t = table.set_index("protocol")
    if {"naive_epoch", "loso"} <= set(t.index):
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

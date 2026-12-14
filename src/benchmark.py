"""Single models against two soft-voting blends on ds004504 band power.

One question, five models, three splits: **does a heavier model shrink the leakage gap, or
does it only move both ends of it?** The gap is the difference between the same pipeline
scored with epoch-level folds (subjects on both sides of the split) and with leave-one-
subject-out. If better capacity erased the gap, the leaky number would drop towards the
honest one. If the gap is a property of the split, it survives every model, which is what
the earlier study found on a single logistic regression (0.918 against 0.573).

Everything is scored the same way, so the columns are comparable:

* one row is an epoch (4 s window, 2 s hop, 190 band-power features),
* the label lives at the subject level, so all epochs of a subject share one class,
* predictions are pooled out-of-fold and then averaged per subject (mean probability, then
  argmax), because a per-fold AUROC or balanced accuracy is undefined when the fold's test
  set is a single subject carrying a single label,
* balanced accuracy is the head metric: the classes are 36 / 23 / 29, so plain accuracy
  gives 0.41 to a model that always answers AD.

Inputs are files already on disk, so nothing is recomputed here beyond the fits themselves.
Run `src/features.py` first if `data/features.csv` is missing.

Dependencies: scikit-learn, pandas, numpy, joblib, scipy. `xgboost` and `statsmodels` are
optional at import time: without xgboost the two xgb models are skipped with a message
instead of aborting, and without statsmodels McNemar is computed with scipy's exact
binomial test, which is the same test for paired binary data (`exact=True` semantics).

Usage
    .venv/bin/python src/benchmark.py                        # all models, all splits
    .venv/bin/python src/benchmark.py --jobs 8               # wall time only, same numbers
    .venv/bin/python src/benchmark.py --limit-subjects 12     # smoke test, prints a warning
    .venv/bin/python src/benchmark.py --models logreg,rf_reg  # subset

Cost on 24 cores is dominated by the 88 LOSO folds of the three base models, and it is
dominated again by how threads are spent. Measured per fit on the full table: logistic
regression 64 s with 24 BLAS threads, 16 s with one. So the default is one thread per fold
and eight folds in parallel, which is roughly three minutes for LOSO. `--jobs 1` keeps the
estimators at the specified `n_jobs=-1` and is the honest way to reproduce a single-threaded
per-fold timing, not the way to run the benchmark.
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
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             recall_score)
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# scikit-learn 1.10 deprecates `C` in favour of `alpha` (alpha = 1/C). The spec pins C=1.0,
# so the parameter stays and the warning goes: it fires once per fold, which is 264 lines
# of noise for the same number. `src/baseline.py` takes the other road and leaves C alone.
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
FEATURES = ROOT / "data" / "features.csv"
OUT = ROOT / "outputs"
SEED = 42

# Fixed probability column order for every model and every fold. Labels are encoded as
# integers in this order up front, so no code path has to trust sklearn's sorted
# `classes_`, which would hand back AD, CN, FTD and quietly swap FTD and CN.
CLASSES = ["AD", "FTD", "CN"]
CODES = np.arange(len(CLASSES))

# Split protocols, fixed. `naive_epoch` is the leak: StratifiedKFold over rows puts
# epochs of the same subject in train and test. The other two respect the subject.
SPLITTERS = {
    "naive_epoch": lambda: StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
    "group_5fold": lambda: StratifiedGroupKFold(n_splits=5),
    "loso": lambda: LeaveOneGroupOut(),
}

# Which models get their folds spread over processes. Measured per fit on the full
# 35,166 x 190 table with 24 cores available: logistic regression takes 64 s at 24 BLAS
# threads and 16 s at 1, so it wants folds in parallel; the forest takes 4 s at 24
# threads, so it wants its own threads and sequential folds. Spreading all three models
# over 8 fold-workers instead (each holding 24 internal threads) oversubscribed the box
# and did not finish LOSO in 16 minutes, which is why this is per model and not global.
PARALLEL_FOLDS = {"logreg": True, "rf_reg": False, "xgb_reg": False}

try:  # optional: the two xgb models need it
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_XGB = False

try:  # optional: nicer McNemar output, same test as the scipy fallback
    from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

    HAS_STATSMODELS = True
except ImportError:  # pragma: no cover - environment dependent
    HAS_STATSMODELS = False


# --------------------------------------------------------------------------------------
# models


def make_logreg(inner_jobs: int = -1):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED),
    )


def make_rf(inner_jobs: int = -1):
    # Heavy regularisation on purpose: 35k rows of 190 correlated features will otherwise
    # memorise subjects, which is the thing being measured, not a nuisance to tune away.
    return RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=20, max_features="sqrt",
        class_weight="balanced", n_jobs=inner_jobs, random_state=SEED,
    )


def make_xgb(inner_jobs: int = -1):
    return XGBClassifier(
        n_estimators=80, max_depth=2, learning_rate=0.05, subsample=0.7,
        colsample_bytree=0.4, reg_lambda=10.0, min_child_weight=50,
        eval_metric="mlogloss", n_jobs=inner_jobs, random_state=SEED,
    )


BASE_MODELS = {"logreg": make_logreg, "rf_reg": make_rf, "xgb_reg": make_xgb}

# A blend is just a weighted average of the base models' out-of-fold probabilities. It is
# computed after pooling, which is identical to blending inside each fold because the
# weights do not depend on the fold.
ENSEMBLES = {
    "ens_logreg_rf": (("logreg", 0.5), ("rf_reg", 0.5)),
    "ens_logreg_xgb": (("logreg", 0.5), ("xgb_reg", 0.5)),
}


def available_models(requested: list[str] | None) -> tuple[list[str], list[str]]:
    """Resolve the model list, dropping xgb entries when xgboost is absent."""
    names = requested or list(BASE_MODELS) + list(ENSEMBLES)
    skipped = []
    if not HAS_XGB:
        skipped = [n for n in names if "xgb" in n]
        names = [n for n in names if "xgb" not in n]
    unknown = [n for n in names if n not in BASE_MODELS and n not in ENSEMBLES]
    if unknown:
        raise SystemExit(f"unknown model(s): {unknown}; known: {list(BASE_MODELS) + list(ENSEMBLES)}")
    return names, skipped


# --------------------------------------------------------------------------------------
# data


def load(features: Path, limit_subjects: int | None):
    if not features.exists():
        raise SystemExit(f"missing {features}: run `python src/features.py` first")
    df = pd.read_csv(features)
    # The spec calls the label column `group`; this file calls it `label`. Accept either
    # rather than renaming a 131 MB file, and fail loudly if neither is there.
    label_col = next((c for c in ("group", "label") if c in df.columns), None)
    if label_col is None:
        raise SystemExit(f"no `group` or `label` column in {features}")
    feats = [c for c in df.columns if c.startswith(("rel_", "log_"))]
    if not feats:
        raise SystemExit(f"no rel_/log_ feature columns in {features}")
    if limit_subjects:
        # Evenly across classes, not the first N rows: this file is ordered by diagnosis,
        # so `sub-001..sub-012` are twelve AD records and every splitter below would fail.
        per_class = max(1, limit_subjects // len(CLASSES))
        by_class = df.groupby(label_col)["subject"].unique()
        keep = [s for c in CLASSES if c in by_class.index for s in sorted(by_class[c])[:per_class]]
        df = df[df["subject"].isin(keep)].reset_index(drop=True)
        print(f"smoke test: {len(keep)} subjects across {sorted(set(df[label_col]))}, "
              "numbers below are NOT the study's")
    unknown = sorted(set(df[label_col]) - set(CLASSES))
    if unknown:
        raise SystemExit(f"unexpected classes {unknown}, expected {CLASSES}")
    if len(set(df[label_col])) < len(CLASSES):
        raise SystemExit(f"only {sorted(set(df[label_col]))} present, need {CLASSES}: "
                         "raise --limit-subjects")
    X = df[feats].to_numpy(dtype=np.float64)
    y = np.array([CLASSES.index(v) for v in df[label_col]], dtype=int)
    groups = df["subject"].to_numpy()
    return X, y, groups, feats, label_col


# --------------------------------------------------------------------------------------
# one fold, one model


def _fit_fold(name: str, X, y, tr, te, inner_jobs: int):
    # Set here as well as at module level: fold workers do not always inherit the
    # parent's filters, and one fit emits one deprecation line.
    warnings.filterwarnings("ignore", message=r".*'C' was deprecated.*", category=FutureWarning)
    model = BASE_MODELS[name](inner_jobs)
    if name == "xgb_reg":
        # The class weight the spec asks for: balanced sample weights, computed on the
        # training fold only. Computing them on all rows would leak the test balance in.
        model.fit(X[tr], y[tr], sample_weight=compute_sample_weight("balanced", y[tr]))
    else:
        model.fit(X[tr], y[tr])
    proba = model.predict_proba(X[te])
    # Columns are already 0..K-1 in CLASSES order because y is encoded that way, but sort
    # by the model's own class list once more so a future estimator cannot reorder them.
    order = np.argsort(model.classes_)
    return te, proba[:, order]


def oof_proba(name: str, X, y, groups, splitter, jobs: int):
    """Pooled out-of-fold probabilities, one row per epoch."""
    proba = np.full((len(y), len(CLASSES)), np.nan)
    splits = list(splitter.split(X, y, groups))
    # Two levels of threading on one box do not add up, so each model gets the one it
    # is good at. Thread count changes wall time only; every number is the same either way.
    spread = jobs > 1 and PARALLEL_FOLDS.get(name, False)
    inner_jobs = 1 if spread else -1
    if not spread:
        jobs = 1
    if jobs > 1 and len(splits) > 1:
        with parallel_config(backend="loky", inner_max_num_threads=1):
            out = Parallel(n_jobs=min(jobs, len(splits)))(
                delayed(_fit_fold)(name, X, y, tr, te, inner_jobs) for tr, te in splits
            )
    else:
        out = [_fit_fold(name, X, y, tr, te, inner_jobs) for tr, te in splits]
    for te, p in out:
        proba[te] = p
    if np.isnan(proba).any():
        raise SystemExit(f"{name}: some epochs got no out-of-fold prediction")
    return proba


# --------------------------------------------------------------------------------------
# scoring


def subject_table(proba, y, groups) -> pd.DataFrame:
    """One row per subject: mean of its epoch probabilities, then argmax."""
    frame = pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES])
    frame["subject"] = groups
    frame["y"] = y
    per_sub = frame.groupby("subject", sort=True).mean()
    true = pd.Series(y, index=groups).groupby(level=0, sort=True).first()
    out = pd.DataFrame({
        "subject": per_sub.index.to_numpy(),
        "y": true.to_numpy(),
        "pred": per_sub[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(axis=1),
    })
    for c in CLASSES:
        out[f"p_{c}"] = per_sub[f"p_{c}"].to_numpy()
    out["correct"] = out["y"] == out["pred"]
    return out.reset_index(drop=True)


def score_subjects(sub: pd.DataFrame) -> dict:
    recalls = recall_score(sub["y"], sub["pred"], labels=CODES, average=None, zero_division=0)
    return {
        "subject_bal_acc": round(float(balanced_accuracy_score(sub["y"], sub["pred"])), 4),
        "subject_acc": round(float(accuracy_score(sub["y"], sub["pred"])), 4),
        **{f"recall_{c}": round(float(r), 4) for c, r in zip(CLASSES, recalls)},
        "n_subjects": int(len(sub)),
    }


def mcnemar_pair(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired McNemar on two correctness vectors over the same subjects.

    Exact test, not the chi-square approximation: with 88 subjects the discordant count is
    small, and the asymptotic version is the usual way this gets overstated.
    """
    both_right = int(np.sum(a & b))
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    both_wrong = int(np.sum(~a & ~b))
    table = np.array([[both_right, a_only], [b_only, both_wrong]])
    if HAS_STATSMODELS:
        res = sm_mcnemar(table, exact=True)
        p = float(res.pvalue)
        stat = float(getattr(res, "statistic", np.nan))
        via = "statsmodels exact"
    else:
        p = float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0
        stat = np.nan
        via = "scipy exact binomial"
    return {"both_correct": both_right, "a_only": a_only, "b_only": b_only,
            "both_wrong": both_wrong, "statistic": stat, "p_value": round(p, 4), "via": via}


def confusion(sub: pd.DataFrame) -> pd.DataFrame:
    cm = confusion_matrix(sub["y"], sub["pred"], labels=CODES)
    return pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES],
                        columns=[f"pred {c}" for c in CLASSES])


def print_summary(rows: pd.DataFrame) -> None:
    show = rows.sort_values("loso", ascending=False)[
        ["model", "naive_epoch", "group_5fold", "loso", "delta",
         "loso_acc", "loso_AD", "loso_FTD", "loso_CN"]
    ]
    print("\nsubject-level balanced accuracy by protocol, sorted by loso")
    print("delta = naive_epoch - loso, the part of the leaky number that is the split\n")
    print(show.to_string(index=False, float_format=lambda v: f"{v: .4f}"))


# --------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="single models against soft-voting blends")
    ap.add_argument("--features", default=str(FEATURES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1),
                    help="folds in parallel; one thread per fold (wall time only)")
    ap.add_argument("--limit-subjects", type=int, default=None, help="smoke test only")
    ap.add_argument("--models", default=None, help="comma separated subset of model names")
    ap.add_argument("--force", action="store_true", help="ignore outputs/benchmark_cache")
    args = ap.parse_args()
    requested = [m.strip() for m in args.models.split(",")] if args.models else None
    models, skipped = available_models(requested)
    if skipped:
        print(f"skipping {skipped}: xgboost is not installed (`pip install xgboost`)")

    X, y, groups, feats, label_col = load(Path(args.features), args.limit_subjects)
    print(f"{len(y):,} epochs x {len(feats)} features, {len(set(groups))} subjects, "
          f"label column `{label_col}`, classes {CLASSES}")
    print("model classes:", ", ".join(models))

    need = [c for name in models for c in
            ([name] if name in BASE_MODELS else [m for m, _ in ENSEMBLES[name]])]
    need = list(dict.fromkeys(need))

    # One .npy per (model, protocol): an interrupted run resumes at the first matrix it
    # has not computed yet, the same reason features.py caches per subject. `--force`
    # recomputes them.
    cache = Path(args.out) / "benchmark_cache"
    oof: dict[tuple[str, str], np.ndarray] = {}
    timings: dict[tuple[str, str], float | None] = {}
    for protocol, factory in SPLITTERS.items():
        for name in need:
            slot = cache / f"{name}_{protocol}.npy"
            if slot.exists() and not args.force:
                oof[(name, protocol)] = np.load(slot)
                timings[(name, protocol)] = None
                print(f"  {protocol:12s} {name:12s} cached")
                continue
            t0 = time.time()
            arr = oof_proba(name, X, y, groups, factory(), args.jobs)
            timings[(name, protocol)] = time.time() - t0
            slot.parent.mkdir(parents=True, exist_ok=True)
            np.save(slot, arr)
            oof[(name, protocol)] = arr
            print(f"  {protocol:12s} {name:12s} {timings[(name, protocol)]:7.1f} s", flush=True)

    def proba_for(name: str, protocol: str) -> np.ndarray:
        if name in BASE_MODELS:
            return oof[(name, protocol)]
        return sum(w * oof[(base, protocol)] for base, w in ENSEMBLES[name])

    per_model: dict[str, dict[str, dict]] = {}
    subject_rows = []
    for name in models:
        per_model[name] = {}
        for protocol in SPLITTERS:
            sub = subject_table(proba_for(name, protocol), y, groups)
            sub.insert(0, "model", name)
            sub.insert(1, "protocol", protocol)
            subject_rows.append(sub)
            per_model[name][protocol] = score_subjects(sub)

    rows = pd.DataFrame([
        {"model": name,
         "naive_epoch": per_model[name]["naive_epoch"]["subject_bal_acc"],
         "group_5fold": per_model[name]["group_5fold"]["subject_bal_acc"],
         "loso": per_model[name]["loso"]["subject_bal_acc"],
         "delta": round(per_model[name]["naive_epoch"]["subject_bal_acc"]
                        - per_model[name]["loso"]["subject_bal_acc"], 4),
         "loso_acc": per_model[name]["loso"]["subject_acc"],
         "loso_AD": per_model[name]["loso"]["recall_AD"],
         "loso_FTD": per_model[name]["loso"]["recall_FTD"],
         "loso_CN": per_model[name]["loso"]["recall_CN"],
         "loso_seconds": (round(timings[(name, "loso")], 1)
                          if timings.get((name, "loso")) is not None else None)}
        for name in models
    ])
    print_summary(rows)

    # McNemar against the single logistic regression, the model the earlier study used.
    subjects = pd.concat(subject_rows, ignore_index=True)
    mcn = {}
    if "logreg" in models:
        base = subjects[(subjects.model == "logreg") & (subjects.protocol == "loso")]
        base = base.sort_values("subject").set_index("subject")["correct"]
        for other in ("ens_logreg_rf", "ens_logreg_xgb"):
            if other not in models:
                continue
            cmp = subjects[(subjects.model == other) & (subjects.protocol == "loso")]
            cmp = cmp.sort_values("subject").set_index("subject")["correct"]
            joint = pd.DataFrame({"a": base, "b": cmp}).dropna()
            res = mcnemar_pair(joint["a"].to_numpy(), joint["b"].to_numpy())
            mcn[other] = res
            print(f"\nMcNemar, loso subject-level correctness: logreg against {other} "
                  f"({res['via']})")
            print(f"  both correct           {res['both_correct']:3d} | logreg only  {res['a_only']:3d}")
            print(f"  {other + ' only':22s} {res['b_only']:3d} | both wrong   {res['both_wrong']:3d}")
            print(f"  p = {res['p_value']:.4f}")

    best = rows.sort_values("loso", ascending=False).iloc[0]["model"]
    for name in dict.fromkeys(["logreg", best]):
        sub = subjects[(subjects.model == name) & (subjects.protocol == "loso")]
        print(f"\nsubject-level confusion, loso, {name} ({score_subjects(sub)['subject_bal_acc']:.4f} "
              "balanced accuracy)")
        print(confusion(sub).to_string())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_smoke{args.limit_subjects}" if args.limit_subjects else ""
    rows.to_csv(out / f"benchmark_3class{suffix}.csv", index=False)
    subjects.to_csv(out / f"benchmark_subject_scores{suffix}.csv", index=False)
    payload = {
        "task": "3class", "classes": CLASSES, "seed": SEED,
        "parallel_folds": PARALLEL_FOLDS,
        "n_epochs": int(len(y)), "n_subjects": int(len(set(groups))),
        "n_features": len(feats), "xgboost": HAS_XGB, "statsmodels": HAS_STATSMODELS,
        "results": rows.to_dict(orient="records"),
        "per_model_per_protocol": per_model,
        "mcnemar_vs_logreg": mcn,
    }
    (out / f"benchmark_3class{suffix}.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {out / f'benchmark_3class{suffix}.csv'}")
    print(f"wrote {out / f'benchmark_subject_scores{suffix}.csv'}")
    print(f"wrote {out / f'benchmark_3class{suffix}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

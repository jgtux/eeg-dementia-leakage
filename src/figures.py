"""The two figures this project needed and did not have (DECISIONS.md open item 2).

Both are drawn from files that already exist on disk, so neither re-runs a model:

    fig-class-recall-and-margin.png   outputs/subject_scores_3class.csv
    fig-topography.png                data/features.csv

Figure 1 has two panels, and the order matters:

(a) Per-class recall by protocol. This is where the leak actually lives. It does not
    inflate one hard class and leave the rest — it lifts *every* class, and the class
    it lifts most is FTD, the one the honest protocol cannot do (0.39 -> 0.91). A
    pipeline that reports 0.92 on three diagnoses has not solved FTD; it has stopped
    measuring it. A first draft of this figure plotted only the probability of the
    true class per subject and was titled "the leak is confidence" — the data refused
    the title: mean p(true) moves 0.48 -> 0.61, real but modest, overlapping at every
    quantile. The accuracy gap is in the argmax, not in the margin.

(b) The same per-subject probabilities the aggregate table is computed from, so the
    spread behind each point estimate is visible. Kept as the mechanism panel, not as
    the headline.

Figure 2 is descriptive only, and is labelled as such on the plot: mean relative
band power per diagnosis, AD versus CN, no cross-validation, no test set. It is
there to answer "is there slowing in the expected place?" before anyone reads a
0.53 as "EEG knows nothing". It is not a result and does not belong in a table of
protocols: it uses every subject, so it cannot support a generalisation claim.

Usage
    .venv/bin/python src/figures.py
    .venv/bin/python src/figures.py --task ad-cn     # pairwise version of fig 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import mne  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
LABEL_COLORS = {"AD": "#c0392b", "FTD": "#8e44ad", "CN": "#2471a3"}
PROTOCOL_LABELS = {
    "naive_epoch": "epoch-level 5-fold (leaky)",
    "group_5fold": "subject-grouped 5-fold",
    "loso": "leave-one-subject-out",
}
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]


def true_class_prob(scores: pd.DataFrame) -> np.ndarray:
    """P(true diagnosis) per row, read from the matching p_<label> column."""
    cols = [f"p_{label}" for label in scores["label"]]
    return np.array([scores.at[i, c] for i, c in zip(scores.index, cols)])


def fig_class_recall(task: str) -> Path:
    path = OUT / f"subject_scores_{task}.csv"
    if not path.exists():
        raise SystemExit(f"missing {path} — run `python src/baseline.py --task {task}` first")
    scores = pd.read_csv(path)
    scores["p_true"] = true_class_prob(scores)
    protocols = [p for p in PROTOCOL_LABELS if p in set(scores["protocol"])]
    labels = [c for c in ("AD", "FTD", "CN") if c in set(scores["label"])]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.8), constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1, 1.15]})

    # (a) per-class recall: the honest number and the leaky number for the same class.
    width = 0.8 / len(protocols)
    x = np.arange(len(labels))
    handles = []
    for j, protocol in enumerate(protocols):
        g = scores[scores["protocol"] == protocol]
        recalls = [g.loc[g["label"] == c, "correct"].mean() for c in labels]
        bars = ax.bar(x + j * width, recalls, width, label=PROTOCOL_LABELS[protocol],
                      color=plt.cm.Blues(0.35 + 0.28 * j), edgecolor="white")
        handles.append(bars)
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=1.5, color="0.25")
    ax.axhline(1.0 / len(labels), color="0.4", ls=":", lw=1.2)
    # The chance line is labelled in the figure legend, not on the axes: every bar
    # covers y=1/n_classes by construction, so any annotation at that height lands
    # on a bar and either disappears or looks like part of it.
    chance_handle = mlines.Line2D([], [], color="0.4", ls=":", lw=1.2,
                                  label=f"chance ({1.0 / len(labels):.2f})")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("fraction of the class called correctly", fontsize=9)
    ax.set_title("(a) the leak lifts every class — including FTD, which\n"
                 "the honest protocol cannot do", fontsize=9.5, loc="left")

    # (b) the margin behind those argmaxes, per subject.
    rng = np.random.default_rng(0)
    for row, protocol in enumerate(protocols):
        g = scores[scores["protocol"] == protocol]
        y = row + rng.uniform(-0.16, 0.16, len(g))
        for label in labels:
            m = (g["label"] == label).to_numpy()
            if not m.any():
                continue
            ax2.scatter(g["p_true"].to_numpy()[m], y[m], s=24, alpha=0.8,
                        color=LABEL_COLORS[label], edgecolor="white", linewidth=0.4,
                        label=label if row == 0 else None)
        ax2.axhline(row, color="0.85", lw=0.8, zorder=0)
        mean_p = g["p_true"].mean()
        ax2.annotate(f"mean {mean_p:.2f}", xy=(1.005, row), xycoords=("axes fraction", "data"),
                     va="center", ha="left", fontsize=8, color="0.25")
    ax2.axvline(1.0 / len(labels), color="0.4", ls=":", lw=1.2)
    ax2.set_yticks(range(len(protocols)))
    ax2.set_yticklabels([PROTOCOL_LABELS[p] for p in protocols], fontsize=8.5)
    ax2.set_ylim(-0.6, len(protocols) - 0.4)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_xlabel("probability given to the subject's true diagnosis")
    ax2.set_title("(b) …but the margin barely moves: the gap is in the argmax,\n"
                  "not in the confidence", fontsize=9.5, loc="left")
    ax2.legend(frameon=False, loc="lower left", fontsize=8, ncols=3)

    n_sub = scores["subject"].nunique()
    fig.suptitle(f"ds004504, {task}: one classifier, one feature set, {n_sub} subjects — "
                 "only the split changes", fontsize=10)
    # One legend for the figure, below both panels: inside panel (a) it collided
    # with the title and overflowed the axes at any font size worth reading.
    fig.legend(handles + [chance_handle], [PROTOCOL_LABELS[p] for p in protocols]
               + [chance_handle.get_label()],
               loc="outside lower center", ncols=4, frameon=False, fontsize=8.5)
    out = FIG / f"fig-class-recall{'' if task == '3class' else '-' + task}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def _channel_order(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("rel_delta_") for c in df.columns if c.startswith("rel_delta_")]


def fig_topography() -> Path:
    path = ROOT / "data" / "features.csv"
    if not path.exists():
        raise SystemExit(f"missing {path} — run `python src/features.py` first")
    df = pd.read_csv(path)
    chans = _channel_order(df)

    montage = mne.channels.make_standard_montage("standard_1020")
    available = set(montage.ch_names)
    missing = [c for c in chans if c not in available]
    if missing:
        raise SystemExit(f"channels absent from the standard_1020 montage: {missing}")
    info = mne.create_info(chans, sfreq=100.0, ch_types="eeg")
    info.set_montage(montage)

    # Subject first, then group: averaging epochs first would weight each group by
    # how many epochs its subjects happen to have (325 to 464), i.e. it would let
    # epoch count leak into a group comparison that is supposed to be per subject.
    per_sub = df.groupby(["subject", "label"])[[f"rel_{b}_{c}" for b in BAND_ORDER for c in chans]].mean()
    per_sub = per_sub.reset_index()
    means = per_sub.groupby("label").mean(numeric_only=True)

    diffs = {b: np.array([means.at["AD", f"rel_{b}_{c}"] - means.at["CN", f"rel_{b}_{c}"]
                          for c in chans]) for b in BAND_ORDER}
    vmax = max(np.abs(d).max() for d in diffs.values())

    fig, axes = plt.subplots(1, len(BAND_ORDER), figsize=(11.2, 2.9), constrained_layout=True)
    for ax, band in zip(axes, BAND_ORDER):
        im, _ = mne.viz.plot_topomap(diffs[band], info, axes=ax, show=False,
                                     cmap="RdBu_r", vlim=(-vmax, vmax), contours=4)
        ax.set_title(f"{band} {dict(zip(BAND_ORDER, ['1–4', '4–8', '8–13', '13–30', '30–45']))[band]} Hz",
                     fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    cb.set_label("AD − CN, mean relative power (per-subject means)", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    n_ad = per_sub[per_sub["label"] == "AD"].shape[0]
    n_cn = per_sub[per_sub["label"] == "CN"].shape[0]
    fig.suptitle(
        f"AD − CN mean relative power — descriptive only, NOT a result "
        f"({n_ad} AD, {n_cn} CN, no split, no classifier)",
        fontsize=10,
    )
    out = FIG / "fig-topography.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="figures for the ds004504 leakage study")
    ap.add_argument("--task", default="3class", help="which subject_scores_<task>.csv to plot")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for p in (fig_class_recall(args.task), fig_topography()):
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

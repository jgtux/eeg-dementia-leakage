"""The two figures this project needed and did not have (DECISIONS.md open item 2).

Both read files that already exist on disk, so neither re-runs a model:

    figures/fig-class-recall[-light|-dark].svg|.png   outputs/subject_scores_<task>.csv
    figures/fig-topography[-light|-dark].svg|.png     data/features.csv

Figure 1 has two panels, and the order matters:

(a) Per-class recall by protocol. This is where the leak actually lives. It does not
    inflate one hard class and leave the rest: it lifts *every* class, and the class it
    lifts most is FTD, the one the honest protocol cannot do (0.39 -> 0.91). A pipeline
    that reports 0.92 on three diagnoses has not solved FTD, it has stopped measuring it.
(b) The same per-subject probabilities the aggregate table is computed from, so the
    spread behind each point estimate is visible. Kept as the mechanism panel, not as
    the headline. A first draft plotted only p(true) and was titled "the leak is
    confidence"; the data refused the title, mean p(true) moves 0.48 -> 0.61 and the
    distributions overlap at every quantile, so the gap is in the argmax and not in the
    margin.

Figure 2 is descriptive only and says so on the plot: mean relative band power per
diagnosis, AD against CN, no cross-validation, no test set. It answers "is there slowing
in the expected place?" before anyone reads a 0.53 as "EEG knows nothing". It is not a
result and does not belong in a table of protocols, because it uses every subject and so
cannot support a generalisation claim.

Styling. One palette, two themes, taken from the fugu.cafe stylesheet tokens (`--surface`,
`--ink`, `--muted`, `--rule`, plus the syntax hues), the same ones the checkdigit-vision
charts use, so these can sit in an article beside those without a second skin. Light is
"latte", dark is "espresso". Each figure is written as SVG once per theme (what the blog
embeds) and, for the light theme, also as PNG (what README, the report and the notebooks
embed). No fonts are set on purpose: the blog shapes SVG text with its own CSS, and the
notebook and README renders inherit DejaVu Sans from matplotlib.

Usage
    .venv/bin/python src/figures.py
    .venv/bin/python src/figures.py --task ad-cn     # pairwise version of figure 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

# fugu.cafe `css/style.css` light-dark() pairs. The hexes live here and nowhere else:
# these are static files, so the theme cannot come from the page CSS at render time.
THEMES = {
    "light": {"surface": "#f6eee2", "ink": "#2a1e16", "muted": "#6e5a4b", "grid": "#d5c4ae",
              "blue": "#2a6cc8", "orange": "#b84a1c", "aqua": "#0f7a55",
              "purple": "#7b4790", "teal": "#2c6b74", "olive": "#3f6229"},
    "dark": {"surface": "#17110d", "ink": "#eadccb", "muted": "#9c8a7a", "grid": "#3a2d23",
             "blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70",
             "purple": "#cfa0dc", "teal": "#9ccbd0", "olive": "#b0cc9c"},
}

# The honest protocol borrows the colour the article gives the pipeline; the leaky one
# takes the alarm hue. Class colours come from the syntax tokens so they never read as
# a protocol, since panel (a) colours protocols and panel (b) colours classes.
PROTOCOL_TOKEN = {"naive_epoch": "orange", "group_5fold": "blue", "loso": "aqua"}
PROTOCOL_LABELS = {
    "naive_epoch": "epoch-level 5-fold (leaky)",
    "group_5fold": "subject-grouped 5-fold",
    "loso": "leave-one-subject-out",
}
CLASS_TOKEN = {"AD": "purple", "FTD": "teal", "CN": "olive"}
BAND_HZ = {"delta": "1-4", "theta": "4-8", "alpha": "8-13", "beta": "13-30", "gamma": "30-45"}
BAND_ORDER = list(BAND_HZ)


def style(ax, t, grid_axis="y"):
    """One axis in the article's register: no top or right rule, muted ticks, soft grid."""
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=8)
    if grid_axis:
        ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.8)
        ax.set_axisbelow(True)


def save(fig, stem, theme, t):
    """SVG per theme, plus PNG for light: that is the file README and the notebooks embed."""
    fig.savefig(FIG / f"{stem}-{theme}.svg", format="svg", facecolor=t["surface"])
    if theme == "light":
        fig.savefig(FIG / f"{stem}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


def true_class_prob(scores: pd.DataFrame) -> np.ndarray:
    """P(true diagnosis) per row, read from the matching p_<label> column."""
    cols = [f"p_{label}" for label in scores["label"]]
    return np.array([scores.at[i, c] for i, c in zip(scores.index, cols)])


def fig_class_recall(task: str, theme: str, t: dict) -> None:
    path = OUT / f"subject_scores_{task}.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}: run `python src/baseline.py --task {task}` first")
    scores = pd.read_csv(path)
    scores["p_true"] = true_class_prob(scores)
    protocols = [p for p in PROTOCOL_LABELS if p in set(scores["protocol"])]
    labels = [c for c in CLASS_TOKEN if c in set(scores["label"])]
    chance = 1.0 / len(labels)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.5), facecolor=t["surface"],
                                  constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1, 1.2]})

    # (a) recall for the same class, honest against leaky. Bars, not lines: the x axis
    # is categorical, and the point is a gap inside each group of three.
    width = 0.8 / len(protocols)
    x = np.arange(len(labels))
    handles = []
    for j, protocol in enumerate(protocols):
        g = scores[scores["protocol"] == protocol]
        recalls = [g.loc[g["label"] == c, "correct"].mean() for c in labels]
        bars = ax.bar(x + j * width, recalls, width, color=t[PROTOCOL_TOKEN[protocol]],
                      edgecolor=t["surface"], linewidth=1.2, zorder=3)
        handles.append(bars)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2, color=t["muted"])
    # The chance line is labelled in the legend, never on the axes: every bar covers
    # y = 1/n_classes by construction, so an annotation at that height lands on a bar.
    ax.axhline(chance, color=t["muted"], ls=":", lw=1.2, zorder=2)
    chance_handle = mlines.Line2D([], [], color=t["muted"], ls=":", lw=1.2,
                                  label=f"chance ({chance:.2f})")
    style(ax, t)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.set_ylabel("fraction called correctly", fontsize=8, color=t["muted"])
    ax.set_title("(a) the leak lifts every class, including FTD",
                 fontsize=10, loc="left", color=t["ink"])

    # (b) the margin behind those argmaxes, one dot per subject, classes overlaid.
    rng = np.random.default_rng(0)
    for row, protocol in enumerate(protocols):
        g = scores[scores["protocol"] == protocol]
        y = row + rng.uniform(-0.16, 0.16, len(g))
        for label in labels:
            m = (g["label"] == label).to_numpy()
            if not m.any():
                continue
            ax2.scatter(g["p_true"].to_numpy()[m], y[m], s=22, alpha=0.85,
                        color=t[CLASS_TOKEN[label]], edgecolor=t["surface"], linewidth=0.5,
                        label=label if row == 0 else None, zorder=3)
        ax2.axhline(row, color=t["grid"], lw=0.8, zorder=1)
        ax2.annotate(f"mean {g['p_true'].mean():.2f}", xy=(1.005, row),
                     xycoords=("axes fraction", "data"), va="center", ha="left",
                     fontsize=7.5, color=t["muted"])
    ax2.axvline(chance, color=t["muted"], ls=":", lw=1.2, zorder=2)
    style(ax2, t, grid_axis=None)
    ax2.set_yticks(range(len(protocols)))
    ax2.set_yticklabels([PROTOCOL_LABELS[p] for p in protocols])
    ax2.set_ylim(-0.6, len(protocols) - 0.4)
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_xticks([0, 0.5, 1.0])
    ax2.set_xlabel("probability given to the subject's true diagnosis",
                   fontsize=8, color=t["muted"])
    ax2.set_title("(b) the gap is in the argmax, not the margin",
                  fontsize=10, loc="left", color=t["ink"])
    ax2.legend(frameon=False, loc="lower left", fontsize=8, ncols=3, labelcolor=t["ink"],
               handletextpad=0.3, columnspacing=1.0)

    n_sub = scores["subject"].nunique()
    fig.suptitle(f"ds004504, {task}: one classifier, one feature set, {n_sub} subjects",
                 color=t["ink"], fontsize=11, x=0.01, ha="left")
    # One legend for the figure, under both panels: inside panel (a) it collided with
    # the title at any font size worth reading.
    fig.legend(handles + [chance_handle],
               [PROTOCOL_LABELS[p] for p in protocols] + [chance_handle.get_label()],
               loc="outside lower center", ncols=4, frameon=False, fontsize=8.5,
               labelcolor=t["ink"])
    stem = "fig-class-recall" + ("" if task == "3class" else f"-{task}")
    save(fig, stem, theme, t)


def _channel_order(df: pd.DataFrame) -> list[str]:
    return [c.removeprefix("rel_delta_") for c in df.columns if c.startswith("rel_delta_")]


def diverging(t: dict) -> LinearSegmentedColormap:
    """Blue below CN, the page surface at zero, orange above: the article's own pair.

    A stock diverging map (RdBu) would put a saturated blue on the same page as the
    article's terracotta accents and read as a different document.
    """
    return LinearSegmentedColormap.from_list("ad_cn", [t["blue"], t["surface"], t["orange"]])


def fig_topography(theme: str, t: dict) -> None:
    path = ROOT / "data" / "features.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}: run `python src/features.py` first")
    df = pd.read_csv(path)
    chans = _channel_order(df)

    montage = mne.channels.make_standard_montage("standard_1020")
    missing = [c for c in chans if c not in set(montage.ch_names)]
    if missing:
        raise SystemExit(f"channels absent from the standard_1020 montage: {missing}")
    info = mne.create_info(chans, sfreq=100.0, ch_types="eeg")
    info.set_montage(montage)

    # Subject first, then group: averaging epochs first would weight each group by how
    # many epochs its subjects happen to have, letting epoch count into a comparison
    # that is supposed to be per subject.
    cols = [f"rel_{b}_{c}" for b in BAND_ORDER for c in chans]
    per_sub = df.groupby(["subject", "label"])[cols].mean().reset_index()
    means = per_sub.groupby("label").mean(numeric_only=True)
    diffs = {b: np.array([means.at["AD", f"rel_{b}_{c}"] - means.at["CN", f"rel_{b}_{c}"]
                          for c in chans]) for b in BAND_ORDER}
    vmax = max(np.abs(d).max() for d in diffs.values())

    fig, axes = plt.subplots(1, len(BAND_ORDER), figsize=(8.6, 2.4),
                             facecolor=t["surface"], constrained_layout=True)
    for ax, band in zip(axes, BAND_ORDER):
        im, _ = mne.viz.plot_topomap(diffs[band], info, axes=ax, show=False,
                                     cmap=diverging(t), vlim=(-vmax, vmax),
                                     contours=0, sensors=True)
        # mne draws the head outline, the nose and the sensor dots in its own colours;
        # they are re-set here so the panel matches every other axis on the page.
        for line in ax.lines:
            line.set_color(t["muted"])
            line.set_linewidth(0.8)
            # sensor dots ride on the same artists as the head outline in mne
            line.set_markerfacecolor(t["ink"])
            line.set_markeredgecolor(t["surface"])
        for patch in ax.patches:
            patch.set_edgecolor(t["muted"])
            patch.set_facecolor("none")
            patch.set_linewidth(0.8)
        for coll in ax.collections:
            coll.set_facecolor(t["ink"])
            coll.set_edgecolor(t["surface"])
        ax.set_title(f"{band} {BAND_HZ[band]} Hz", fontsize=9, loc="left", color=t["ink"])

    cb = fig.colorbar(im, ax=axes, shrink=0.7, pad=0.01)
    cb.outline.set_edgecolor(t["grid"])
    cb.ax.tick_params(colors=t["muted"], labelsize=7.5)
    cb.set_label("AD - CN, per-subject means", fontsize=7.5, color=t["muted"])
    n_ad = per_sub[per_sub["label"] == "AD"].shape[0]
    n_cn = per_sub[per_sub["label"] == "CN"].shape[0]
    fig.suptitle(f"descriptive only, not a result: {n_ad} AD against {n_cn} CN, "
                 "no split, no classifier", color=t["ink"], fontsize=10, x=0.01, ha="left")
    save(fig, "fig-topography", theme, t)


def main() -> int:
    ap = argparse.ArgumentParser(description="figures for the ds004504 leakage study")
    ap.add_argument("--task", default="3class", help="which subject_scores_<task>.csv to plot")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    for theme, t in THEMES.items():
        fig_class_recall(args.task, theme, t)
        fig_topography(theme, t)
        extra = ", plus both PNGs" if theme == "light" else ""
        print(f"wrote {theme}: fig-class-recall-{theme}.svg, fig-topography-{theme}.svg{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

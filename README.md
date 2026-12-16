# How much of an EEG dementia-classification accuracy is the pipeline?

A measured answer on one public dataset: **OpenNeuro [ds004504](https://openneuro.org/datasets/ds004504)** —
88 resting eyes-closed EEG recordings from AHEPA University Hospital, Thessaloniki
(36 Alzheimer's, 23 frontotemporal dementia, 29 healthy controls), 19 channels, 500 Hz.

The same features and the same classifier are scored three ways. Epoch level splits
ignore the fact that one patient contributes hundreds of epochs:

| protocol | what it does | subject-level balanced acc (3-class) |
|---|---|---|
| `naive_epoch` | StratifiedKFold over epochs, subject ignored | **0.918** [0.855, 0.970] |
| `group_5fold` | StratifiedGroupKFold, group = subject | 0.632 [0.534, 0.730] |
| `loso` | LeaveOneGroupOut, group = subject | **0.573** [0.474, 0.677] |

*(88 subjects, 35,166 epochs, 190 band-power features, one logistic regression. Chance is
0.333. The leak is **+0.345** subject-level; AD vs CN narrows it to +0.124 and FTD vs CN
to +0.238 — full tables in [Results](#results).)*

That gap is the point — and the honest number is not a weak one. Subject-level plain accuracy,
the metric the literature quotes:

| AD vs CN, subject level | accuracy |
|---|---|
| dataset paper, 5 classical ML on 5 band powers (LOSO) | 71.23 – 77.01 % |
| 2021 study on 28 of these subjects (leave-one-patient-out) | 77.0 – 78.5 % |
| DICE-net, convolution-transformer on spectrograms (LOSO) | 83.28 % |
| **this repo, logistic regression on 190 band powers (LOSO)** | **83.08 %** [bal. 0.831] |
| same pipeline, epoch-level split (leaky) | 95.38 % |
| 2021 study, same 28 subjects, **10-fold over epochs** | 90 %+ (kNN 96 %) |

FTD vs CN, same ordering: dataset paper 67.34 – 73.12 %, DICE-net **74.96 %**, this repo
**73.08 %** LOSO, 96.15 % leaky.

Two things follow. First, the 190-feature linear baseline lands at the top of the published
range — a dead heat with a convolution-transformer (83.08 vs 83.28), and above the dataset
paper's own benchmark. Second, **the leaky protocol reproduces the epoch-level literature
exactly**: 95.4 % here, 90 %+ and up to 96 % for kNN in the 2021 study on the same cohort.

That 2021 paper is the origin of the "~96 %" figure, and it is worth reading for how the
field talks about itself: it compares 10-fold against leave-one-patient-out on the same
data, finds k-fold "above 90 %" for almost every classifier, and concludes the k-fold
numbers are inflated *because epochs of the same subject sit in train and test*, calling
leave-one-patient-out "the most trustworthy" of the two. DICE-net then reports LOSO, and
explicitly cites "biased testing due to the inclusion of same-subject data ... by using
k-fold validation on epoched and overlapping data" as the failure mode it is avoiding. Both
papers we can check are honest at subject level; the inflated number is a design, not a
plot. Sources and confidence labels: `DECISIONS.md` D20.

One number worth keeping in view: DICE-net also ran raw-EEG deep nets (EEGNet, DeepConvNet,
ShallowConvNet) under LOSO and got **41–54 %** — worse than chance for some. Subject-wise,
this task is hard, and the 83 % is a multi-feature result, not something a black box finds
for free.

---

## Dataset facts (verified 2026-12-10, not assumed)

- **License CC0 1.0.** `dataset_description.json` lists `"License": "CC0"`;
  DOI `10.18112/openneuro.ds004504.v1.0.9`, BIDS v1.2.1. No credential gate, no DUA.
- **88 subjects.** `participants.tsv`: `Group` ∈ {A 36, F 23, C 29}, with `Age`,
  `Gender`, and `MMSE` per subject.
- **Label provenance.** Clinical diagnosis by DSM-IIIR/DSM-IV/ICD-10 plus
  NINCDS-ADRDA criteria, made by neurologists (Miltiadous et al., *Data* 2023, 8(6):95).
  Ethics: Scientific and Ethics Committee of AHEPA University Hospital, protocol 142/12-04-2023.
- **Size.** One ~24 MB `.set` per subject, data stored inline — total ~2.1 GB.

### Three things worth knowing before you clone this

1. **The GitHub mirror is not a download route.** `OpenNeuroDatasets/ds004504` is a
   git-annex/DataLad superdataset: the repo is ~316 KB and every `.set` is a ~130 byte
   symlink. A plain `raw.githubusercontent.com` fetch returns HTTP 200 and a text
   pointer, not data. `src/download.py` uses the snapshot endpoint instead:
   `https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.9/files/sub-001:eeg:sub-001_task-eyesclosed_eeg.set`

2. **The data arrives pre-processed.** `eeg.json` for sub-001 says
   `SoftwareFilters: 0.4–50 Hz` and `EEGReference: "A1 A2"`. A "full pipeline from raw
   signal" claim is not available here, and this repo does not make it.

3. **There are no artifact channels.** `EOGChannelCount`, `ECGChannelCount` and
   `EMGChannelCount` are all 0, so ICA-based rejection has nothing to regress out.
   Whatever artifact handling is done must be ASR/autoreject-style, or declared as a
   limitation.

None of (2) or (3) touches band power in 1–45 Hz, so the leakage measurement stands.

## Method

```
raw .set ──► 4 s epochs, 50% overlap ──► Welch PSD (1–45 Hz) ──► band power
                                                                    │
             delta 1–4 · theta 4–8 · alpha 8–13 · beta 13–30 · gamma 30–45 Hz
                                                                    │
             19 channels × 5 bands × {relative, log10 absolute} = 190 features
                                                                    │
             StandardScaler ──► LogisticRegression(class_weight="balanced")
```

Epoching follows the dataset paper. One row = one epoch; the label is at subject level,
which is exactly why the split strategy decides the answer.

Metrics are computed on **pooled out-of-fold predictions**, not averaged per fold. For
LOSO this is not a preference: each fold's test set is a single subject carrying a single
label, so a per-fold AUROC is undefined and a per-fold balanced accuracy is a coin flip.
Pooling is the only defensible score. Confidence intervals are percentile bootstraps over
independent units (subjects for the subject-level metric).

Subject-level predictions average a subject's epoch probabilities and take the argmax —
the same aggregation a deployment would have to use.

## Results

**The full set: 88 subjects, 35,166 epochs, 190 features.** Produced by `./src/run_all.sh`;
raw output in `outputs/protocols_{3class,ad-cn,ftd-cn}.{csv,json}` and per-subject scores in
`outputs/subject_scores_{task}.csv`. Every number below was computed twice — once at
`--jobs 16`, once at `--jobs 10` — and again after replacing the explicit `C=1.0` in
`make_model()` with the scikit-learn default it duplicates: identical to 4 decimals each
time, which is the reproducibility claim D18 makes and nothing stronger.

Balanced accuracy below, because 3-class chance is 0.333 and plain accuracy would flatter the
majority class. The literature comparison above uses plain accuracy, which is what those
papers report; both columns are in `outputs/protocols_<task>.json`.

Three diagnoses (AD 36 / FTD 23 / CN 29), chance = 0.333:

| protocol | epoch bal. acc | epoch AUC | subject bal. acc | 95 % CI | subjects |
|---|---|---|---|---|---|
| `naive_epoch` (leaky) | 0.710 | 0.874 | **0.918** | [0.855, 0.970] | 88 |
| `group_5fold` | 0.528 | 0.699 | 0.632 | [0.534, 0.730] | 88 |
| `loso` | 0.527 | 0.703 | **0.573** | [0.474, 0.677] | 88 |

**Leak = +0.345 subject-level, +0.183 epoch-level.** An epoch-level 5-fold split reports 0.918
on a task whose honest subject-level answer is 0.573 — and 0.573 is barely above a coin flip
for three classes.

AD vs CN (65 subjects, chance = 0.5) — the comparison the literature usually reports:

| protocol | epoch bal. acc | epoch AUC | subject bal. acc | 95 % CI |
|---|---|---|---|---|
| `naive_epoch` (leaky) | 0.841 | 0.916 | **0.955** | [0.896, 1.000] |
| `group_5fold` | 0.730 | 0.796 | 0.834 | [0.740, 0.913] |
| `loso` | 0.736 | 0.805 | **0.831** | [0.734, 0.917] |

FTD vs CN (52 subjects, chance = 0.5):

| protocol | epoch bal. acc | epoch AUC | subject bal. acc | 95 % CI |
|---|---|---|---|---|
| `naive_epoch` (leaky) | 0.843 | 0.919 | **0.966** | [0.914, 1.000] |
| `group_5fold` | 0.676 | 0.716 | 0.757 | [0.636, 0.866] |
| `loso` | 0.681 | 0.719 | **0.727** | [0.597, 0.844] |

The honest AD-vs-CN number, **0.83 [0.73, 0.92]**, lands squarely inside the 71–77 % the
dataset's own paper reports for that comparison, which is the reassuring part: at 88 subjects
with subject-respecting folds, 190 band-power features and a linear model reproduce the
published ballpark. The leaky number, 0.955, is the one that gets quoted as a deep-learning
result.

![Per-class recall by protocol, and the probability margin behind it](figures/fig-class-recall.png)

Where the leak actually acts, per class (3-class, subject level):

| class | `naive_epoch` | `group_5fold` | `loso` |
|---|---|---|---|
| AD (36) | 0.944 | 0.667 | 0.639 |
| FTD (23) | 0.913 | 0.435 | **0.391** |
| CN (29) | 0.897 | 0.793 | 0.690 |

The leak does not inflate one hard class and leave the rest alone — it lifts every class, and
the class it lifts most is FTD, the one the honest protocol cannot do at all (0.39, i.e. 14 of
23 FTD subjects wrong, mostly called AD). A pipeline reporting 92 % on three diagnoses has not
solved FTD; it has stopped measuring it. This is the per-class reason the aggregate gap of
+0.345 cannot be explained away as "the honest protocol is just a weak model".

Note also what the figure's second panel refuses to claim: mean probability of the true class
only moves 0.48 → 0.61 between the honest and leaky protocols, and the two distributions
overlap at every quantile. The leak lives in the argmax, not in the margin. A first draft of
that panel was titled "the leak is confidence" and the data did not support it.

The topography below is **descriptive, not a result**: AD shows more delta and less alpha than
CN over posterior regions, which is the textbook slowing pattern and the sanity check that the
band-power features measure what they claim to. It uses all 88 subjects and no split, so it
cannot support any generalisation claim.

![AD minus CN mean relative band power, all subjects, no classifier](figures/fig-topography.png)

Both figures ship as SVG in two themes beside their PNG, because they are drawn in the
fugu.cafe palette and are meant to sit next to the checkdigit-vision charts without a second
skin: `fig-class-recall-{light,dark}.svg` and `fig-topography-{light,dark}.svg`. Light is the
"latte" surface, dark the "espresso" one, and the class and protocol hues come from the same
stylesheet tokens the blog uses for syntax. The PNGs are the light theme at 160 dpi, kept
because this README, the report and the notebooks embed them.

One thing to know when reading the topography: all five panels share a single colour limit,
set by delta, so beta and gamma look nearly flat. That is the honest scale for comparing bands,
not five separately stretched panels.

## Does a heavier model shrink the leak?

`src/benchmark.py` runs five configurations over the same 190 features and the same three
splits: the logistic regression above, a regularised random forest, regularised xgboost, and
two soft-voting blends of out-of-fold probabilities. Subject level, 88 subjects, chance 0.333,
sorted by LOSO:

| model | naive_epoch | group_5fold | loso | delta | loso acc | AD | FTD | CN |
|---|---|---|---|---|---|---|---|---|
| `xgb_reg` | 0.793 | 0.525 | **0.609** | +0.184 | 0.614 | 0.556 | 0.478 | 0.793 |
| `ens_logreg_xgb` | 0.894 | 0.594 | 0.599 | +0.296 | 0.614 | 0.611 | 0.391 | 0.793 |
| `logreg` | 0.918 | 0.618 | 0.573 | +0.345 | 0.591 | 0.639 | 0.391 | 0.690 |
| `ens_logreg_rf` | 0.903 | 0.611 | 0.563 | +0.340 | 0.580 | 0.583 | 0.348 | 0.759 |
| `rf_reg` | 0.762 | 0.522 | 0.554 | +0.208 | 0.580 | 0.667 | 0.304 | 0.690 |

Last three columns are LOSO recall per class. `delta` is `naive_epoch - loso`, the part of the
leaky number that is the split.

Three things it settles:

- **Model choice moves the leaky number three times as far as the honest one.** The leaky
  column spans 0.156 (0.793 to 0.918), the LOSO column spans **0.055** (0.554 to 0.609). Under
  the leak, the ranking is mostly a ranking of memorisation capacity. Honestly it is a ranking
  of noise.
- **The gap never closes.** Delta stays between +0.184 and +0.345, and no configuration reaches
  0.61 honestly. The regularised trees leak less because they memorise less, not because they
  generalise better: their honest scores sit in the same band as the logistic regression.
- **Nothing beats the linear baseline in a way you could quote.** `xgb_reg` tops the column at
  0.609 against 0.573 for the single logistic regression, McNemar on the 88 paired LOSO
  decisions gives p = 0.73, and the forest blend is worse than both of its parts at 0.563. The
  `logreg` LOSO figure here, 0.573, is exactly the committed value in
  `outputs/protocols_3class.json`, which is the check that the benchmark's encoding and
  subject aggregation match `src/baseline.py`.

FTD stays the hard class: LOSO recall 0.304 to 0.478, against 0.690 to 0.793 for CN.

Output in `outputs/benchmark_3class.csv`, `.json` and `benchmark_subject_scores.csv`. LOSO is
about 13 minutes on 24 cores for the three base models (logreg 301 s, forest 387 s, xgb 100 s),
with one `.npy` per model and protocol cached in `outputs/benchmark_cache/` so an interrupted
run resumes where it stopped.

## Does a different representation help? Riemannian tangent space

The 190 band-power features are per channel and per band: they keep how much power each
electrode has in each range and throw away the phase relation between channels. A covariance
matrix keeps it. `src/riemannian.py` turns every epoch into a 19 x 19 OAS covariance, maps it
to the tangent space at the Riemannian mean of the training epochs, and flattens the tangent
vector to 19 * 20 / 2 = 190 numbers, the same count from an unrelated representation. The
tangent space is refitted on the training rows of each fold, so no test epoch contributes to
the point it is described relative to.

| model | naive_epoch | group_5fold | loso | delta | loso AD | loso FTD | loso CN |
|---|---|---|---|---|---|---|---|
| `riemannian_ts` | 0.958 | 0.604 | **0.598** | +0.360 | 0.556 | 0.478 | 0.759 |
| band-power `logreg` | 0.918 | 0.632 | 0.573 | +0.345 | 0.639 | 0.391 | 0.690 |

Three things:

- **The honest ceiling holds across representations, not only across estimators.** 0.5975
  [0.497, 0.694] against 0.5733; McNemar on the 88 paired LOSO decisions is 15 one way and 14
  the other, p = 1.0000.
- **The leak is bigger, not smaller.** 0.9577 leaky against 0.5975 honest, delta +0.3602, the
  largest of anything tested. Subject identity (impedance, electrode geometry, the session)
  lives in the covariance more strongly than in band power. That 0.9577 is also the closest
  number here to the published 95 to 96 %.
- **It buys FTD and pays in AD.** FTD recall 0.3913 to 0.4783, the best FTD number in the
  study, at the cost of AD 0.6389 to 0.5556. The confusion matrix has 9 AD called FTD and 9 FTD
  called AD. Aggregate balanced accuracy hides that trade completely.

Cost: 52 s for the covariance cache (88 subjects, 49 MB in `data/cov/`, gitignored) and about
6 minutes for the three protocols (LOSO 283 s over 8 workers).

## Status

**Complete on the full set (2026-12-13).** All three tasks ran on all 88 subjects. Measured on
the 24-core desktop: download 397 s (2.83 GB), features 53 s (`--jobs 16`), then LOSO 354 s for
3-class (88 folds), 169 s for AD-CN (65 folds), 115 s for FTD-CN (52 folds), the cheap folded
protocols ~20 s each. Total under 20 minutes wall-clock, no GPU, peak RSS one subject's raw
float64 (~45 MB per worker).

One control that the full run made cheap and that the README should have carried from the
start: **shuffling the diagnosis label across subjects** and re-running the honest protocol.
Five permutations of `group_5fold` give a null of **0.334** (sd 0.072, range 0.263–0.436)
against **0.632** on real labels — i.e. the honest protocol sits about four null standard
deviations above chance, and the labels are doing the work. Five shuffles is a sanity check,
not a p-value; `outputs/control_shuffled_labels.json` records exactly what was run, and
`notebooks/eeg.ipynb` §7 reproduces it in 95 s. A full permutation test is what the sibling
microarray repo does on its 43 samples, where it is affordable.

The 9-subject smoke table this file carried before is gone: it was superseded, and keeping it
next to real numbers only invites misquoting. D19 in `DECISIONS.md` records what changed
between the smoke run and this one, including the one claim that had to be withdrawn.

Verification that the numbers are not an artefact of this machine's thread count: the 3-class
LOSO run was repeated at `--jobs 16` and `--jobs 10` and the point estimates agree exactly;
only the bootstrap's last digit moves, which is the BLAS summation-order effect D18 already
documented. What was *not* verified is cross-machine agreement at 88 subjects — the earlier
laptop run stopped at 51 subjects, so it is a different `n` and cannot be compared to these
tables directly.

Still open, and honestly still open:

- The GPU question (D16) is now moot rather than answered: the whole study is 20 minutes on
  CPU, so there is nothing for a GPU to accelerate.
- FTD remains the hard comparison and the one worth a better feature set. 0.39 recall on 23
  subjects is underpowered and the interval is wide; that is the direction of future work, not
  a headline.

`DECISIONS.md` records why each choice here was made, what was rejected, and which claims
are still unverified.

## What this does not show

- It is not a claim that EEG cannot detect dementia. 0.57 three-class and 0.83 AD-vs-CN
  subject-level balanced accuracy from 190 band-power features and a linear model is a
  *baseline*, not a ceiling. It does, however, tie the published subject-respecting numbers
  for this dataset, which is a statement about how much of the published headroom was real.
- It is not a claim that the literature on ds004504 is inflated. The dataset paper and
  DICE-net both report leave-one-subject-out numbers that this repo reproduces. What it
  shows is that a leaky pipeline *on the same data* reproduces the numbers nobody can find
  a source for — 95 %, not 83 %.
- FTD/AD separation is the hard comparison (23 and 36 subjects). `--task ad-cn` and
  `--task ftd-cn` isolate it, and both are reported above rather than the pooled 3-class only.
- With n=88, every number here needs its interval attached. Reporting point estimates on
  this dataset is how the literature got into trouble. The 3-class LOSO interval [0.474,
  0.677] is the relevant one for "how well does this actually generalise".

## Reproduce

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python src/download.py --subjects 1 2 3 37 38 39 66 67 68   # 240 MB smoke set
.venv/bin/python src/features.py
.venv/bin/python src/baseline.py --task 3class

./src/run_all.sh       # everything: 2.83 GB download, 88 subjects, 3 tasks, ~20 min
.venv/bin/python src/figures.py   # figures/*.svg (light + dark) and *.png from outputs/
.venv/bin/python src/riemannian.py  # covariance cache, then the three splits (D24)
```

Hardware used: first an 8 GB 4-core laptop (up to 51 subjects), then a 24-core 32 GB desktop
for the full set. CPU only, no CUDA, no ROCm. Peak memory is one subject's raw data (~45 MB)
because features are extracted per subject and only the epoch table is retained; the 88-subject
feature table is 131 MB on disk and is not committed.

## Files

| path | what it is |
|---|---|
| `src/download.py` | snapshot-URL fetcher; records why the GitHub mirror does not work |
| `src/features.py` | epoching + Welch band power, one row per epoch, wide layout, per-subject cache |
| `src/baseline.py` | three split protocols, pooled OOF metrics, bootstrap CIs, parallel folds, per-protocol checkpoint, per-subject score export |
| `src/figures.py` | the two figures, drawn in the fugu.cafe palette: per-class recall plus the probability margin behind it, and a descriptive AD against CN topography. Writes SVG per theme and a light PNG |
| `src/benchmark.py` | optional: single models (logreg, random forest, xgboost) against two soft-voting blends, under the three splits, with McNemar between the blends and the single logistic regression |
| `src/riemannian.py` | optional: Riemannian tangent space on 19-channel epoch covariances (OAS, tangent space refitted per fold), same three splits and scoring |
| `src/run_all.sh` | download → features → three tasks, end to end, resumable |
| `notebooks/eeg.ipynb` | **the narrative version**: executed, recomputes the cheap protocols live and asserts they match the JSON, replays LOSO, and adds the label-shuffle control |
| `notebooks/eeg-simple.ipynb` | the same notebook with the prose rewritten plain and a new section 2 explaining the feature table (`head`, `describe`, what an epoch and a band are, the three layers of normalization). Code cells and outputs untouched |
| `notebooks/eeg-simple.html` | that notebook rendered to a single file, no execution, figures inlined. Read it in a browser or print it to A4 |
| `notebooks/eeg-simple.pt.ipynb` | a mesma versão em português (pt-BR): mesmos números, mesmas células de código |
| `notebooks/eeg-simple.pt.html` | render estático da versão em português |
| `RUNBOOK.md` | how the full run was done (and how to redo it): setup, timings, knobs, checks |
| `DECISIONS.md` | decision log: what was chosen, rejected, and still unverified |
| `outputs/` | protocol tables and JSON with feature names and per-protocol metrics, plus per-subject scores |

## Start here if you want to study this

Open `notebooks/eeg.ipynb` (`.venv/bin/jupyter lab notebooks/eeg.ipynb`). It is checked in
*already executed*, so it reads like a paper with runnable cells: every section explains a
concept (balanced accuracy, pooled out-of-fold scoring, the permutation null) and then shows it
on this data. Section 7 adds the control this repo was missing, a subject-level label shuffle,
null mean **0.334** over 5 permutations versus **0.632** on real labels, and says plainly that 5
shuffles is a sanity check, not a p-value.

For reading rather than running, open `notebooks/eeg-simple.html`: same numbers, plainer prose,
sections renumbered, and a new section 2 that shows the feature table itself (`df.head()`,
`df.describe()`, one epoch's PSD, the FTD and AD group means, and the measured between-subject
share of variance at 0.227). It is a static file, so it needs no kernel and no browser tooling.

Versão em português: `notebooks/eeg-simple.pt.html` (ou o notebook, `eeg-simple.pt.ipynb`). Os
números são idênticos aos da versão em inglês, inclusive no formato impresso pelo código.

Runtime from scratch is ~4 minutes. Re-executing is not required to read it, and the notebook
asserts its own numbers against `outputs/*.json`, so a drifted environment fails loudly instead
of quietly printing something new.

The dataset is CC0; the code, notebooks and text here are CC BY 4.0 (`LICENSE`).

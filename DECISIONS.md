# Decision log — ds004504 split-leak project

Dated 2026-12-10. Every entry: the decision, the reason, what was rejected, and the
evidence it rests on. Anything I could not verify is marked **UNVERIFIED** rather than
smoothed over. When a decision is reversed, add a new entry — do not edit the old one.

---

## D1 — Dataset: OpenNeuro ds004504 (AHEPA EEG)

**Chosen.** 88 resting eyes-closed EEG recordings, 19 ch, 500 Hz: 36 Alzheimer's (A),
23 frontotemporal dementia (F), 29 healthy controls (C). CC0, no credential gate, ~2.1 GB.

**Rejected, with reasons:**

| candidate | why not |
|---|---|
| TDBrain (~1,200 EEG subjects) | brainclinics.com requires ORCID login to download — fails "direct public download". |
| ABIDE I/II raw (fMRI autism) | NITRC requires login + registration. The *ABIDE Preprocessed* S3 mirror is credential-free, but it ships pipeline derivatives, not raw signal. Kept as backup. |
| PTB-XL (ECG, 21,799 records) | Valid and strong (CC BY 4.0, 3.0 GB, no gate) — deferred, not rejected. Its headline baselines are deep models (resnet1d/inception1d) that want GPU hours this laptop does not have. |
| CTU-CHB (CTG, 552 recordings, 38 MB) | Kept as the fallback if week one stalls. Contested pH-threshold literature makes the angle attractive, but the positive class is small. |
| HLCA (scRNA-seq) | **License UNVERIFIED** — CELLxGENE's ToS is platform terms, the GitHub MIT license covers code only. Also 5.9 GB core / 21.9 GB full. Blocked until settled. |

**Deciding factor:** ds004504 is the only candidate where the dataset's own paper reports
a leave-one-subject-out baseline (71–77%, AD vs CN) *and* later deep-learning papers on
the identical 88 subjects report far higher numbers. That disagreement is the project.

## D2 — Angle: measure the split leak, not chase the leaderboard

> **Status: the angle survives, its justification does not. Revised by D20.** "The published
> 96 % figures were produced *by* the leak" turned out to be wrong for the papers that can be
> checked: they use leave-one-subject-out and report 71–83 %. What survives is the measurement
> itself, and the fact that the leaky pipeline reproduces the ~95 % nobody publishes.

Chosen: quantify how much reported accuracy is produced by splitting epochs while
ignoring that one patient contributes hundreds of them.

**Rejected:** training a better classifier. Reasons — (a) with n=88 a higher number is not
evidence, (b) competing on the terms of the published numbers is uninformative when the
honest baseline already ties them (D20). Framing it as a measurement means a
reviewer cannot dismiss it as "small dataset, weak result".

## D3 — Hardware envelope is 8 GB RAM, CPU only

**Correction to the research brief**, which assumed 16–32 GB RAM and a ≤8 GB GPU. Measured
on the actual machine: 7 GiB total RAM, integrated graphics only (`/dev/dri/renderD128`, no
CUDA), 85 GB free disk.

*(Amended by D16: this describes the laptop only. The desktop has an AMD GPU.)*

Consequences: one subject's raw data is ~45 MB float64 (599.8 s × 500 Hz × 19 ch), so
features are extracted **per subject and the raw object is dropped** — peak memory stays
in the tens of MB. Anything requiring a GPU baseline (PTB-XL's deep arms) is out of scope
here.

**Measured, not estimated:** the full 2.1 GB download moved at ~9.4 MB/s (48 subjects,
1.7 GB in 180 s). Network is not the constraint on this machine; the 88-fold LOSO compute
is unmeasured — it was stopped before finishing (see D15).

## D4 — Download via the OpenNeuro snapshot endpoint, never the GitHub mirror

`OpenNeuroDatasets/ds004504` is a git-annex/DataLad superdataset: repo size 316 KB, every
`.set` is a ~130 byte symlink, no `License` field on the repo object. A plain
`raw.githubusercontent.com` fetch returns **HTTP 200 with a text pointer** — a silent
failure mode that would have produced an "88 subjects downloaded" claim with zero bytes of
signal.

Working form, verified HTTP 200 + `Content-Type: application/x-matlab-data` +
`Content-Length: 24022128`:

```
https://openneuro.org/crn/datasets/ds004504/snapshots/1.0.9/files/sub-001:eeg:sub-001_task-eyesclosed_eeg.set
```

Each subject is **one `.set`, data inline**. There is no `.fdt` sidecar — requesting
one 404s. The brief's "~5 GB" estimate was ~2.4× too high. Measured at 88/88 (D19): mean
32.2 MB, range 12.3–51.7 MB, **2.83 GB total** — the "24 MB / 2.1 GB" figure used throughout
this file was from the first 48 and understated it by a third.

## D5 — Epoching: 4 s windows, 50% overlap

Follows the dataset paper, so the reproduced baseline is comparable to the published one.
88 subjects × ~274–446 epochs each (recordings run ~9–13 min, so epoch counts differ per
subject — that variability is real and is not normalised away).

**Note:** a 4 s window limits Welch frequency resolution to 0.25 Hz. Adequate for 4 Hz-wide
bands, not for narrow-band peak detection. If the project ever needs a 1 Hz-resolution
spectrum, this decision has to be revisited.

## D6 — Features: relative + log-absolute band power, wide layout

5 bands (delta 1–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–45 Hz) × 19 channels,
computed with Welch PSD over 1–45 Hz:

- `rel_{band}_{ch}` — band / total power in 1–45 Hz. Scale-free, so it does not depend on
  electrode impedance or amplifier gain differences between subjects.
- `log_{band}_{ch}` — log10 absolute power, kept because relative power throws away
  absolute slowing, which is itself a dementia marker.

→ 190 features per epoch, one row per epoch.

**Rejected: long format** (one row per epoch × channel, channel as a categorical). It
halves memory but destroys channel identity as a *feature*, and the spatial distribution of
slowing is the physiology. This was caught by running it: the first version produced only
10 feature columns and the model could not see the scalp.

## D7 — Estimator: StandardScaler → LogisticRegression, balanced class weights

Deliberately weak and linear. The variable under study is the split, so a model complex
enough to memorise subjects would confound the measurement. `class_weight="balanced"`
because AD/FTD/CN are 36/23/29 and unbalanced accuracy flatters the majority class.

**Rejected:** EEGNet / any deep model. GPU-free 8 GB laptop, and a nonlinear model would
make the naive-vs-LOSO gap ambiguous (is the gap the split, or the model's capacity?).

## D8 — Metrics: pooled out-of-fold predictions, not per-fold averages

Not a preference — a correctness requirement for LOSO. Each LOSO fold's test set is a
**single subject carrying a single label**: per-fold AUROC is undefined and per-fold
balanced accuracy is a 0/1 coin flip. Averaging those 88 coin flips would be meaningless.

First implementation did exactly that and produced `NaN` AUROC for `group_5fold` and `loso`.
Fixed by pooling OOF predictions across folds, then scoring once.

## D9 — Subject-level aggregation: mean of epoch probabilities → argmax

The deployment-honest unit is the patient, not the epoch. Averaging probabilities (rather
than majority-voting labels) keeps confidence information and is what a real system would
do. Reported alongside epoch-level metrics, never instead of them.

## D10 — Uncertainty: percentile bootstrap over subjects

2,000 resamples of independent units. With n=88, a point estimate without an interval is
how the literature got into trouble; on the 9-subject smoke run the LOSO subject-level CI
is [0.11, 0.78] and that interval is the honest content of the result.

## D11 — Class framing: 3-class primary, binary isolates as secondary

3-class (AD/FTD/CN) is the dataset's design. `--task ad-cn` is the comparison the dataset
paper reports, `--task ftd-cn` is the hard one — AD vs FTD is clinically confusable and 23
FTD subjects is where the variance lives.

## D12 — No artifact rejection, declared instead

`EOGChannelCount`, `ECGChannelCount` and `EMGChannelCount` are all 0 in `eeg.json`, so
ICA-based rejection has nothing to regress out. Options were ASR/autoreject or an explicit
limitation. Chose the limitation: the finding is about split strategy, and artifact
handling that differs between the naive and honest arms would confound it.

## D13 — What this project does not claim

- **Not** "EEG cannot detect dementia". 0.44 subject-level balanced accuracy from 190
  linear features is a baseline, not a ceiling.
- **Not** a replication of any specific paper. The 96% figures were, at the time of
  writing, seen only in search snippets — **UNVERIFIED** as citable values.
- **Not** a from-raw-signal pipeline. `eeg.json` reports `SoftwareFilters: 0.4–50 Hz` and
  `EEGReference: "A1 A2"`: the data arrives filtered and re-referenced.
- **Not** a claim about the 2026 AHEPA scoping review's contents — the review exists
  (*Cognitive Neurodynamics* 20(1), `doi:10.1007/s11571-026-10464-w`, cited by the dataset's
  own `dataset_description.json`) but was not read in full.

## D14 — Repository: public, CC BY 4.0, CC0 data, no data committed

Matches the portfolio purpose. `data/raw/` (2.1 GB) and `data/features.csv` are gitignored
and regenerated by `src/download.py` + `src/features.py`. Laptop's existing convention:
each project keeps its own `.venv`.

> **License corrected 2026-12-16.** This entry said "MIT code" until then, and the README
> repeated it, with no LICENSE file in the repository. MIT is not one of the licenses in
> use (AGPL-3.0 for applications, CC BY 4.0 for content and notebooks, BSD-3-Clause for
> BSD-tradition systems software). A `LICENSE` with the CC BY 4.0 text was added in
> 7418f19; the dataset stays CC0, which is ds004504's own license.

## D15 — Full 88-subject run deferred (not abandoned)

> **Status: superseded by D19 (2026-12-13).** The deferral was correct at the time and the
> reasons were wrong: the run needed 20 minutes of CPU and no new hardware. What follows is
> the record of the stop, kept because the reasoning error is the interesting part.

Stopped on request — the machine was felt to be too weak for it. State at stop:

- 48 of 88 subjects downloaded (1.7 GB of ~2.1 GB), nothing corrupted — `download.py` skips
  files that already exist and writes `.part` then renames.
- Features and all three protocols **never ran on the full set**. The only numbers in the
  repo are the 9-subject smoke run, and the README labels them as such.

Resume with one command, no re-download beyond the missing 40 subjects:

```bash
cd ~/eeg-dementia-leakage && ./src/run_all.sh
```

Expected cost if resumed: ~4 min download (measured 9.4 MB/s), ~7 min feature extraction
(45 s for 9 subjects, linear in subject count), and an **unmeasured** 88-fold LOSO — the
item that actually makes this laptop feel weak. If it is too slow, the cheap fix is to
drop `loso` to `StratifiedGroupKFold(n_splits=10)` first and run full LOSO once at the end.

## D16 — Two machines: this laptop (CPU-only) and a desktop with an AMD GPU

> **Status: moot after D19.** The whole study is 20 minutes on CPU, so there is nothing for
> the GPU to accelerate. The GPU question is answered by irrelevance, not by `rocminfo`. Kept
> because the reasoning about what owning the card does and does not settle still applies to
> the PTB-XL and raw-signal arms.

**Recorded, consequences deliberately deferred.** The hardware envelope in D3 describes the
laptop. The user's desktop has an AMD GPU, so "no GPU anywhere" was wrong.

What it does **not** change: the primary result. 190 features, ~30k epochs, linear model —
CPU is adequate, and a GPU would only make a weak model finish sooner. D7 stands: a complex
model would confound the split measurement that is the whole point.

What it **does** change:

- **D1's deferral reason for PTB-XL weakens.** PTB-XL was set aside partly because its
  headline baselines (resnet1d_wang, inception1d) want GPU hours. On the desktop that arm
  becomes viable, and PTB-XL's patient-overlap leak is the same finding with 21,799 records
  instead of 88 subjects — far more statistical room.
- **A raw-signal arm becomes feasible** (EEGNet or similar on the 500 Hz epochs). Still
  optional and still not the headline.
- Nothing about *feasibility* is settled by owning the card. **UNVERIFIED:** GPU model, VRAM,
  gfx target, driver stack. AMD support is a per-chip question, not a vendor question —
  recent ROCm builds cover a whitelist of CDNA/RDNA chips, and consumer RDNA2 usually needs
  `HSA_OVERRIDE_GFX_VERSION=10.3.0` to run at all. PyTorch ships Linux ROCm wheels; the
  Vulkan route is not a serious option for this work.

Check on the desktop before planning anything around it:

```bash
rocminfo | grep -E "Name:|gfx" | head -20   # chip + gfx target
rocminfo | grep -i "vram\|memory"          # VRAM
pip index versions torch 2>/dev/null | head  # is a rocm build available for this distro
```

**Decision:** keep the CPU linear baseline as the primary and reproducible path. If GPU work
happens, it is a second arm with its own row in `outputs/`, never a replacement — and the
comparison must be naive-vs-honest splits on *both* machines before any number is quoted.

Moving the project to the desktop needs no porting work: Python + a 2.1 GB download, so
`git clone` plus `src/run_all.sh` is the whole migration (timed and made resumable in D17).

---

## D17 — The full run is a ~2 h CPU job; make it resumable instead of buying hardware

Trigger: the user asked to run the project on the desktop (32 GB, RX 5700 8 GB) but is on the
x260 laptop and cannot switch now. Measured on the laptop before changing anything:

| step | measured | full 88 subjects |
|---|---|---|
| features, 3 subjects | 11.4 s (≈4 s/subject) | ~6 min |
| one logistic fit, 2.4k rows | 3.2 s, 115–129 lbfgs iters | — |
| one LOSO fold, 2.6k rows | 2.6 s | ~26 s/fold × 88 ≈ 38 min/task |
| 9-subject smoke, 3 protocols | 52 s | — |

Estimated ~40 min/task, ~2 h for the three tasks on this 4-core laptop, 20–30 min on a
desktop with more cores (**ESTIMATE, unverified** — the full-set fit may need more
iterations than the smoke run). Memory is flat: one subject's raw data (~45 MB) at a time.

**Decision:** the run must survive being killed, and parallelism belongs where it costs
nothing, not where it changes results.

- `features.py`: one cached table per subject in `data/cache/<sub>.csv`, atomic write via
  `.part` + rename, `--jobs N` processes. Verified: 3 subjects, `--jobs 2` produces a file
  byte-identical to the serial run, and a second run reads the cache in 1.7 s.
- `baseline.py`: writes `protocols_<task>.partial.json` after each protocol, so a kill
  during LOSO keeps the cheap protocols. `--protocols` runs a single protocol.
- `run_all.sh`: `JOBS`/`TASKS` env vars, BLAS pinned to 1 thread inside feature workers
  (avoid oversubscription), full cores for the fits, and a task whose JSON is newer than
  `features.csv` is skipped.

**Rejected:** subsampling epochs to make LOSO faster (changes the quantity being measured);
moving the model to torch/ROCm to use the RX 5700 (the model is the control, D7 — a faster
weak model measures nothing new, and gfx1010 is outside ROCm's supported list); buying
nothing, since the laptop already finishes.

Consequence for the writeup: the "machine too weak" framing in D15 is retired. The blocker
was wall-clock patience, not capability. Runbook: `RUNBOOK.md`.

**Amended by D18 (same day):** the runtime estimate above was made before folds were
parallelised and is now superseded. Measured: 51 subjects of features in 142 s (`--jobs 4`),
51-subject LOSO in 195 s (`--jobs 4`). Full 88-subject run: ~7–8 min per task, ~20 min for
three tasks, on this laptop. It is not an overnight job at all.

---

## D18 — Fold-parallel scoring, and a CI bug that only bites the full set

Two changes made while preparing the desktop run; both were found by running at 51 subjects.

**1. Folds are independent, so score them in parallel.** `baseline.py --jobs N` maps folds
onto loky workers with `inner_max_num_threads=1` (a multithreaded lbfgs per fold would only
contend). Measured, 51 subjects / 20,791 rows:

| protocol | serial | `--jobs 4` | speedup |
|---|---|---|---|
| `naive_epoch` (5 fits) | 114 s | 19 s | 6.0× |
| `loso` (51 fits × ~25 s) | ~21 min (extrapolated) | 195 s | ~6.5× |

Rejected: loosening `tol` or subsampling epochs to buy speed — both change the number being
measured, which is the one thing this project cannot trade away.

**Determinism:** pooling order is preserved, so metrics agree to 4 decimals across thread
counts; the difference shows up in the bootstrap's 4th decimal (e.g. `[0.8493, 0.8633]` vs
`[0.8495, 0.8632]`) because BLAS summation order changes the last bits of a probability.
Results are reproducible to ~1e-3, not bit-identical across thread counts. Say that, do not
claim bit-reproducibility.

**2. `subject_balanced_acc_ci95` was a bootstrap of the wrong statistic.** It resampled the
pooled per-subject correctness — that is an interval for plain accuracy. With the balanced
3-per-class smoke design accuracy and balanced accuracy coincide (0.4444 = 0.4444), so the
bug was invisible there. At the 51 subjects downloaded at that point (36 AD / 3 FTD / 12 CN —
not balanced at all) the report was `subject_balanced_acc 0.4907, ci95 [0.5882, 0.8431]` — an
interval that excluded the estimate it was supposed to bracket. Now bootstrapped **within each class**, resampling
subjects and averaging per-class recalls: `0.4907, ci95 [0.3889, 0.5926]`. The smoke table in
`README.md` is unaffected numerically (balanced design), but any unequal-class run before
this fix has a wrong CI, not a wrong point estimate.

**3. Guard:** LOSO now refuses to run if any class has <2 subjects (that fold loses the class
entirely and lbfgs raises mid-run), with a message pointing at the cheap protocols.

---

## D19 — The full run: results, and one claim withdrawn

Trigger: 24-core / 32 GB desktop available. 2.83 GB download, no GPU needed, **under 20
minutes wall-clock** for all three tasks — against the ~2 h extrapolation in D17. That
extrapolation was not wrong about the work, only about the machine. Everything in D17–D18
(resumability, fold parallelism, the within-class CI fix) worked as designed; every CI below
brackets its own point estimate, which is the check D18 exists to force.

**Measured, 88 subjects, 35,166 epochs, 190 features, chance 0.333:**

| protocol | epoch bal. acc | epoch AUC | subject bal. acc | 95 % CI |
|---|---|---|---|---|
| naive_epoch (leaky) | 0.7101 | 0.8735 | 0.9180 | [0.8545, 0.9700] |
| group_5fold | 0.5276 | 0.6987 | 0.6315 | [0.5340, 0.7298] |
| loso | 0.5267 | 0.7034 | 0.5733 | [0.4735, 0.6773] |

AD-CN (65 subjects): leaky 0.9550, grouped 0.8338, LOSO **0.8305** [0.7337, 0.9172].
FTD-CN (52 subjects): leaky 0.9655, grouped 0.7571, LOSO **0.7271** [0.5966, 0.8441].

The headline survives: **+0.345** subject-level, **+0.183** epoch-level for the 3-class task.
The interesting part is what the larger sample did to the *details*.

**Withdrawn: "the leak looks like perfection."** At 51 subjects the pooled subject-level
score for the leaky protocol read 1.000, and that number (with AUC 1.000 on the microarray
side) was doing rhetorical work: *leakage shows up as suspicious perfection, not as a modest
inflation*. At 88 subjects it reads **0.918** — no longer perfect, and no longer usable as
the tell. What replaces it is better: the leak's size does not hinge on one misclassified
subject, and it is not concentrated in one class.

**New, and the strongest thing in the project: per-class recall (3-class, subject level).**

| class | leaky | grouped | LOSO |
|---|---|---|---|
| AD (36) | 0.944 | 0.667 | 0.639 |
| FTD (23) | 0.913 | 0.435 | **0.391** |
| CN (29) | 0.897 | 0.793 | 0.690 |

The leak lifts every class and lifts **FTD most** — the class the honest protocol cannot do
(0.391: 14 of 23 FTD subjects wrong, mostly called AD). This kills the comfortable reading
that "the honest protocol is just a weaker model": a genuinely weaker model would do worst
where the honest one does worst, and instead the leaky protocol is *best* exactly there. The
model is not detecting FTD; it is recognising the subject, and FTD subjects get recognised
along with everyone else.

**Also refuted, by a figure that had to be redrawn.** The first draft of
`figures/fig-class-recall.png` plotted per-subject `p(true diagnosis)` and was titled "the
leak is confidence, not just accuracy". The data refused the title: mean p(true) moves only
0.48 → 0.61, and the two distributions overlap at every quantile. **The leak lives in the
argmax, not in the margin.** The panel survived as the mechanism view; the title moved to the
per-class recalls. Recorded because the rejected version was more satisfying to write.

**Code changes in this session, all verified not to move a published digit:**

- `baseline.py` now writes `outputs/subject_scores_<task>.csv` — one row per subject per
  protocol with pooled probabilities, argmax, epoch count and correctness. The aggregate JSON
  cannot support a per-subject figure; this can, and it makes one subject's contribution
  inspectable without re-running anything.
- `baseline.py` no longer spells out `C=1.0`, which is the scikit-learn default: identical
  model, minus the `FutureWarning` that 1.10 emits for the deprecated `C`. All three tasks
  were re-run afterwards and every point estimate matched to 4 decimals.
- `src/figures.py` (new) draws both figures from files already on disk — no model re-fit.
- `RUNBOOK.md` rewritten from "how to finish this" into "how it was finished and how to redo
  it", including the wart that `protocols_<task>.partial.json` is written but never read.

**Not verified, stated plainly:** the 88-subject numbers exist on one machine only.
`--jobs 16` versus `--jobs 10` reproduced every point estimate, which supports D18's claim
that fold parallelism does not touch results, but nothing here is evidence of cross-machine
reproducibility — the earlier laptop run stopped at 51 subjects, so it is a different `n` and
not a comparison.

## D20 — Citation audit: the "literature is inflated" premise was wrong, and what replaced it

Trigger: D19 produced real numbers, so the two literature figures this project leaned on
became checkable. Both were checked. Both went against the project's framing.

**Verified, primary source (full text read):** Miltiadous et al., *Data* 2023, 8(6):95,
DOI 10.3390/data8060095, §3.3.2 and Tables 2–3. Validation is **LOSO** — "all the epochs of
one subject are left out as the test set" — and the features are 4 s epochs with 50 % overlap,
Welch PSD, **five relative band powers per epoch** (delta, theta, alpha, beta, gamma), i.e.
nearly the same feature family as this repo, collapsed across channels instead of per channel.

| task | LightGBM | SVM | kNN | MLP | Random Forest |
|---|---|---|---|---|---|
| AD-CN | 76.43 % | 73.14 % | 71.23 % | 73.12 % | **77.01 %** |
| FTD-CN | 72.43 % | 70.14 % | 67.34 % | 73.12 % | 72.01 % |

**Verified, primary source (full text read):** Miltiadous et al., IEEE Access 11 (2023)
71840–71858, DOI **10.1109/ACCESS.2023.3294618** — note this corrects the DOI in the earlier
open item, and the first version of this audit only had the abstract. Tables V–VII, read from
the author PDF:

| AD-CN, LOSO | ACC | | FTD-CN, LOSO | ACC |
|---|---|---|---|---|
| DICE-net | **83.28 %** | | DICE-net | **74.96 %** |
| LightGBM | 76.28 % | | SVM+PCA | 70.93 % |
| XGBoost | 75.53 % | | MLP | 69.98 % |
| SVM+PCA | 73.75 % | | XGBoost | 69.22 % |
| MLP | 73.69 % | | LightGBM | 69.13 % |
| PCA-kNN | 72.52 % | | PCA-kNN | 67.80 % |

Two details that matter more than the headline: their raw-EEG deep nets (EEGNet,
EEGNetSSVEP, DeepConvNet, ShallowConvNet) score **41–54 % under LOSO** — the same protocol,
worse than chance for two of the four; and their early stopping uses **6 randomly held-out
subjects** as a validation set, which is a mild selection leak of its own (those subjects can
appear in LOSO test folds). Neither changes the 83.28 %, but both belong in the note before
this number is quoted at anyone.

One dataset-version wrinkle: the *Data* paper cites **v1.0.2** of ds004504, while this repo
downloads **v1.0.9**. Same 88 subjects and same participants table, but a comparison against
a published number should say which revision it was computed on, and ours is v1.0.9.

**Verified, primary source (full text read):** Miltiadous et al., *Diagnostics* 11(8):1437,
2021, DOI 10.3390/diagnostics11081437 — the origin of the "~96 %" figure, and the correction
to what D20's first draft said. It uses **28 of these 88 subjects** (10 AD / 10 FTD / 8 CN),
5 s epochs, 137 features, and deliberately compares **10-fold CV against
leave-one-patient-out** on the same data. Results, in the authors' own words: 10-fold gives
"above 90 %" for almost every classifier, with **kNN at 96 %**; leave-one-patient-out gives
**78.5 % (decision trees) / 77 % (random forests)** for AD-CN and 86.3 % for FTD-CN. Their
conclusion: the k-fold numbers are inflated "by the fact that epochs of the same subject were
both in the test set and the training set", so leave-one-patient-out is "the most trustworthy"
of the two, and "k-fold cross validation is not the optimal method for classifying epoched
datasets of EEG signals at this case".

So the ~96 % is not unattributed folklore — it is a **measured, published epoch-level 10-fold
result on this cohort, published alongside the subject-wise number that contradicts it, by
the same authors, in the same paper.** D20's first draft said no source for a ~96 % could be
found; that was wrong, and the reason it was wrong is instructive: the two papers carrying the
dataset's own name were checked, and the number lived in a third paper that predates them.

**DICE-net states the mechanism independently**, in its introduction: it criticises
"reporting of extremely high-performance results because of biased testing due to the
inclusion of same-subject data on training and test set by using k-fold validation on epoched
and overlapping data". The measurement in this repo is that sentence, quantified, on the same
data, with the same answer.

**What this changes.** D2's angle was "the literature is a validation artifact". On this
dataset that is too broad: every paper we can check reports LOSO, and one of them wrote a
section about why k-fold on epochs is the wrong tool. The angle that survives is narrower and
better supported — the number a *pipeline* produces is a choice, and the same cohort yields
both 96 % and 78 % depending on it:

> On ds004504 the subject-respecting numbers cluster at 71–78 % (classical) and 83 %
> (deep, multi-feature), and a 190-feature logistic regression reaches the top of that range
> (83.08 %) with no deep learning. The epoch-level numbers — 90 %+, kNN 96 % in 2021, 95.4 %
> here — are reproducible on demand by shuffling epochs across folds. The literature is not
the problem; the default `cross_val_score` is.

What this session actually lost: the "gotcha", again. What it gained: an independent
reproduction of a documented self-correction in the field, and the per-class result neither
paper reports (FTD recall 0.391 honest vs 0.913 leaky), which no literature figure here would
have surfaced.

## D21 — A study notebook, and the control that was missing

Two additions after the run, both requested by "I want to read everything to study this".

**`notebooks/eeg.ipynb`** — the narrative version, in the same spirit as the sibling microarray
repo's `notebooks/ovarian.ipynb` (that repo had one and this one did not, which is why the
asymmetry was worth fixing). It is committed **executed**, so it reads without running anything,
and it is written to teach rather than to report: each section explains a concept (balanced vs
plain accuracy, pooled out-of-fold scoring, balanced-accuracy intervals, the permutation null)
and then demonstrates it on this data.

Two design choices worth recording:

- **It recomputes the cheap protocols live and asserts agreement with `outputs/*.json`** (tolerance
  5e-5). Both protocols matched to 4 decimals on execution (`delta +0.0000`). A notebook that
  merely re-prints committed numbers is a screenshot; one that checks them is an instrument, and
  a drifted environment now fails loudly.
- **LOSO is replayed, not recomputed, by default** (`RECOMPUTE_LOSO = False`). 88 folds is ~6
  minutes; the flag documents the cost and how to pay it. This is a reading artifact, not a
  substitute for `src/baseline.py`.

**The control the repo was missing: a subject-level label shuffle.** Every honest number here
was reported with an interval but without a null, so "0.632" was a number, not yet a finding.
Shuffling the diagnosis across subjects (one label per subject, reassigned) and re-running
`group_5fold`:

| | subject-level balanced accuracy |
|---|---|
| real labels | **0.632** |
| shuffled labels, 5 permutations | mean **0.334**, sd 0.072, range 0.263–0.436 |
| chance, 3 classes | 0.333 |

Recorded in `outputs/control_shuffled_labels.json`, produced by notebook §7 in ~95 s. **Five
shuffles is a sanity check and is labelled as one everywhere it appears** — it is not a p-value,
and the honest sentence is "far outside a 5-permutation null", not "p < 0.05". The microarray
repo does the full 200-permutation test because 43 samples make it affordable; 88 LOSO folds do
not.

Note what the control deliberately does **not** test: the leaky protocol. Subject-level shuffling
destroys the subject→diagnosis association the leak feeds on, so a leaky run on shuffled labels
also collapses — leakage is invisible in a null built from noise, which is exactly why it
survives review.

**Execution note for this machine.** Two crashes (X session, then a hard reset) killed
`jupyter nbconvert --execute` mid-run, twice, losing all outputs each time because nbconvert
writes the notebook only at the end. The fix was a ~60-line runner using `nbclient`'s
`execute_cell` that flushes the notebook after **every** cell, so a crash costs one cell and a
re-run resumes at the first cell without outputs. It lives outside the repo (`~/nb_run.py`) and
is not part of the deliverable, but the lesson generalises: **long notebook executions on an
unstable box need checkpointing per cell, not per notebook.**

## D22 — Figures in the blog palette, two themes, no changed numbers

Trigger: "make the charts look like the check-digit article charts, and make the code more
legible". Both figures were drawn in stock matplotlib (a `Blues` colormap for the protocols,
three unrelated hexes for the classes, all four spines, framed legends) and shared nothing with
the rest of the writing.

**Decision: one token table, two themes, taken from `fugu.cafe/css/style.css`.** The `light`
values are the latte pair (`#f6eee2` surface, `#2a1e16` ink), `dark` the espresso pair
(`#17110d`, `#eadccb`), with muted, grid and the accent hues copied as well. The same hexes the
`checkdigit-vision` charts use, so these can be dropped into an article beside those without a
second skin. Every colour now lives in `THEMES` at the top of `src/figures.py` and nowhere else:
measured after the rewrite, 20 hex literals in the table and **0** below it, against 9 scattered
inline colours before (`"white"`, `"0.25"`, `"0.85"`, `plt.cm.Blues(...)`).

Three choices inside that:

- **Panel (a) colours protocols, panel (b) colours classes**, so the two encodings must not share
  hues. Protocols take blue, orange, aqua (honest gets the article's pipeline colour, leaky gets
  the alarm colour); classes take purple, teal, olive from the syntax tokens.
- **The topography map is blue → page surface → orange**, not `RdBu_r`. Zero becomes the page
  colour, so the panel sits on the page instead of looking pasted onto it.
- **SVG per theme, PNG only for light.** The blog embeds static SVG (its CSP allows no external
  scripts or inline styles), while this README, the report and the notebooks embed PNG. `save()`
  writes `*-light.svg`, `*-dark.svg` and the light `.png` in one pass.

**What did not change: every number.** Both panels read the same files as before
(`outputs/subject_scores_<task>.csv`, `data/features.csv`), aggregate subjects before differencing,
keep the shared colour limit across the five bands, and keep the chance line in the legend rather
than on the axes for the reason already recorded in the code. `src/figures.py` grew from 204 to
279 lines, all of it comments, helpers and the token table.

One cosmetic consequence worth stating so it is not misread: with `vmax` set by delta, the beta
and gamma topography panels look flat. That is the honest scale for comparing bands side by side,
not five stretched panels saying each band has an effect. The README says so next to the figure.

Propagated to: the two `figures/*.png`, the four new SVGs, the copies in
`../leakage-study-report/figures/fig-eeg-*.png`, and the single embedded PNG inside both study
notebooks (replaced by hand, hash-checked, so no cell had to be re-executed).

## D23 — Does a heavier model shrink the leak? Five configurations, same answer

Trigger: compare single models and soft-voting blends under the same three splits, to test
whether the +0.345 gap in D19 is a weakness of one estimator or a property of the split.
`src/benchmark.py` runs `logreg` (the D7 estimator), a regularised random forest (300 trees,
`max_depth=5`, `min_samples_leaf=20`), a regularised xgboost (80 rounds, `max_depth=2`,
`reg_lambda=10`, `min_child_weight=50`), and two 50/50 probability blends of `logreg` with each
tree model. Subject level, 88 subjects, chance 0.333, sorted by LOSO:

| model | naive_epoch | group_5fold | loso | delta | loso FTD recall |
|---|---|---|---|---|---|
| `xgb_reg` | 0.7930 | 0.5250 | 0.6090 | +0.1840 | 0.4783 |
| `ens_logreg_xgb` | 0.8943 | 0.5940 | 0.5985 | +0.2958 | 0.3913 |
| `logreg` | 0.9180 | 0.6178 | 0.5733 | +0.3447 | 0.3913 |
| `ens_logreg_rf` | 0.9035 | 0.6108 | 0.5633 | +0.3402 | 0.3478 |
| `rf_reg` | 0.7618 | 0.5223 | 0.5536 | +0.2082 | 0.3043 |

**The gap is not the model's.** Delta stays between +0.1840 and
+0.3447, and no configuration reaches 0.61 honestly. Model choice moves the
leaky column 0.156 and the honest column 0.055, so under the leak the ranking is mostly a
ranking of memorisation capacity. The two ensembles do not help: `ens_logreg_rf` is worse than
both its parts, and McNemar on the 88 paired LOSO decisions against `logreg` gives p = 1.00 for
the forest blend and p = 0.73 for the xgb blend. FTD remains the class nobody does, recall
0.3043 to 0.4783 against 0.690 to 0.793 for CN.

Two checks that the benchmark measures the same thing as `src/baseline.py`:

- `logreg` LOSO subject balanced accuracy is **0.5733**, exactly the committed value in
  `outputs/protocols_3class.json`. LOSO folds are deterministic and so is the solver, so it has
  to be identical, and it is.
- `group_5fold` is **0.6178** here against 0.6315 in D19, and the difference is expected: the
  benchmark follows the requested spec with `StratifiedGroupKFold(n_splits=5)` and no shuffle,
  while `baseline.py` passes `shuffle=True, random_state=0`. Same protocol family, different
  partition.

**Threading is the whole cost of this benchmark, and the naive setup is a trap.** Measured per
fit on the full table with 24 cores: logistic regression 64 s at 24 BLAS threads and 16 s at
one, random forest 4 s at 24 threads. So `logreg` wants folds in parallel with one thread each,
and the tree models want their own threads with folds sequential. Trying it globally (8
fold-workers, each holding 24 internal threads) oversubscribed the box and did not finish LOSO
in 16 minutes. The default is now `--jobs 8` with that per-model choice, and LOSO runs in
logreg 301 s, rf_reg 387 s, xgb_reg 100 s (base models, `loso_seconds` in the
JSON). The earlier 40-minute attempt also showed that a run with no per-matrix checkpointing
loses everything when the box reboots, so every `(model, protocol)` probability matrix is now
cached as `.npy` in `outputs/benchmark_cache/` and `--force` recomputes.

Dependencies: `xgboost==3.4.1` and `statsmodels==0.15.0` are now installed and pinned. Both stay
optional at import time, so the script still runs without them (the two xgb models are skipped,
and McNemar falls back to scipy's exact binomial test, which is the same test).

## D24 — A second representation: Riemannian tangent space, same ceiling

Trigger: after D23 showed that changing the estimator does not move the honest number, test a
different representation. The 190 band-power features are per channel and per band, so they
discard the phase relation between channels; a covariance matrix keeps it.

**Method** (`src/riemannian.py`):

- one 19 x 19 OAS covariance per epoch, same 4 s / 2 s epoching as `features.py`, with the
  epoch counts asserted against `data/features.csv` so a row cannot get the wrong label;
  cached per subject in `data/cov/` (49 MB, gitignored, 52 s to build for 88 subjects);
- `TangentSpace(metric="riemann")` fitted on the training rows of each fold only, flattened to
  19 * 20 / 2 = 190 features, then the D7 classifier (`StandardScaler` and
  `LogisticRegression(C=1, class_weight="balanced")`);
- the reference mean is refitted per fold. Fitting the tangent space once on all epochs would
  be an unsupervised leak: every test epoch would contribute to the point it is described
  relative to.

**Measured, 88 subjects, 35,166 epochs, subject level, chance 0.333:**

| model | naive_epoch | group_5fold | loso | delta | loso AD | loso FTD | loso CN |
|---|---|---|---|---|---|---|---|
| `riemannian_ts` | 0.9577 | 0.6035 | 0.5975 | +0.3602 | 0.5556 | 0.4783 | 0.7586 |
| band-power `logreg` (D19) | 0.9180 | 0.6315 | 0.5733 | +0.3447 | 0.6389 | 0.3913 | 0.6897 |

LOSO interval for the tangent space: [0.4972, 0.6935] (within-class bootstrap,
D18). McNemar on the 88 paired LOSO decisions against the band-power logistic regression: both
correct 38, tangent space only 15, band power only 14, neither 21, **p = 1.0000**.

Three readings:

- **The ceiling holds across representations, not only across estimators.** 0.5975
  against 0.5733, 15 decisions one way and 14 the other. Together with D23 this is now
  a statement about the cohort and the feature budget, not about one pipeline.
- **The leak is larger, not smaller.** 0.9577 leaky against
  0.5975 honest, delta +0.3602, the biggest of anything measured here. Covariance carries
  subject identity (impedance, electrode geometry, session) more strongly than band power does.
  That leaky number is also the closest in this repo to the published 95 to 96 %.
- **It buys FTD and pays in AD.** FTD recall 0.4783 against 0.3913, the best FTD figure in the
  study, at the cost of AD 0.5556 against 0.6389. The confusion matrix has 9 AD called FTD
  and 9 FTD called AD. The aggregate hides that trade completely, which is the argument of D19
  restated at the level of a representation.

**Cost.** Covariance cache 52 s; evaluation naive 22 s, group 21 s, LOSO
283 s over 8 workers (one fold is 25 s: about 16 s for the logistic fit and 9 s for the Riemannian
mean and tangent mapping). `pyriemann==0.12` added to the requirements.

## Open items

1. ~~**Full-set numbers**~~ — **done, D19.** The README now quotes 88-subject results only.
2. ~~**No figures yet**~~ — **done.** `src/figures.py` draws both: per-class recall with the
   probability margin behind it (`figures/fig-class-recall.png`), and a descriptive AD−CN
   topography (`figures/fig-topography.png`). The first draft of the recall figure was titled
   "the leak is confidence" and the data refused it — see D19.
3. ~~**The 96 % citations are snippet-only.**~~ — **resolved, D20, and the first reading was
   wrong in a useful way.** No source exists for a ~96 % number under a *subject-respecting*
   split on ds004504, and DICE-net reports 83.28 % AD-CN under LOSO, not 96 %. But the ~96 %
   is not folklore either: it is Miltiadous et al. 2021 (*Diagnostics* 11(8):1437), **10-fold
   CV over epochs on 28 of these 88 subjects**, whose own leave-one-patient-out numbers in the
   same paper are 77–78.5 %. The premise narrows to "the pipeline decides the number" — see D20.
4. ~~**Dataset paper's 71–77 %** is quoted second-hand~~ — **verified.** *Data* 2023, 8(6):95,
   Tables 2 and 3, read from the full text: AD-CN LOSO 71.23–77.01 %, FTD-CN LOSO
   67.34–73.12 %. The measured numbers here (83.08 % and 73.08 % plain accuracy, subject
   level) sit at the top of and inside those ranges respectively.
5. ~~**Desktop GPU unverified**~~ — moot, D19. Do not install ROCm for this project.
6. **FTD is underpowered** (23 subjects, one class of three). The run now exists with
   intervals: FTD-vs-CN LOSO subject-level 0.727 [0.597, 0.844], and in the 3-class task FTD
   recall is 0.391 (14 of 23 wrong, mostly called AD). The interval is wide and the class is
   small, but the direction is not ambiguous: FTD is the hard comparison, and it is what a
   better feature set should be judged on.
7. **The null is 5 permutations, not 200** (D21). Enough to show the honest protocol is not
   finding structure in noise; not enough to quote a p-value. If this study is ever written up
   properly, that is one of the two things to spend compute on (the other being FTD features).

8. **The benchmark covers the 3-class task only** (D23). The two binary comparisons still rest
   on the single logistic regression. Adding `--task` to `src/benchmark.py` is the cheap fix if
   the ensemble result ever needs to be quoted for AD-CN or FTD-CN.

9. **Band-restricted covariances are untested** (D24). The broadband matrix is dominated by
   delta power. Alpha (8-13 Hz) or delta covariances are the obvious next representation, and
   the one place where the FTD trade might improve.

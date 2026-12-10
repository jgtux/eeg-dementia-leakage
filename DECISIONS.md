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

Chosen: quantify how much reported accuracy is produced by splitting epochs while
ignoring that one patient contributes hundreds of them.

**Rejected:** training a better classifier. Reasons — (a) with n=88 a higher number is not
evidence, (b) the published 96% figures were produced *by* the leak, so competing with
them on their terms is unwinnable and uninformative. Framing it as a measurement means a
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

Each subject is **one 24 MB `.set`, data inline**. There is no `.fdt` sidecar — requesting
one 404s. The brief's "~5 GB" estimate was ~2.4× too high.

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

## D14 — Repository: public, MIT code, CC0 data, no data committed

Matches the portfolio purpose. `data/raw/` (2.1 GB) and `data/features.csv` are gitignored
and regenerated by `src/download.py` + `src/features.py`. Laptop's existing convention:
each project keeps its own `.venv`.

## D15 — Full 88-subject run deferred (not abandoned)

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
`git clone` plus `src/run_all.sh` is the whole migration.

---

## Open items

1. **Full-set numbers** — blocked on D15. Nothing in the README should be promoted past
   "smoke test" until this runs.
2. **No figures yet.** Alpha/theta topographies and the per-subject probability
   distribution are the two plots this project needs; neither exists.
3. **The 96% citations are snippet-only.** Before any comparison table is published, open
   Miltiadous et al., IEEE Access 2023 (DICE-net) and extract the real protocol — if their
   96% comes from a subject-respecting split, this project's premise weakens and D2 has to
   be revisited.
4. **Dataset paper's 71–77%** is quoted second-hand from the `ReferencesAndLinks` entry, not
   read from *Data* 2023, 8(6):95. Read it before quoting.
5. **Desktop GPU unverified** (D16) — model, VRAM and gfx target unknown; do not plan a GPU
   arm until `rocminfo` has been run on that machine.
6. **FTD is underpowered** (23 subjects, one class of three). Any FTD-specific claim needs
   the `--task ftd-cn` run plus intervals.

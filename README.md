# How much of the EEG dementia-classification literature is a validation artifact?

A measured answer on one public dataset: **OpenNeuro [ds004504](https://openneuro.org/datasets/ds004504)** —
88 resting eyes-closed EEG recordings from AHEPA University Hospital, Thessaloniki
(36 Alzheimer's, 23 frontotemporal dementia, 29 healthy controls), 19 channels, 500 Hz.

The same features and the same classifier are scored three ways. Epoch level splits
ignore the fact that one patient contributes hundreds of epochs:

| protocol | what it does | subject-level balanced acc |
|---|---|---|
| `naive_epoch` | StratifiedKFold over epochs, subject ignored | ~1.00 |
| `group_5fold` | StratifiedGroupKFold, group = subject | 0.56 |
| `loso` | LeaveOneGroupOut, group = subject | 0.44 |

*(smoke test, 9 subjects — the full 88-subject run is pending, see [Status](#status))*

That gap is the point. The dataset's own paper reports **71–77%** (AD vs CN) under a
leave-one-subject-out protocol, while later deep models on the same 88 subjects report
**up to ~96%**. The naive number reproduces the optimistic literature, and the honest
number does not — on band-power features that a logistic regression can read.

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

Smoke run, 9 subjects (3 per class), 2,985 epochs, 190 features.
Command: `python src/baseline.py --task 3class`. Serial run: `--jobs 4` reproduces these
to the fourth decimal only (BLAS summation order; `DECISIONS.md` D18).

```
   protocol  n_folds  epoch_balanced_acc  epoch_auc_macro  subject_balanced_acc subject_balanced_acc_ci95  n_subjects
naive_epoch        5              0.9642           0.9943                1.0000                [1.0, 1.0]           9
group_5fold        5              0.4426           0.6464                0.5556          [0.2222, 0.8889]           9
       loso        9              0.4211           0.6332                0.4444          [0.1111, 0.7778]           9

leak (naive_epoch minus loso, subject-level balanced acc): +0.556
leak (naive_epoch minus loso, epoch-level balanced acc):   +0.543
```

Nine subjects is not a result — it is a pipeline check, and the wide interval on `loso`
says so. The direction is what matters: an epoch-level split hands the model a
subject-recognition task and it wins it outright.

Full 88 subjects is produced by `src/run_all.sh`; outputs land in
`outputs/protocols_{3class,ad-cn,ftd-cn}.{csv,json}`. **Not yet run on the full set** — see
Status.

## Status

**Pending: the full-set numbers.** The run was stopped partway on 2026-12-10 (48 of 88
subjects downloaded, features and protocols not run on the full set) because the machine
is 8 GB / CPU-only and the 88-fold LOSO is the expensive part. Everything committed here
runs; the only numbers it contains are the 9-subject smoke results above, labelled as such.

Resume with:

```bash
./src/run_all.sh   # skips downloaded subjects, cached features, and finished tasks
```

Measured while preparing the desktop run (4-core laptop): 51 subjects of features in 142 s,
51-subject LOSO in 195 s with `--jobs 4`, so the full run extrapolates to **~7–8 min per task,
~20 min for all three**. The pipeline needs no GPU and ~45 MB of RAM at a time. Making the
run resumable turned up a CI bug that only appears with unequal class sizes (`DECISIONS.md`
D18): `subject_balanced_acc_ci95` now bootstraps within class. See [`RUNBOOK.md`](RUNBOOK.md)
for the desktop procedure. No number here is a result until `n_subjects` is 88.

`DECISIONS.md` records why each choice here was made, what was rejected, and which claims
are still unverified.

## What this does not show

- It is not a claim that EEG cannot detect dementia. 0.44 subject-level balanced accuracy
  from 190 band-power features and a linear model is a *baseline*, not a ceiling.
- It is not a replication of any specific paper's pipeline. Where a paper reports 96%, the
  honest comparison is only possible if their split is documented — that is the finding.
- FTD/AD separation is the hard comparison (23 and 36 subjects). `--task ad-cn` and
  `--task ftd-cn` isolate it.
- With n=88, every number here needs its interval attached. Reporting point estimates on
  this dataset is how the literature got into trouble.

## Reproduce

```bash
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python src/download.py --subjects 1 2 3 37 38 39 66 67 68   # 240 MB smoke set
.venv/bin/python src/features.py
.venv/bin/python src/baseline.py --task 3class

./src/run_all.sh    # everything: 2.1 GB download, ~88 subjects, 3 tasks
```

Hardware used: 8 GB RAM, CPU only, no CUDA. Peak memory is one subject's raw data
(~45 MB) because features are extracted per subject and only the epoch table is retained.

## Files

| path | what it is |
|---|---|
| `src/download.py` | snapshot-URL fetcher; records why the GitHub mirror does not work |
| `src/features.py` | epoching + Welch band power, one row per epoch, wide layout, per-subject cache |
| `src/baseline.py` | three split protocols, pooled OOF metrics, bootstrap CIs, parallel folds, per-protocol checkpoint |
| `src/run_all.sh` | download → features → three tasks, end to end, resumable |
| `RUNBOOK.md` | how to finish the full run elsewhere: setup, transfer, knobs, checks |
| `DECISIONS.md` | decision log: what was chosen, rejected, and still unverified |
| `outputs/` | protocol tables and JSON with feature names and per-protocol metrics |

Data is CC0; the code here is MIT.

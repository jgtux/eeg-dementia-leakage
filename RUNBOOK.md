# Runbook — finishing the 88-subject run on another machine

State: 48/88 subjects downloaded, **features and protocols never run on the full set**.
The only numbers in `outputs/` are the 9-subject smoke run. Everything below is about
turning that into the real result, whenever you are at the desktop.

Measured facts, not guesses (laptop x260, 4 cores — see `DECISIONS.md` D17–D18):

| step | cost |
|---|---|
| feature extraction | 51 subjects in 142 s (`--jobs 4`) → **~4 min** for 88, cached per subject |
| 51-subject LOSO | 195 s (`--jobs 4`) |
| extrapolated 88 subjects | **~7–8 min per task, ~20 min for the three tasks** |

The laptop already finished the honest protocols at 51 subjects (`subject_balanced_acc 0.4907`,
CI `[0.389, 0.593]`); the desktop run is about the missing 37 subjects, not about raw power.

The GPU and the 32 GB change nothing here: the pipeline is `sklearn.LogisticRegression`
on a 190-column table. **Do not install ROCm or torch for this project.** Peak RSS is one
subject's raw float64 (~45 MB); `features.csv` at 88 subjects is ~130 MB.

## 1. Get the code and the environment on the desktop

```bash
git clone <this repo> ~/eeg-dementia-leakage   # or rsync the directory, minus data/
cd ~/eeg-dementia-leakage
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## 2. Get the data — re-download, do not copy it

2.1 GB total, measured ~9.4 MB/s on the laptop's link ⇒ ~4 minutes. Copying 1.7 GB of
`data/raw/` over USB/SFTP is slower and can carry a truncated file. `download.py` skips
anything already present and writes `.part` then renames, so this step is always safe to
re-run.

```bash
.venv/bin/python src/download.py --all --workers 6
```

Only if the two machines are on the same LAN and you want to avoid the download:

```bash
rsync -av --info=progress2 ~/eeg-dementia-leakage/data/raw/ desktop:~/eeg-dementia-leakage/data/raw/
```

## 3. Run it

```bash
./src/run_all.sh
```

Knobs:

```bash
JOBS=12 ./src/run_all.sh              # cap worker processes (default: nproc)
TASKS="ad-cn" ./src/run_all.sh        # one task at a time
.venv/bin/python src/baseline.py --task 3class --protocols loso --jobs 8  # just the slow one
```

Everything logs to `outputs/run.log` and the terminal. Kill it at any point and run the
same command again:

- download → skips existing files;
- features → per-subject cache in `data/cache/`, so a re-run costs seconds;
- protocols → `outputs/protocols_<task>.partial.json` is written after **each** protocol,
  so dying inside LOSO keeps `naive_epoch` and `group_5fold`;
- a task whose JSON is newer than `features.csv` is skipped.

## 4. Check that the result is the full set

```bash
.venv/bin/python - <<'EOF'
import pandas as pd
df = pd.read_csv("data/features.csv")
print("rows", len(df), "subjects", df.subject.nunique(), "labels", df.label.value_counts().to_dict())
EOF
cat outputs/protocols_*.csv
```

Done means: **88 subjects** (not a row count — at 51 subjects the table already holds 20,791
rows, and epoch counts vary 150–600 per subject), and three CSVs each with a `seconds`
column. `df.groupby("label").subject.nunique()` should read `{AD: 36, FTD: 23, CN: 29}`, the
groups in `participants.tsv`. If `n_subjects` is lower, subjects are missing or
`participants.tsv` did not cover them — fix that before quoting any number.

## 5. What not to do

- Don't compare the 88-subject numbers to the smoke run; the smoke run's CI `[0.11, 0.78]`
  was the point.
- Don't report a point estimate without its `ci95` column — that is the paper's mistake.
- Don't add a GPU arm to "improve" numbers. A better model on the same split confounds the
  measurement (`DECISIONS.md` D7).
- Don't edit `README.md` results until the numbers exist here.

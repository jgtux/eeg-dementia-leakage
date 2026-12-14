# Runbook — the 88-subject run, done, and how to redo it

**State: complete (2026-12-13).** All 88 subjects downloaded, features extracted, and all
three tasks scored, on a 24-core / 32 GB desktop with no GPU. `outputs/protocols_{3class,
ad-cn,ftd-cn}.{csv,json}` hold the real results; `README.md` quotes only those. The 9-subject
smoke numbers this project started with are gone from the README — they were a pipeline
check, not a result, and keeping them beside real numbers only invites misquoting.

Nothing here is an estimate any more. Measured on the desktop, whole study from `git clone`
to three finished tasks:

| step | command | measured |
|---|---|---|
| download 88 × `.set` | `src/download.py --all --workers 8` | **397 s**, 2.83 GB (mean 32.2 MB, 12.3–51.7 MB) |
| features 88 subjects | `src/features.py --jobs 16` | **53 s**, 35,166 epochs, 131.2 MB CSV |
| 3-class: naive + grouped | 5 folds each | 21 s + 18 s |
| 3-class: LOSO | 88 folds, `--jobs 16` | **354 s** |
| AD-CN: LOSO | 65 folds, `--jobs 8` | 169 s |
| FTD-CN: LOSO | 52 folds, `--jobs 8` | 115 s |
| figures | `src/figures.py` | **3 s** |

Total: **under 20 minutes wall-clock, CPU only.** The laptop that started this project
(8 GB, 4 cores) was not too weak for the run — it was interrupted, and D15 recorded that as
"deferred, not abandoned". It was right: no hardware was bought and nothing was ported.

Two things the desktop made cheap and worth recording:

- `--jobs` above `nproc` buys nothing; folds are the parallel unit and 88 folds is the whole
  parallelism. 16 workers on 24 cores finishes 3-class LOSO in 354 s; 8 workers on the same
  task while two other tasks were also running took 418 s. Point estimates were identical in
  both, so the second number is scheduling, not statistics.
- Peak memory is one subject's raw float64 (~45 MB) per worker plus the epoch table; 16
  workers never exceeded a few GB. There is no memory argument for subsampling epochs.

---

## 1. Redo it from scratch

```bash
git clone <this repo> ~/eeg-dementia-leakage
cd ~/eeg-dementia-leakage
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
./src/run_all.sh          # download → features → three tasks, resumable at every stage
.venv/bin/python src/figures.py
```

`JOBS=8 ./src/run_all.sh`, `TASKS="ad-cn" ./src/run_all.sh`, and
`.venv/bin/python src/baseline.py --task 3class --protocols loso --jobs 8` are the useful
partial runs. Everything logs to `outputs/run.log` and the terminal.

## 2. What resumes, and one wart

- download → skips existing files, writes `.part` then renames, so a kill never leaves a
  truncated `.set`.
- features → per-subject cache in `data/cache/`; a re-run costs seconds.
- protocols → a finished task is skipped **by content, not by timestamp**: the check compares
  `n_subjects` in the JSON against `features.csv`'s subject count, so the 9-subject smoke
  results cannot survive into an 88-subject table.
- **Wart:** `outputs/protocols_<task>.partial.json` is written after each protocol "so dying
  inside LOSO keeps the cheap protocols", but nothing reads it back — a resumed run recomputes
  all three. It is a checkpoint no code consumes. Either wire it into `run_all.sh` or drop it;
  do not describe it as resume support until one of those happens. It is gitignored so it
  cannot be mistaken for a result.

## 3. Check that a result really is the full set

```bash
.venv/bin/python - <<'EOF'
import pandas as pd
df = pd.read_csv("data/features.csv")
print("rows", len(df), "subjects", df.subject.nunique())
print(df.groupby("label").subject.nunique().to_dict())
EOF
cat outputs/protocols_*.csv
```

Done means `88` subjects and `{'AD': 36, 'FTD': 23, 'CN': 29}`, not a row count — at 51
subjects the table already held 20,791 epochs, and epochs per subject range 150–600.

## 4. What not to do

- Don't compare the 88-subject numbers to the old 9-subject smoke run, and don't compare them
  to a 51-subject run either: different `n` is a different experiment, not a reproduction.
- Don't report a point estimate without its `ci95` column — that is the paper's mistake, and
  with n=88 the 3-class LOSO interval [0.474, 0.677] is wide enough to matter.
- Don't add a GPU arm to "improve" numbers. A better model on the same split confounds the
  measurement (`DECISIONS.md` D7), and the honest protocol already runs in 6 minutes.
- Don't quote the 96 %-style literature figures from memory: see D19 and the citation status
  in `DECISIONS.md` before any comparison table is published.

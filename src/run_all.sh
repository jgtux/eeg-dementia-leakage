#!/usr/bin/env bash
# Full reproduction: download -> features -> three leakage protocols.
# Writes outputs/run.log and outputs/protocols_{3class,ad-cn,ftd-cn}.{csv,json}
#
# Resumable at every stage: the download skips existing files, features are
# cached per subject, and a finished task is not recomputed. Kill it whenever;
# run the same command again. Measured on a 4-core laptop: features 4 min for
# 88 subjects, LOSO 3-4 min per task at 51 subjects, folded 4-6x by --jobs.
# Full three-task run: tens of minutes, not hours. See RUNBOOK.md.
#
#   JOBS=8 ./src/run_all.sh          # cap parallelism
#   TASKS="ad-cn" ./src/run_all.sh   # single task
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

JOBS="${JOBS:-$(nproc)}"
TASKS="${TASKS:-3class ad-cn ftd-cn}"
PY=".venv/bin/python -u"
LOG=outputs/run.log
mkdir -p outputs

log() { echo "$@" | tee -a "$LOG"; }

log "== download ($(date -Is)) =="
$PY src/download.py --all --workers 5 2>&1 | tee -a "$LOG"

# One process per subject: keep BLAS single-threaded inside each worker so
# JOBS processes do not fight over the same cores.
log "== features (jobs=$JOBS) ($(date -Is)) =="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  $PY src/features.py --jobs "$JOBS" 2>&1 | tee -a "$LOG"

# Skip a task only if its JSON was produced on the CURRENT feature table: a
# timestamp check would happily keep the 9-subject smoke results after the
# data grew to 88 subjects. Compare subject/epoch counts instead.
complete_for_current_data() {
  "$PY" - "$1" data/features.csv <<'EOF'
import json, sys
import pandas as pd
out, feat = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(out))
except Exception:
    sys.exit(1)
if {r["protocol"] for r in d["results"]} != {"naive_epoch", "group_5fold", "loso"}:
    sys.exit(1)
df = pd.read_csv(feat)
r = d["results"][0]
sys.exit(0 if r["n_subjects"] == df["subject"].nunique() else 1)
EOF
}

# The protocols fit one model at a time; folds run in parallel processes instead
# (measured: 51-subject LOSO 195 s parallel vs ~21 min extrapolated serial).
for task in $TASKS; do
  out="outputs/protocols_${task}.json"
  if [ -f "$out" ] && complete_for_current_data "$out"; then
    log "== skip baseline:$task (already computed on $(wc -l < data/features.csv) rows) ($(date -Is)) =="
    continue
  fi
  log "== baseline:$task ($(date -Is)) =="
  $PY src/baseline.py --task "$task" --jobs "$JOBS" 2>&1 | tee -a "$LOG"
done

log "== done ($(date -Is)) =="

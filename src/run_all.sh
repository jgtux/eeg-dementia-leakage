#!/usr/bin/env bash
# Full reproduction: download -> features -> three leakage protocols.
# Writes outputs/run.log and outputs/protocols_{3class,ad-cn,ftd-cn}.{csv,json}
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
PY=".venv/bin/python -u"

echo "== download ($(date -Is)) =="
$PY src/download.py --all --workers 5
echo "== features ($(date -Is)) =="
$PY src/features.py
for task in 3class ad-cn ftd-cn; do
  echo "== baseline:$task ($(date -Is)) =="
  $PY src/baseline.py --task "$task"
done
echo "== done ($(date -Is)) =="

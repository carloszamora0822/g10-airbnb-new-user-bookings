#!/usr/bin/env bash
# runs the whole analysis from the raw kaggle csvs in data/ (takes about 4 minutes)
# first time only: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
for STEP in 01_profile 02_features 03_patterns 04_models; do
  echo "== $STEP"
  $PY -I "src/$STEP.py" > "out/log_${STEP}.txt" 2>&1 || { echo "failed, see out/log_${STEP}.txt"; exit 1; }
done
echo "done! charts in out/figs, tables in out/tables, kaggle file in out/submission.csv"

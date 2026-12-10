#!/bin/bash
# Figgie ABH Stage A on the tsinghua-gpu free lane: pin (expert:dr must reproduce Stage B profits), then the CRN evals.
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/workspace/groups/grp39/.figgie_venv311/bin/python
W=${W:-8}
mkdir -p out/logs out/eval
$PY scripts/figgie_abh_pin.py --bundle out/belief/bundle.pt --stageB stageB --deals 100 --workers $W --out out/pin.json \
  > out/logs/pin.log 2>&1
grep -q '"total_differences": 0' out/pin.json || { echo "PIN FAILED"; exit 3; }
$PY scripts/figgie_abh_eval.py --bundle out/belief/bundle.pt --runs runs.txt --out out/eval --workers $W \
  > out/logs/eval.log 2>&1

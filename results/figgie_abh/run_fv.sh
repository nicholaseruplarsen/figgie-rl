#!/bin/bash
# No-learner swap (CRO triage): fixed FairValue trader fed the hand / DR / ABH-tracker / ABH-match belief.
# Pin first: BeliefFairValue on its own hand prior must replay plain FairValue (0 differences).
set -uo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/workspace/groups/grp39/.figgie_venv311/bin/python
W=${W:-8}
mkdir -p out/logs out/eval_fv
$PY scripts/figgie_abh_pin.py --bundle out/belief/bundle.pt --stageB stageB --deals 100 --workers $W --fv --skip-dr \
  --out out/pin_fv.json > out/logs/pin_fv.log 2>&1
grep -q '"total_differences": 0' out/pin_fv.json || { echo "PIN FAILED"; exit 3; }
$PY scripts/figgie_abh_eval.py --bundle out/belief/bundle.pt --runs runs_fv.txt --out out/eval_fv --workers $W \
  > out/logs/eval_fv.log 2>&1
touch out/eval_fv_all.done

#!/usr/bin/env bash
# T-7833 on a GPU box (never wsl2), from the synced repo with checkpoints/t5894/bc_h{128,512}_tclean.pt in place.
#   t7833_job.sh OUT gate OLD_DIR    tests, old/new pin, benchmark, BC h256/h1024, smoke, 3-update timing
#   t7833_job.sh OUT sp NAME SEED    one self-play run, then its eval
#   t7833_job.sh OUT c CELL SEED     one fast-C run, then its eval
# One GPU per job (CUDA_VISIBLE_DEVICES), 6 threads at most.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$1; MODE=$2; PY=${PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OMP_WAIT_POLICY=passive XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH="$PWD:$PWD/scripts"
mkdir -p "$OUT"
case $MODE in
gate)
  $PY -m pytest -q tests/test_c_env.py tests/test_c_engine.py tests/test_c_eval.py tests/test_jax_ppo.py tests/test_jax_env.py
  OLD=$3                                    # a checkout of 843b042, the code before this branch
  mkdir -p "$OLD/scripts/tests"; cp scripts/tests/pin_train.py "$OLD/scripts/tests/"
  (cd "$OLD" && PYTHONPATH="$OLD:$OLD/scripts" $PY scripts/tests/pin_train.py "$OUT/pin_old.json")
  $PY scripts/tests/pin_train.py "$OUT/pin_new.json"
  cmp "$OUT/pin_old.json" "$OUT/pin_new.json" && echo "PIN_SAME (0 differences)"
  $PY scripts/tests/t7833-bench.py "$OUT/bench.json"
  for h in 256 1024; do $PY scripts/t5894_ladder.py bc --hidden $h --heur-pool tclean; done
  $PY scripts/t7833_run.py train-sp --name sp_league --seed 601 --out "$OUT/smoke" --smoke
  $PY scripts/t7833_run.py train-c --name c_h128_c0p0125 --seed 501 --out "$OUT/smoke" --smoke
  for n in "sp_league 601" "c_h128_c0p0125 501"; do set -- $n
    $PY scripts/t7833_run.py eval --name $1 --seed $2 --out "$OUT/smoke" --smoke; done
  export COMPUTE_EXPLORATORY=1
  $PY scripts/t7833_run.py train-sp --name sp --seed 601 --out "$OUT/timing" --updates 3
  $PY scripts/t7833_run.py train-c --name c_h512_c0p0125 --seed 501 --out "$OUT/timing" --updates 20 ;;
sp|c)
  $PY scripts/t7833_run.py train-$MODE --name "$3" --seed "$4" --out "$OUT"
  $PY scripts/t7833_run.py eval --name "$3" --seed "$4" --out "$OUT" ;;
*) echo "unknown mode $MODE" >&2; exit 2 ;;
esac

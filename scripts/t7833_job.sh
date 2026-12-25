#!/usr/bin/env bash
# T-7833 on a GPU box (never wsl2), from the synced repo with checkpoints/t5894/bc_h{128,512}_tclean.pt in place.
#   t7833_job.sh OUT gate OLD_DIR    tests, old/new pin, smoke, timing, benchmark, BC h256/h1024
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
  # A rented box is paid once and vanishes: every step runs even if one fails, and results go to OUT as they land.
  OLD=$(cd "$3" && pwd)                     # a checkout of 843b042, the code before this branch
  OUT=$(cd "$OUT" && pwd)
  step() { local n=$1 t0=$SECONDS rc=0; shift
    [[ " ${SKIP:-} " == *" $n "* ]] && return 0
    echo "== $n"; "$@" > "$OUT/$n.log" 2>&1 || rc=$?
    echo "$n rc=$rc s=$((SECONDS - t0))" | tee -a "$OUT/steps.txt"; tail -5 "$OUT/$n.log"; }
  nproc | tee "$OUT/box.txt"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "$OUT/box.txt"
  nvidia-smi ${CUDA_VISIBLE_DEVICES:+-i $CUDA_VISIBLE_DEVICES} --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 > "$OUT/vram.csv" & mon=$!
  step tests $PY -m pytest -q tests/test_c_env.py tests/test_c_engine.py tests/test_c_eval.py tests/test_jax_ppo.py tests/test_jax_env.py
  mkdir -p "$OLD/scripts/tests"; cp scripts/tests/pin_train.py "$OLD/scripts/tests/"
  D="--xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"   # bit-comparable GPU floats across processes
  step pin_old env -C "$OLD" XLA_FLAGS="$D" PYTHONPATH="$OLD:$OLD/scripts" $PY scripts/tests/pin_train.py "$OUT/pin_old.json"
  step pin_new env XLA_FLAGS="$D" $PY scripts/tests/pin_train.py "$OUT/pin_new.json"
  step pin_cmp cmp "$OUT/pin_old.json" "$OUT/pin_new.json"
  step pin_obs $PY -c 'import sys,numpy as np;a,b=map(np.load,sys.argv[1:]);print("differing obs values",int((a!=b).sum()),"of",a.size,"max abs",float(np.abs(a-b).max()))' "$OUT/pin_old.json.obs.npy" "$OUT/pin_new.json.obs.npy"
  step smoke_sp $PY scripts/t7833_run.py train-sp --name sp_league --seed 601 --out "$OUT/smoke" --smoke
  step smoke_c $PY scripts/t7833_run.py train-c --name c_h128_c0p0125 --seed 501 --out "$OUT/smoke" --smoke
  step smoke_eval_sp $PY scripts/t7833_run.py eval --name sp_league --seed 601 --out "$OUT/smoke" --smoke
  step smoke_eval_c $PY scripts/t7833_run.py eval --name c_h128_c0p0125 --seed 501 --out "$OUT/smoke" --smoke
  export COMPUTE_EXPLORATORY=1
  step time_sp $PY scripts/t7833_run.py train-sp --name sp --seed 601 --out "$OUT/timing" --updates 3
  step time_c512 $PY scripts/t7833_run.py train-c --name c_h512_c0p0125 --seed 501 --out "$OUT/timing" --updates 6
  step time_c128 $PY scripts/t7833_run.py train-c --name c_h128_c0p0125 --seed 501 --out "$OUT/timing" --updates 6
  step time_c256 $PY scripts/t7833_run.py train-c --name c_h256_c0p0125 --seed 501 --out "$OUT/timing" --updates 6
  step bench $PY scripts/tests/t7833-bench.py "$OUT/bench.json"
  for h in 256 1024; do
    step bc_h$h $PY scripts/t5894_ladder.py bc --hidden $h --heur-pool tclean
    cp checkpoints/t5894/bc_h${h}_tclean.pt* "$OUT/" && sha256sum "$OUT/bc_h${h}_tclean.pt" | tee -a "$OUT/sha256.txt"
  done
  step time_c1024 $PY scripts/t7833_run.py train-c --name c_h1024_c0p0125 --seed 501 --out "$OUT/timing" --updates 6
  find "$OUT" -name final.pt -delete -o -name latest.p\* -delete
  kill $mon; touch "$OUT/done" ;;
sp|c)
  $PY scripts/t7833_run.py train-$MODE --name "$3" --seed "$4" --out "$OUT"
  $PY scripts/t7833_run.py eval --name "$3" --seed "$4" --out "$OUT" ;;
*) echo "unknown mode $MODE" >&2; exit 2 ;;
esac

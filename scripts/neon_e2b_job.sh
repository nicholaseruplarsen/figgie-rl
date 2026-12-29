#!/usr/bin/env bash
set -euo pipefail

if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x "/home/nicholas/figgie-mem/.venv/bin/python" ]; then
  PY="/home/nicholas/figgie-mem/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

CPUS="${COMPUTE_CPUS:-$(nproc 2>/dev/null || echo 8)}"
PROCS="${NEON_PROCS:-$(( CPUS > 16 ? 16 : CPUS ))}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FIGGIE_RSRUN=1
# rsrun.init refuses a short or dirty commit (platform 7369edf): commit and push first.

if [ "${SMOKE:-0}" = "1" ]; then
  export COMPUTE_EXPLORATORY=1 RS_KIND=exploratory
  exec "$PY" scripts/neon_e2b_train_eval.py \
    --smoke --procs "$(( PROCS > 4 ? 4 : PROCS ))" --device auto \
    --out out/neon_e2b
elif [ "${PILOT:-0}" = "1" ]; then
  export COMPUTE_EXPLORATORY=1 RS_KIND=exploratory
  exec "$PY" scripts/neon_e2b_train_eval.py \
    --pilot --procs "$PROCS" --device auto \
    --out out/neon_e2b_pilot
else
  exec "$PY" scripts/neon_e2b_train_eval.py \
    --seeds 101,102,103 --updates "${NEON_UPDATES:-500}" \
    --eval-games 1000 --probe-games 800 \
    --procs "$PROCS" --device auto \
    --predictions "${NEON_PREDICTIONS:-}" \
    --out out/neon_e2b
fi

#!/usr/bin/env bash
set -euo pipefail

# Locate Python on compute-01 (prefer job uv env, fallback to figgie-mem venv, then python3)
if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  PY="$VIRTUAL_ENV/bin/python"
elif [ -x "/home/nicholas/figgie-mem/.venv/bin/python" ]; then
  PY="/home/nicholas/figgie-mem/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

WORKERS="${COMPUTE_CPUS:-2}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export FIGGIE_RSRUN=1
# rsrun.init refuses a short or dirty commit (platform 7369edf): commit and push first.

if [ "${SMOKE:-0}" = "1" ]; then
  export COMPUTE_EXPLORATORY=1 RS_KIND=exploratory
  exec "$PY" scripts/neon_e1_voi.py \
    --train-games 16 --test-games 8 --voi-games 4 --plugin-games 4 \
    --epochs 1 --workers "$WORKERS" --device auto \
    --out out/neon_e1
else
  exec "$PY" scripts/neon_e1_voi.py \
    --train-games 6000 --test-games 2000 --voi-games 1500 --plugin-games 2000 \
    --epochs 20 --workers "$WORKERS" --device auto \
    --predictions "${NEON_PREDICTIONS:-}" \
    --out out/neon_e1
fi

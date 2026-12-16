#!/usr/bin/env bash
set -euo pipefail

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
  exec "$PY" scripts/neon_e2a_ablation.py \
    --train-games 20 --test-games 8 --plugin-games 4 \
    --epochs 1 --workers "$WORKERS" --device auto \
    --out out/neon_e2a
elif [ "${PILOT:-0}" = "1" ]; then
  export COMPUTE_EXPLORATORY=1 RS_KIND=exploratory
  exec "$PY" scripts/neon_e2a_ablation.py \
    --pilot --workers "$WORKERS" --device auto \
    --out out/neon_e2a_pilot
else
  exec "$PY" scripts/neon_e2a_ablation.py \
    --train-games 6000 --test-games 2000 --plugin-games 2000 \
    --epochs 20 --workers "$WORKERS" --device auto \
    --predictions "${NEON_PREDICTIONS:-}" \
    --out out/neon_e2a
fi

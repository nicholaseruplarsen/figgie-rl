#!/usr/bin/env bash
# T-7833 on tsinghua-gpu: builds the environment once, then runs the queue. Run from the shipped repo; results in OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/workspace/groups/grp39/.local/bin:$PATH" UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
VENV=${VENV:-/workspace/groups/grp39/t7833-venv}
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
uv pip install -q -p "$VENV/bin/python" torch 'jax[cuda12]==0.12.2' optax numpy pytest
export PY="$VENV/bin/python" OMP_NUM_THREADS=2
exec nice -n 10 "$PY" scripts/t7833_queue.py "${1:-out}"

# Python env bootstrap (sourced by dispatch.sh). Loud, and cached in $HOME so the smoke's install serves the job.
# The code needs Python >= 3.10 (Vast base images ship 3.8): uv builds a 3.11 venv with torch cu124.
echo "[boot $(date -u +%T)] host $(hostname) pwd $PWD nproc $(nproc) $(python3 --version 2>&1) | $(nvidia-smi -L 2>&1 | head -1)"
VENV=$HOME/.figgie_venv311
export PATH="$VENV/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
envok() { python -c "import sys, torch, numpy, scipy; assert sys.version_info >= (3, 10) and torch.cuda.is_available()" 2>/dev/null; }
if ! envok; then
  echo "[env $(date -u +%T)] building $VENV (python 3.11, numpy scipy torch cu124); curl $(command -v curl) wget $(command -v wget) uv $(command -v uv)"
  if ! command -v uv >/dev/null; then
    (curl -LsSf https://astral.sh/uv/install.sh || wget -qO- https://astral.sh/uv/install.sh) | env UV_INSTALL_DIR="$HOME/.local/bin" sh 2>&1 | tail -2
    command -v uv >/dev/null || python3 -m pip install -q --user uv 2>&1 | tail -3
    command -v uv >/dev/null || /root/sky-user-env/bin/python -m pip install -q uv 2>&1 | tail -3
    command -v uv >/dev/null || ln -sf /root/sky-user-env/bin/uv "$HOME/.local/bin/uv" 2>/dev/null
  fi
  echo "[env] uv: $(command -v uv) $(uv --version 2>&1)"
  uv venv -p 3.11 "$VENV" 2>&1 | tail -3; echo "[env] venv rc=$? python: $(ls $VENV/bin/python 2>&1)"
  uv pip install --python "$VENV/bin/python" numpy scipy 2>&1 | tail -2
  uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -2
  hash -r
fi
if envok; then echo "[env ok $(date -u +%T)] $(python -c 'import sys,torch;print(sys.version.split()[0], torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))')"
else echo "[env FAILED] $(command -v python) $(python --version 2>&1)"; python -c "import torch;print(torch.__version__, torch.cuda.is_available())" 2>&1 | tail -3; exit 3; fi

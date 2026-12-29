"""Live-run telemetry shared by the JAX self-play trainer and the fast-C trainer (T-7833).

perf/*, sys/*, opt/*, market/* per log tick; eval/* and belief/* at ~20 dev evals per run, kept in dev_curve.json.
perf/frac_infer is only separable in the C trainer: the JAX rollout fuses env and policy inside one compiled scan.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

DEV_FIRST, DEV_DEALS = 3_100_000, 200          # docs/TEST_BLOCKS.md: development, disjoint from every test block
EVALS_PER_RUN = 20


def eval_due(update, updates):
    """Update 0, about every twentieth of the run, and the last update."""
    return update % max(1, updates // EVALS_PER_RUN) == 0 or update == updates


class Sys:
    """GPU via nvidia-smi, CPU and RSS via /proc: no dependency; anything unreadable is left out."""

    def __init__(self):
        self.gpu = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        self.last = (time.time(), sum(os.times()[:4]))

    def row(self):
        now = (time.time(), sum(os.times()[:4]))
        out = {"sys/cpu_util": 100 * (now[1] - self.last[1]) / max(now[0] - self.last[0], 1e-9)}
        self.last = now
        try:
            util, mem = subprocess.check_output(
                ["nvidia-smi", "-i", self.gpu, "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"], text=True, timeout=5, stderr=subprocess.DEVNULL).split(",")
            out.update({"sys/gpu_util": float(util), "sys/gpu_mem_gb": float(mem) / 1024})
        except Exception:
            pass
        try:
            pages = int(Path("/proc/self/statm").read_text().split()[1])
            out["sys/ram_gb"] = pages * os.sysconf("SC_PAGE_SIZE") / 2**30
        except Exception:
            pass
        return out


def append_curve(run_dir, update, row):
    """dev_curve.json: one row per dev eval; a resumed run replaces the rows it repeats."""
    f = Path(run_dir) / "dev_curve.json"
    rows = [r for r in (json.loads(f.read_text()) if f.exists() else []) if r["update"] < update]
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows + [dict(update=update, **row)]))
    tmp.replace(f)

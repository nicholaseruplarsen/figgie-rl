"""Does this box really give the cores it reports? Times the real evaluator on development deals at 8 and 48 procs.

Exit 8: 48 procs give under 4x the 8-proc rate. Exit 9: at the 48-proc rate the 48 cells take over 4.5 h.
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
K = 12                          # deals per worker
FULL = 48 * 6050                # deals in the full evaluation


def cgroup():
    for f in ("cpu.max", "cpuset.cpus.effective", "cpu.stat", "cpu/cpu.cfs_quota_us", "cpu/cpu.stat", "cpuset/cpuset.cpus"):
        p = Path("/sys/fs/cgroup") / f
        if p.exists():
            print(f"  {f}: {' | '.join(p.read_text().split(chr(10))).strip(' |')}", flush=True)


def main():
    import neon_e2b_train_eval as N
    ck = str(Path(sys.argv[1]).resolve())
    os.chdir(ROOT)
    print(f"affinity {len(os.sched_getaffinity(0))} cpus", flush=True)
    cgroup()
    rate = {}
    for w in (8, 48):
        t = time.time()
        N.eval_ckpt_on_table(ck, "T_heldout", str(ROOT / "checkpoints/ppo_v2.pt"), list(range(500_000, 500_000 + w * K)), w)
        dt = time.time() - t
        rate[w] = w * K / dt
        print(f"cpucheck {w} procs: {w * K} deals in {dt:.1f} s = {rate[w]:.2f} deals/s", flush=True)
    cgroup()
    ratio, hours = rate[48] / rate[8], FULL / rate[48] / 3600
    print(f"cpucheck ratio {ratio:.2f} (need 4), full evaluation {hours:.2f} h (limit 4.5)", flush=True)
    if ratio < 4:
        sys.exit(8)
    if hours > 4.5:
        sys.exit(9)


if __name__ == "__main__":
    main()

"""Does this box give the cores it reports? Times the real evaluator on development deals at 4, 8 and cores-6 procs.

Each worker loads the checkpoint with one untimed deal, then all start together and play deals for ~20 s.
CPU/wall well below 1 means a worker is not getting a CPU; near 1 but slow means memory, cache or shared cores.
Exit 9: fewer than 10 deals/s at the top level.
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def work(job):
    import neon_e2b_train_eval as N
    ck, ref, i, start, window = job
    N._eval_table_worker((ck, "T_heldout", ref, [500_000 + i]))
    time.sleep(max(0.0, start - time.time()))
    t, c, n = time.time(), time.process_time(), 0
    while time.time() - t < window:
        n += 1
        N._eval_table_worker((ck, "T_heldout", ref, [501_000 + 1000 * i + n]))
    return n, time.time() - t, time.process_time() - c


def main():
    import neon_e2b_train_eval  # noqa: F401  (import before forking)
    ck, cores = str(Path(sys.argv[1]).resolve()), int(sys.argv[2])
    os.chdir(ROOT)
    ref = str(ROOT / "checkpoints/ppo_v2.pt")
    rate = 0.0
    for w in sorted({4, 8, max(1, cores - 6)}):
        with Pool(w) as pool:
            start = time.time() + 25
            got = pool.map(work, [(ck, ref, i, start, 20.0) for i in range(w)], chunksize=1)
        rate = sum(n / wall for n, wall, _ in got)
        busy = [cpu / wall for _, wall, cpu in got]
        print(f"cpucheck {w} procs: {rate:.2f} deals/s, CPU/wall mean {sum(busy) / w:.2f} min {min(busy):.2f}; per worker "
              + " ".join(f"{b:.2f}" for b in busy), flush=True)
    print(f"cpucheck top rate {rate:.2f} deals/s (need 10)", flush=True)
    if rate < 10:
        sys.exit(9)


if __name__ == "__main__":
    main()

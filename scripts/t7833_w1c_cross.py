"""Wave 1C cross-seed check (exploratory): each seed, greedy, against three copies of another seed, sampled.
The seed's own 4,000 bot-eval deals are split into four blocks of 1,000, one per other seed."""
import argparse
import json
import math
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7833_w1c as W  # noqa: E402


def pairings(seed, deals):
    """Pure: (opponent seed, its contiguous block of deals) for the four other seeds."""
    others = [s for s in W.SEEDS if s != seed]
    n = len(deals) // len(others)
    return [(o, deals[i * n:(i + 1) * n]) for i, o in enumerate(others)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    R = W.setup()
    R.INPUTS = R.ROOT / "results/t7833/inputs_w1c_eval.json"
    from neon_e2b_train_eval import seat_table

    t0, prov, out = time.time(), R.stamp(False), Path(a.out).resolve()
    ck = {s: out / "train" / f"{W.ARM}_s{s}" / "final.pt" for s in W.SEEDS}
    for s, p in ck.items():
        if R.sha(p) != json.loads((p.parent / "result.json").read_text())["final_sha256"]:
            raise SystemExit(f"refusing to evaluate: checkpoint {s} does not match")
    (out / "cross").mkdir(exist_ok=True)
    with get_context("spawn").Pool(a.procs) as pool:
        for s in W.SEEDS:
            pairs = pairings(s, W.final_deals(s))
            jobs = [(str(ck[s]), str(ck[o]), [seat_table("T_ppo_selfplay", g) for g in d[i:i + 250]], d[i:i + 250])
                    for o, d in pairs for i in range(0, len(d), 250)]
            parts = pool.map(W._belief_worker, jobs)
            extra = {k: [v for _, e in parts for v in e[k]] for k in parts[0][1]}
            profit = [p for part, _ in parts for p in part]
            R.write(out / "cross" / f"{W.ARM}_s{s}.json",
                    dict(seed=s, exploratory=True, provenance=prov, pairs=[[o, d[0], d[-1]] for o, d in pairs],
                         profit=math.fsum(profit) / len(profit), belief=W.belief_summary(extra),
                         hardware=dict(eval=R.hardware(t0))))
            print(f"wrote cross s{s}", flush=True)


if __name__ == "__main__":
    main()

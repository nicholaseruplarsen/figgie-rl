"""Wave 1C: random-init self-play, scored on fresh deals and an Unseen table without AdaptiveMM.

python scripts/t7833_w1c.py train|eval --seed 611 --out OUT [--smoke]

Training is t7833_run's sp_scratch arm, unchanged; only the seeds, the dev deals and the Unseen table differ.
Exploratory (not registered): every output says so.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

SEEDS = (611, 612, 613, 614, 615)
ARM = "w1c_scratch"
UNSEEN = ["fb.PotMM", "fa.TheHoarder", "MarketMaker"]          # nobody here is trained against; no AdaptiveMM
TABLES = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_unseen_1c": "Unseen"}
FINAL_FIRST, FINAL_DEALS, DEV_FIRST = 5_000_000, 4000, 5_200_000


def final_deals(seed, n=FINAL_DEALS, first=FINAL_FIRST):
    """Seed 611 starts the block; each seed has its own 10,000-deal slot."""
    lo = first + 10_000 * (seed - SEEDS[0])
    return list(range(lo, lo + n))


LATE_TICK = 180                                        # the last 60 of 240 ticks


def belief_summary(extra, late_tick=LATE_TICK):
    """Pure: the belief head against card counting, over all turns and the late ones, from play_deals' extra."""
    out = {}
    for part, first in (("all", 0), ("late", late_tick)):
        i = [k for k, t in enumerate(extra["belief_tick"]) if t >= first]
        m = lambda key: sum(extra[key][k] for k in i) / len(i)  # noqa: E731
        out[part] = dict(turns=len(i), confidence=m("belief_conf"), accuracy=m("belief_hit"),
                         bit_gap=(m("count_nll") - m("belief_nll")) / math.log(2))
    return out


def _belief_worker(job):
    import torch

    from figgie import c_eval
    from figgie.rl.policy import load_net

    torch.set_num_threads(1)
    ckpt, ref, tables, deals = job
    head = torch.load(ckpt, map_location="cpu", weights_only=False)["belief"]
    extra = {}
    profit = c_eval.play_deals(load_net(ckpt), load_net(ref), tables, deals,
                               (head["belief.weight"], head["belief.bias"]), extra)
    return profit, extra


def eval_with_belief(ckpt, ref, table_kind, deals, workers, chunk=250):
    """(profit per deal, belief summary). The same play as c_eval.eval_table."""
    from multiprocessing import get_context

    from neon_e2b_train_eval import seat_table

    jobs = [(str(ckpt), str(ref), [seat_table(table_kind, g) for g in deals[i:i + chunk]], deals[i:i + chunk])
            for i in range(0, len(deals), chunk)]
    with get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_belief_worker, jobs)
    extra = {k: [v for _, e in parts for v in e[k]] for k in parts[0][1]}
    return [p for part, _ in parts for p in part], belief_summary(extra)


def setup():
    import t7833_run as R
    from figgie import c_eval, telemetry
    from figgie.rl import neon_belief

    neon_belief.TABLES["T_unseen_1c"] = UNSEEN
    R.C.SP_ARMS[ARM] = dict(R.C.SP_ARMS["sp_scratch"])
    telemetry.DEV_FIRST = DEV_FIRST
    c_eval.DEV_NAMES = {k: v.lower() for k, v in TABLES.items()}
    os.environ["COMPUTE_EXPLORATORY"] = "1"
    close = R.close_run
    R.close_run = lambda *a, **kw: close(*a, exploratory=True, **kw)
    return R


def evaluate(R, a):
    # c_eval.py gained the belief fields after T-7833's inputs were sealed; the eval has its own seal
    R.INPUTS = R.ROOT / "results/t7833/inputs_w1c_eval.json"
    t0, prov = time.time(), R.stamp(a.smoke)
    out = Path(a.out).resolve()
    f = out / "eval" / f"{ARM}_s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    f.parent.mkdir(parents=True, exist_ok=True)
    run = out / "train" / f"{ARM}_s{a.seed}"
    tr, pt = json.loads((run / "result.json").read_text()), run / "final.pt"
    if R.sha(pt) != tr["final_sha256"] or tr["smoke"] != a.smoke:
        raise SystemExit(f"refusing to evaluate {run.name}: its checkpoint, or size does not match")
    deals = final_deals(a.seed, 40, 5_300_000) if a.smoke else final_deals(a.seed)
    profit, belief = {}, {}
    for t in TABLES:
        profit[t], belief[t] = eval_with_belief(pt, R.REF, t, deals, a.procs)
    R.write(f, dict(name=ARM, seed=a.seed, exploratory=True, train_commit=tr["provenance"]["commit"], smoke=a.smoke,
                    deals=[deals[0], deals[-1]], unseen=UNSEEN,
                    provenance=prov, ckpt_sha256=R.sha(pt), hardware=dict(eval=R.hardware(t0)), profit=profit,
                    belief=belief))
    print(f"wrote {f.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "eval"))
    ap.add_argument("--seed", required=True, type=int, choices=SEEDS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    a.name, a.updates = ARM, 0
    R = setup()
    R.cmd_train_sp(a) if a.cmd == "train" else evaluate(R, a)


if __name__ == "__main__":
    main()

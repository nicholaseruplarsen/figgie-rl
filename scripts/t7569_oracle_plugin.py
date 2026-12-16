"""T-7569: perfect-belief plugin bound on T_heldout, no learning anywhere.

The fixed FairValue trader (v = 10 * q) is driven by three beliefs on the same deals and seats:
  hand    : its own exact hand prior P(goal | initial hand)   (plain FairValue, the reference)
  oracle  : q = one-hot(true goal)                            (perfect belief, no RL)
  placebo : q = one-hot(a fixed wrong suit per deal)          (must lose to hand)
oracle - hand bounds what a perfect goal read is worth to a scripted policy, beside the RL oracle (+61.77 h512).
Deals: fresh block 2_000_000 + 10_000 * k (k = seed index), disjoint from confirm (600k-690k), Stage A (850k-862k)
and DR training (920k-944k). Seating copied from figgie_abh_eval.seat_table.

  python scripts/t7569_oracle_plugin.py --seeds 1-8 --deals 1000 --out out/t7569 --workers 6
  python scripts/t7569_oracle_plugin.py --pilot --out out/t7569_pilot
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.agents.cs224r import FairValue  # noqa: E402
from figgie.agents.registry import make as make_agent  # noqa: E402
from figgie.engine import Game, play  # noqa: E402
from figgie_abh_eval import seat_table  # noqa: E402
from t5894_prov import provenance  # noqa: E402

TABLES = ("T_clean_rs", "T_eval", "T_heldout")
MODES = ("hand", "oracle", "placebo")


def deals_for(k: int, n: int, pilot: bool = False) -> list[int]:
    base = (2_100_000 if pilot else 2_000_000) + 10_000 * k
    return list(range(base, base + n))


def belief(mode: str, goal: int, g: int) -> list[float] | None:
    """Pure: the q fed to FairValue; None keeps its hand prior."""
    if mode == "hand":
        return None
    s = goal if mode == "oracle" else (goal + 1 + random.Random(g * 31 + 7).randrange(3)) % 4
    return [1.0 if i == s else 0.0 for i in range(4)]


class PluginFairValue(FairValue):
    def __init__(self, q, **kw):
        super().__init__(**kw)
        self.q = q

    def reset(self, obs):
        super().reset(obs)
        if self.q is not None:
            self.p = list(self.q)
            self.v = [10.0 * x for x in self.q]


def _worker(job):
    table, mode, deals = job
    out = []
    for g in deals:
        seed = 1_000_000 + g
        goal = int(Game(None, seed).goal)
        seated = seat_table(table, g)
        agents = [PluginFairValue(belief(mode, goal, g), seed=g * 10 + i) if n == "EGO"
                  else make_agent(n, seed=g * 10 + i) for i, n in enumerate(seated)]
        res = play(agents, seed=seed)
        assert int(res.game.goal) == goal
        out.append((g, float(res.profits[seated.index("EGO")])))
    return out


def run(table, mode, deals, workers):
    chunks = [deals[w::workers] for w in range(workers)]
    with Pool(workers) as p:
        got = sorted((r for c in p.map(_worker, [(table, mode, c) for c in chunks]) for r in c))
    assert [g for g, _ in got] == deals
    return [x for _, x in got]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-8")
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.pilot:
        a.seeds, a.deals = "1-1", 200
    lo, hi = map(int, a.seeds.split("-"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(lo, hi + 1):
        dst = out / f"k{k}.json"
        if dst.exists():
            continue
        deals = deals_for(k, a.deals, a.pilot)
        t0 = time.time()
        prof = {t: {m: run(t, m, deals, a.workers) for m in MODES} for t in TABLES}
        r = dict(k=k, deals=[deals[0], deals[-1]], profit=prof,
                 mean={t: {m: float(np.mean(v)) for m, v in d.items()} for t, d in prof.items()},
                 wall_s=time.time() - t0, provenance=provenance())
        dst.write_text(json.dumps(r))
        print(dst.name, json.dumps(r["mean"]), f"{r['wall_s']:.0f}s", flush=True)
    (out / "done").write_text("ok\n")


if __name__ == "__main__":
    main()

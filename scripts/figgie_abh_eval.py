"""Figgie ABH, Stage A: zero-shot ABH belief swap into slot_dr / m2_dr (Stage B checkpoints), paired CRN evaluation.

Each policy is scored on the same 1,000 confirm deals per seed as base_cc / slot_dr / m2_dr
(600_000 + 10_000 * (seed % 100)), with the evaluator's own seating and opponent seeds (a copy of
neon_e2b_train_eval._eval_table_worker), so profits pair deal by deal. The only change is net.config["feat"] =
"abh_slot:<bundle>|<mode>".

Matches: the 1,000 deals are cut into 40 matches of 25 consecutive deals per table. In "match" mode a fresh
MatchState starts each match and is updated with the revealed goal after every deal; workers take whole matches, so
the result does not depend on the worker count. "trk" (single deal) and "expert:*" modes carry nothing across deals.

  python scripts/figgie_abh_eval.py --bundle out/belief/bundle.pt --runs runs.txt --out out/eval --workers 8
  runs.txt lines: <arm> <seed> <mode> <ckpt path>
Writes <out>/<arm>_h512_s<seed>__<mode>.json with per-deal profit, goal and the t239 beliefs of every expert.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.agents.registry import make as make_agent  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl import abh_feats  # noqa: E402
from figgie.rl.neon_belief import TABLES as NB_TABLES, load_ppo_cached  # noqa: E402
from figgie.rl.policy import PolicyAgent, load_net  # noqa: E402
from t5894_prov import provenance  # noqa: E402

TABLES = ("T_clean_rs", "T_eval", "T_heldout")
MATCH_LEN = 25
PPO = str(ROOT / "checkpoints/ppo_v2.pt")
_NETS = {}


def eval_deals(seed, n=1000):
    base = 600_000 + 10_000 * (seed % 100)
    return list(range(base, base + n))


def seat_table(table_kind, g):
    """Pure: copy of neon_e2b_train_eval.seat_table (avoids its heavy imports); tests/test_figgie_abh checks equality."""
    import random
    if table_kind.endswith("_rs"):
        opps = list(NB_TABLES[table_kind[:-3]])
        random.Random(g * 7919 + 13).shuffle(opps)
        slots = ["EGO"] + opps
    else:
        slots = ["EGO"] + NB_TABLES[table_kind]
    rot = g % 4
    return slots[rot:] + slots[:rot]


def _net(ckpt, feat):
    k = (ckpt, feat)
    if k not in _NETS:
        torch.set_num_threads(1)
        net = load_net(ckpt)
        net.config["feat"] = feat
        _NETS[k] = net
    return _NETS[k]


def _worker(job):
    ckpt, feat, mode, table, matches, eta, w0 = job
    torch.set_num_threads(1)
    net = None if ckpt in ("fv", "FairValue") else _net(ckpt, feat)
    uses_ref = "PPO_REF" in NB_TABLES.get(table.removesuffix("_rs"), [])
    ref = load_ppo_cached(PPO) if uses_ref else None
    out = []
    for deals in matches:
        st = abh_feats.MatchState(eta, w0) if mode == "match" else None
        abh_feats.set_match(st)
        for g in deals:
            seated = seat_table(table, g)
            ego_seat = seated.index("EGO")
            agents = []
            for i, n in enumerate(seated):
                if n == "EGO" and ckpt == "FairValue":           # pin reference: the plain fixed trader
                    ego = make_agent("FairValue", seed=g * 10 + i)
                    agents.append(ego)
                elif n == "EGO" and ckpt == "fv":                # no-learner swap: FairValue fed the belief
                    ego = abh_feats.BeliefFairValue(feat.removeprefix("abh_slot:"), seed=g * 10 + i)
                    agents.append(ego)
                elif n == "EGO":
                    ego = PolicyAgent(net, deterministic=True, seed=g * 10 + i)
                    agents.append(ego)
                elif n == "PPO_REF":
                    agents.append(PolicyAgent(ref, deterministic=False, seed=g * 10 + i))
                else:
                    agents.append(make_agent(n, seed=g * 10 + i))
            res = play(agents, seed=1_000_000 + g)
            goal = int(res.game.goal)
            if ckpt == "FairValue":
                out.append(dict(g=g, profit=float(res.profits[ego_seat]), goal=goal))
                continue
            f = ego.feat
            H = np.stack(f.hist)
            ti = min(239, len(H) - 1)
            row = dict(g=g, profit=float(res.profits[ego_seat]), goal=goal, hand0=list(f.hand0),
                       T=len(H), q239=np.round(f.qs[ti], 5).tolist(), Q239=np.round(np.exp(H[ti]), 5).tolist(),
                       q120=np.round(f.qs[min(120, len(H) - 1)], 5).tolist(),
                       w=None if st is None else np.round(st.weights(), 4).tolist())
            if st is not None:
                st.end_deal(H, goal)
            out.append(row)
    abh_feats.set_match(None)
    return out


def eval_table(ckpt, feat, mode, table, deals, workers, eta, w0):
    matches = [deals[i:i + MATCH_LEN] for i in range(0, len(deals), MATCH_LEN)]
    jobs = [(ckpt, feat, mode, table, matches[w::workers], eta, w0) for w in range(workers)]
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_worker, jobs) for r in c), key=lambda r: r["g"])
    assert [r["g"] for r in got] == deals
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--tables", default=",".join(TABLES))
    a = ap.parse_args()
    if os.environ.get("SMOKE") == "1":
        a.deals = 50
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = torch.load(a.bundle, map_location="cpu", weights_only=False)
    eta = float(b["eta"])
    w0 = None if b["w0"] is None else b["w0"].numpy()
    bundle = str(Path(a.bundle).resolve())
    for line in Path(a.runs).read_text().split("\n"):
        if not line.strip():
            continue
        arm, seed, mode, ckpt = line.split()
        if ckpt == "fv":
            arm = "fv"
        seed = int(seed)
        dst = out / f"{arm}{'' if arm == 'fv' else '_h512'}_s{seed}__{mode.replace(':', '-')}.json"
        if dst.exists():
            continue
        deals = eval_deals(seed, a.deals)
        feat = f"abh_slot:{bundle}|{mode}"
        t0 = time.time()
        rows = {t: eval_table(ckpt, feat, mode, t, deals, a.workers, eta, w0) for t in a.tables.split(",")}
        r = dict(arm=arm, seed=seed, enc=f"abh:{mode}", mode=mode, src=ckpt, deals=[deals[0], deals[-1]],
                 profit={t: [x["profit"] for x in v] for t, v in rows.items()},
                 mean={t: float(np.mean([x["profit"] for x in v])) for t, v in rows.items()},
                 belief={t: [{k: x[k] for k in ("goal", "hand0", "T", "q239", "Q239", "q120", "w")} for x in v]
                         for t, v in rows.items()},
                 eta=eta, match_len=MATCH_LEN, eval_s=time.time() - t0, provenance=provenance())
        dst.write_text(json.dumps(r))
        print(dst.name, {t: round(v, 2) for t, v in r["mean"].items()}, f"{r['eval_s']:.0f}s", flush=True)
    (out / "eval.done").write_text("ok\n")


if __name__ == "__main__":
    main()

"""T-5894 frozen-encoder fragility table (Demis + Geoff, 2026-11-30).

Record PPOv2-ego games where each of the 3 opponent seats is, with probability --p-seat, a policy snapshot (the BC h128
tclean net, or a trained base_cc net) and otherwise a T_clean heuristic (Bayesian, AdaptiveMM, PPO_REF). Score the
frozen encoders (tclean_quotes_trades, pool_quotes_trades, pool_placebo) against the hand prior overall and stratified
by k = number of snapshot seats, to see whether the read degrades linearly in k or falls off a cliff at k = 1.
p_seat 0.5 gives k in {0,1,2,3} at 12.5/37.5/37.5/12.5%, so every stratum has ~250+ of 2000 games.
Seed blocks: 770_000.. for the BC snapshot, 780_000.. for trained RL snapshots. No training, no PPO.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.engine import play  # noqa: E402
from figgie.rl.neon_belief import load_ppo_cached, make_opp  # noqa: E402
from figgie.rl.policy import PolicyAgent  # noqa: E402
from figgie.rl.train import HEUR_POOLS  # noqa: E402
from neon_e2a_ablation import _RecorderAgent  # noqa: E402
from t5894_ladder import TCLEAN_ENC, bc_path  # noqa: E402
from t5894_pool_enc import POOL_ENC, evaluate  # noqa: E402
from t5894_prov import provenance  # noqa: E402

PPO = str(ROOT / "checkpoints/ppo_v2.pt")


def _chunk(job):
    deal_seeds, snap, p_seat, compose = job
    torch.set_num_threads(1)
    net, snap_net = load_ppo_cached(PPO), load_ppo_cached(snap)
    out = []
    for g in deal_seeds:
        rng = random.Random(g)
        ego_seat = g % 4
        ego = _RecorderAgent("PPOv2", net=net, seed=g * 10 + ego_seat)
        agents, k = [], 0
        table = rng.sample(HEUR_POOLS["tclean"], 3) if compose == "table" else None   # each heuristic exactly once
        if compose == "cyclic":        # eval_ckpt_on_table's seating: Bayesian, AdaptiveMM, PPO_REF always follow EGO
            names = ["EGO"] + list(HEUR_POOLS["tclean"])
            seated = names[g % 4:] + names[:g % 4]
            ego_seat = seated.index("EGO")
            ego = _RecorderAgent("PPOv2", net=net, seed=g * 10 + ego_seat)
            table = [seated[i] for i in range(4) if i != ego_seat][::-1]       # popped in seat order
        for i in range(4):
            if i == ego_seat:
                agents.append(ego)
            elif table is not None:
                agents.append(make_opp(table.pop(), seed=g * 10 + i, ppo_ckpt=PPO))
            elif rng.random() < p_seat:
                agents.append(PolicyAgent(snap_net, deterministic=False, seed=g * 10 + i))
                k += 1
            else:
                agents.append(make_opp(rng.choice(HEUR_POOLS["tclean"]), seed=g * 10 + i, ppo_ckpt=PPO))
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs).astype(np.float32), k))
    return out


def summarize(ev):
    """Pure: (delta bits over hand at t239, ECE at t239) per encoder."""
    return {n: dict(delta_bits_t239=v["delta_bits_over_hand"]["239"], ece_t239=round(v["239"]["ece"], 4),
                    acc_t239=v["239"].get("acc")) for n, v in ev.items() if n != "hand_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap", default=None, help="snapshot ckpt for the policy seats (default: BC h128 tclean)")
    ap.add_argument("--label", default="bc_h128")
    ap.add_argument("--block", type=int, default=770_000)
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--p-seat", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--compose", choices=["iid", "table", "cyclic"], default="iid",
                    help="iid: each seat drawn independently (the training pool); table: one of each T_clean heuristic in random seats; cyclic: the T_clean eval's fixed order")
    ap.add_argument("--out", default=str(ROOT / "results/t5894/enc_fragility"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    snap = a.snap or str(bc_path(128, "tclean"))
    seeds = list(range(a.block, a.block + a.games))
    with Pool(a.workers) as pool:
        got = sorted((r for c in pool.map(_chunk, [(seeds[w::a.workers], snap, a.p_seat, a.compose) for w in range(a.workers)])
                      for r in c), key=lambda r: r[0])
    T = min(r[3].shape[0] for r in got)
    X = np.stack([r[3][:T] for r in got])
    y = np.array([r[1] for r in got], np.int64)
    h0 = [r[2] for r in got]
    ks = np.array([r[4] for r in got])
    encs = {"tclean_quotes_trades": ROOT / TCLEAN_ENC, "pool_quotes_trades": ROOT / POOL_ENC,
            "pool_placebo": ROOT / POOL_ENC.replace("pool_quotes_trades", "pool_placebo")}
    res = dict(label=a.label, snapshot=snap, p_seat=a.p_seat, compose=a.compose, block=a.block, games=a.games,
               all=summarize(evaluate(encs, X, y, h0)), by_k={}, n_by_k={})
    for k in range(4):
        m = ks == k
        res["n_by_k"][k] = int(m.sum())
        if m.sum() >= 50:
            res["by_k"][k] = summarize(evaluate(encs, X[m], y[m], [h for h, mm in zip(h0, m) if mm]))
    res.update(wall_s=round(time.time() - t0), provenance=provenance())
    (out / f"fragility_{a.label}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("label", "n_by_k", "all", "by_k")}, indent=1), flush=True)


if __name__ == "__main__":
    main()

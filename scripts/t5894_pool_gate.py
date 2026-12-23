"""T-5894 binding pre-PPO encoder gate for the matched-pool pilot (Geoff, 2026-11-30).

PPO in the pilot trains against the matched pool: each opponent seat is a T_clean heuristic (Bayesian, AdaptiveMM,
PPO_REF) with p 0.7, else a PFSP snapshot of the learner. Before any PPO run, the T_clean encoder must still read the
goal on games from that pool, or the exogenous arms would again be fed an out-of-distribution belief.

  1. Known-answer canary: a true-goal provider scores ~2 bits, the hand prior on shuffled labels ~0.
  2. Record PPOv2-ego games on the matched pool. The PFSP seats are the matched-pool BC net (the learner's start,
     so the pool's earliest snapshot).
  3. Pass iff tclean_quotes_trades gains >= +0.50 bits over the exact hand prior at t239 and its ECE at t239 <= 0.12.
     Otherwise write gate.json with pass=false and exit 3, so no PPO starts.

Seed block 730_000.. (disjoint from the diagnostic's 700k-722k and the ladder's 500k/600k).
"""
from __future__ import annotations

import argparse
import json
import os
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

from figgie.belief import goal_posterior  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl.neon_belief import load_ppo_cached, make_opp  # noqa: E402
from figgie.rl.policy import PolicyAgent  # noqa: E402
from figgie.rl.train import HEUR_POOLS  # noqa: E402
from neon_e2a_ablation import _RecorderAgent  # noqa: E402
from t5894_ladder import TCLEAN_ENC, bc_path  # noqa: E402
from t5894_prov import provenance  # noqa: E402
from t5894_tclean_diag import enc_probs, score  # noqa: E402

PPO = str(ROOT / "checkpoints/ppo_v2.pt")
MIN_BITS, MAX_ECE, P_SP = 0.50, 0.12, 0.3


def gate_verdict(delta_bits, ece_val):
    """Pure: the binding rule."""
    return bool(delta_bits >= MIN_BITS and ece_val <= MAX_ECE)


def _chunk(job):
    deal_seeds, snap = job
    torch.set_num_threads(1)
    net, snap_net = load_ppo_cached(PPO), load_ppo_cached(snap)
    out = []
    for g in deal_seeds:
        rng = random.Random(g)
        ego_seat = g % 4
        ego = _RecorderAgent("PPOv2", net=net, seed=g * 10 + ego_seat)
        agents, seats = [], []
        for i in range(4):
            if i == ego_seat:
                agents.append(ego)
                seats.append("EGO")
            elif rng.random() < P_SP:
                agents.append(PolicyAgent(snap_net, deterministic=False, seed=g * 10 + i))
                seats.append("PFSP")
            else:
                n = rng.choice(HEUR_POOLS["tclean"])
                agents.append(make_opp(n, seed=g * 10 + i, ppo_ckpt=PPO))
                seats.append(n)
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs).astype(np.float32), seats))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/t5894/pool_gate"))
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--hidden", type=int, default=128, help="BC width used as the PFSP snapshot")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    snap = str(bc_path(a.hidden, "tclean"))
    seeds = list(range(730_000, 730_000 + a.games))
    with Pool(a.workers) as pool:
        got = sorted((r for c in pool.map(_chunk, [(seeds[w::a.workers], snap) for w in range(a.workers)]) for r in c),
                     key=lambda r: r[0])
    T = min(r[3].shape[0] for r in got)
    X = np.stack([r[3][:T] for r in got])
    y = np.array([r[1] for r in got], np.int64)
    h0 = [r[2] for r in got]
    seat_mix = {k: sum(s.count(k) for *_, s in got) for k in ("PFSP", *HEUR_POOLS["tclean"])}

    hand = np.repeat(np.array([goal_posterior(h) for h in h0])[:, None, :], X.shape[1], 1)
    truth = np.full_like(hand, 1e-6)
    truth[np.arange(len(y)), :, y] = 1.0
    canary = dict(true_goal_mi=score(truth, y)["239"]["mi_bits"],
                  hand_shuffled_label_mi=score(hand, np.random.default_rng(0).permutation(y))["239"]["mi_bits"])
    canary_pass = canary["true_goal_mi"] > 1.99 and canary["hand_shuffled_label_mi"] < 0.05

    s_hand = score(hand, y)
    s_enc = score(enc_probs(ROOT / TCLEAN_ENC, X, h0).astype(np.float64), y)
    delta = {t: round(s_enc[t]["mi_bits"] - s_hand[t]["mi_bits"], 4) for t in ("120", "239")}
    passed = canary_pass and gate_verdict(delta["239"], s_enc["239"]["ece"])
    res = dict(passed=passed, rule=f"delta_bits_t239 >= {MIN_BITS} and ece_t239 <= {MAX_ECE}, canary pass",
               canary=canary, canary_pass=canary_pass, delta_bits_over_hand=delta,
               enc={t: s_enc[t] for t in ("0", "120", "239")}, hand={t: s_hand[t] for t in ("120", "239")},
               seat_mix=seat_mix, games=a.games, snapshot=snap, encoder=TCLEAN_ENC, wall_s=round(time.time() - t0),
               provenance=provenance())
    (out / "gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("passed", "canary", "delta_bits_over_hand", "seat_mix")}), flush=True)
    print("enc t239", s_enc["239"], flush=True)
    if not passed and os.environ.get("SMOKE") != "1":       # the on-box smoke (24 games, 1-epoch BC) only checks the path
        raise SystemExit(3)


if __name__ == "__main__":
    main()

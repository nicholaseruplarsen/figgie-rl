"""Figgie ABH, offline stage: record games, fit the order-flow filters and the tracker on DR games only, build the
expert bank on the three test tables, and score single-deal and multi-deal (match) belief.

  python scripts/figgie_abh.py --out results/figgie_abh/belief [--workers 6]

Seed blocks (disjoint from every earlier block): DR fit 960_000 (6,000 games), DR validation 970_000 (2,000), DR fixed
tables for match-level selection 975_000 (40 tables x 25 deals), tests = Stage A's blocks T_clean_rs 850_000,
T_eval 855_000, T_heldout 860_000 (2,000 each, PPOv2 ego, the evaluator's seating). Test labels are used for scoring only.

Writes <out>/belief.json and <out>/bundle.pt (filter betas, tracker state, encoder paths, AdaShare settings), which the
online featurizer (figgie/rl/abh_feats.py) loads.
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

from figgie import abh  # noqa: E402
from figgie.belief import goal_posterior  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl.neon_belief import load_ppo_cached, make_opp  # noqa: E402
from neon_e2a_ablation import _RecorderAgent  # noqa: E402
from t5894_prov import provenance  # noqa: E402
import unseen_adapt as UA  # noqa: E402

POOL_ENC = "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"
DR_ENC = "results/unseen_adapt/stageA/encoders/dr_opp_aug.pt"
DR_FIT, DR_VAL, DR_MATCH = 960_000, 970_000, 975_000
MATCH_LEN = 25
ETAS = (0.5, 1.0, 2.0, 4.0, 8.0)


# ----------------------------------------------------------------------------------------------- pure core
def drtable_seats(m, d, p_tclean=0.3, pool=UA.DR_POOL):
    """Pure: DR fixed table m (three opponents drawn once per table), rotated per deal d like the evaluator."""
    rng = random.Random(m * 15_485_863 + 11)
    opps = [rng.choice(UA.TCLEAN_POOL) if rng.random() < p_tclean else rng.choice(pool) for _ in range(3)]
    slots = ["EGO"] + opps
    rot = d % 4
    return slots[rot:] + slots[:rot]


def summarize_probs(P, y, h0):
    d = UA.delta_bits(P, y, h0)
    return dict(t120=d["t120"]["delta_bits"], t239=d["t239"]["delta_bits"], ece239=d["t239"]["ece"],
                acc239=d["t239"]["acc"], ece120=d["t120"]["ece"])


def match_eval(logQ, y, h0, eta, w0, length=MATCH_LEN, shuffle_seed=None):
    """Pure: split a table's games (play order) into matches of `length`, run AdaShare in each; returns combined probs
    [G, T, 4], weights [G, E]. shuffle_seed: placebo, update on a permutation of the labels (scored on the true ones)."""
    G = len(y)
    yu = y if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(y)
    P = np.empty((G, logQ.shape[1], 4))
    W = np.empty((G, logQ.shape[2]))
    for s in range(0, G, length):
        P[s:s + length], W[s:s + length] = abh.match_combine(logQ[s:s + length], yu[s:s + length], eta, w0)
    return P, W


# ----------------------------------------------------------------------------------------------- shell
def _rec(job):
    kind, arg, seeds = job
    torch.set_num_threads(1)
    net = load_ppo_cached(UA.PPO)
    out = []
    for g in seeds:
        if kind == "dr":
            seated = UA.dr_seats(g, arg)
        elif kind == "drtable":
            seated = drtable_seats((g - DR_MATCH) // MATCH_LEN, g)
        else:
            seated = UA.table_seats(arg, g)
        ego_seat = seated.index("EGO")
        ego = _RecorderAgent("PPOv2", net=net, seed=g * 10 + ego_seat)
        agents = [ego if n == "EGO" else make_opp(n, seed=g * 10 + i, ppo_ckpt=UA.PPO) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs)[:240].astype(np.float32), seated))
    return out


def record(kind, arg, start, n, workers):
    seeds = list(range(start, start + n))
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_rec, [(kind, arg, seeds[w::workers]) for w in range(workers)]) for r in c),
                     key=lambda r: r[0])
    return dict(X=np.stack([r[3] for r in got]), y=np.array([r[1] for r in got], np.int64),
                h0=[r[2] for r in got], seats=[r[4] for r in got])


def base_bank(D, betas):
    """Expert log-probs [G, T, 6, 4] for recorded games D (pool/dr encoders run open loop on X, as online)."""
    X, h0 = D["X"], D["h0"]
    G, T = X.shape[:2]
    lph = np.log(np.clip(np.array([goal_posterior(h) for h in h0], np.float32), 1e-6, 1))
    lp_hand = np.repeat(lph[:, None, :], T, 1)
    cc = abh.log_clip(X[..., 45:49] / np.clip(X[..., 45:49].sum(-1, keepdims=True), 1e-9, None))
    pool = abh.log_clip(UA.enc_forward(ROOT / POOL_ENC, X, h0)[0])
    dr = abh.log_clip(UA.enc_forward(ROOT / DR_ENC, X, h0)[0])
    phi = abh.suit_phi(X)
    fl = [abh.filter_logp(abh.disc_cumsum(phi, abh.GAMMAS[k]), betas[k], lp_hand)
          for k in ("flow85", "flow98")]
    out = np.stack([lp_hand, cc, pool, dr, fl[0], fl[1]], 2).astype(np.float32)
    return out, phi, lp_hand


def trk_inputs(logQ):
    T = logQ.shape[1]
    return abh.tracker_features(logQ, np.broadcast_to(np.arange(T) / 240, logQ.shape[:2]))


@torch.no_grad()
def run_tracker(net, F):
    out = []
    for b in range(0, len(F), 512):
        lq, _, _ = net(torch.from_numpy(F[b:b + 512]))
        out.append(lq.numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/figgie_abh/belief"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fit-games", type=int, default=6000)
    ap.add_argument("--val-games", type=int, default=2000)
    ap.add_argument("--match-tables", type=int, default=40)
    ap.add_argument("--test-games", type=int, default=2000)
    a = ap.parse_args()
    if os.environ.get("SMOKE") == "1":
        a.fit_games, a.val_games, a.match_tables, a.test_games = 120, 60, 2, 100
    torch.set_num_threads(min(8, a.workers))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    meta = dict(provenance=provenance(), args=vars(a), started=time.strftime("%F %T"),
                encoders=dict(pool=POOL_ENC, dr=DR_ENC), blocks=dict(fit=DR_FIT, val=DR_VAL, match=DR_MATCH,
                                                                      tests=UA.TEST_BLOCKS))
    fit = record("dr", 0.3, DR_FIT, a.fit_games, a.workers)
    val = record("dr", 0.3, DR_VAL, a.val_games, a.workers)
    mt = record("drtable", None, DR_MATCH, a.match_tables * MATCH_LEN, a.workers)
    seen = sorted({n for D in (fit, val, mt) for s in D["seats"] for n in s if n != "EGO"})
    abh.assert_leakage_free(seen)
    meta["fit_seat_names"] = seen
    print("recorded DR", fit["X"].shape, val["X"].shape, mt["X"].shape, f"{time.time() - t0:.0f}s", flush=True)

    # 1. filters (DR fit only)
    _, phi, lp_hand = base_bank(fit, {k: np.zeros(abh.K_PHI, np.float32) for k in abh.GAMMAS})
    betas = {k: abh.fit_filter(abh.disc_cumsum(phi, g), lp_hand, fit["y"]).astype(np.float32)
             for k, g in abh.GAMMAS.items()}
    meta["filter_beta"] = {k: [round(float(v), 5) for v in b] for k, b in betas.items()}
    print("betas", meta["filter_beta"], flush=True)

    # 2. tracker (DR fit, DR val for selection)
    banks = {"fit": base_bank(fit, betas)[0], "val": base_bank(val, betas)[0], "match": base_bank(mt, betas)[0]}
    net, th = abh.train_tracker(trk_inputs(banks["fit"]), fit["y"], trk_inputs(banks["val"]), val["y"])
    meta["tracker"] = th
    rng = np.random.default_rng(7)   # placebo: same recipe on shuffled DR labels, must read nothing beyond the hand
    pnet, pth = abh.train_tracker(trk_inputs(banks["fit"]), rng.permutation(fit["y"]), trk_inputs(banks["val"]),
                                  rng.permutation(val["y"]))
    meta["tracker_placebo"] = pth
    print("tracker", th, flush=True)

    def full(bank):
        return np.concatenate([bank, run_tracker(net, trk_inputs(bank))[:, :, None]], 2)

    # 3. AdaShare settings, selected on DR fixed tables only
    mlq = full(banks["match"])
    vlq = full(banks["val"])
    w0 = np.exp(-np.array([-vlq[:, :, e][np.arange(len(val["y"])), :, val["y"]].mean() for e in range(len(abh.ALL))]))
    w0_opts = {"uniform": None, "val_prior": w0 / w0.sum(), "trk_heavy": np.r_[np.full(6, 0.5 / 6), 0.5]}
    sel = {}
    for wn, wv in w0_opts.items():
        for eta in ETAS:
            P, _ = match_eval(mlq, mt["y"], mt["h0"], eta, wv)
            sel[f"{wn}|{eta}"] = round(float(-np.log(np.clip(P[np.arange(len(P)), :, mt["y"]], 1e-9, 1)).mean()), 5)
    best = min(sel, key=sel.get)
    w_name, eta = best.split("|")[0], float(best.split("|")[1])
    meta["adashare_select"] = dict(nll_by_setting=sel, chosen=best)
    print("adashare select", best, sel[best], flush=True)

    torch.save(dict(betas={k: torch.from_numpy(v) for k, v in betas.items()}, gammas=abh.GAMMAS,
                    tracker=net.state_dict(), tracker_H=net.H, pool_enc=POOL_ENC, dr_enc=DR_ENC, eta=eta,
                    w0=None if w0_opts[w_name] is None else torch.from_numpy(np.asarray(w0_opts[w_name], np.float64)),
                    alphas=torch.from_numpy(abh.ALPHAS), experts=list(abh.ALL), fit_seat_names=seen),
               out / "bundle.pt")

    # 4. test tables
    res = {}
    for t, blk in UA.TEST_BLOCKS.items():
        D = record("table", t, blk, a.test_games, a.workers)
        lq = full(base_bank(D, betas)[0])
        y, h0 = D["y"], D["h0"]
        r = {e: summarize_probs(np.exp(lq[:, :, i]), y, h0) for i, e in enumerate(abh.ALL)}
        r["linear_pool_uniform"] = summarize_probs(np.exp(lq[:, :, :6]).mean(2), y, h0)
        perm = np.random.default_rng(0).permutation(y)
        r["placebo_trk_scored_on_shuffled_labels"] = summarize_probs(np.exp(lq[:, :, 6]), perm, h0)
        r["placebo_trk_trained_on_shuffled_labels"] = summarize_probs(
            np.exp(run_tracker(pnet, trk_inputs(lq[:, :, :6]))), y, h0)
        P, W = match_eval(lq, y, h0, eta, w0_opts[w_name])
        r["match"] = summarize_probs(P, y, h0)
        Pp, _ = match_eval(lq, y, h0, eta, w0_opts[w_name], shuffle_seed=1)
        r["match_placebo_shuffled_updates"] = summarize_probs(Pp, y, h0)
        idx = np.arange(len(y)) % MATCH_LEN
        r["match_by_deal_index"] = {
            str(k): summarize_probs(P[idx == k], y[idx == k], [h0[i] for i in np.where(idx == k)[0]])["t239"]
            for k in (0, 1, 2, 4, 9, 14, 19, 24)}
        r["match_weights_mean_last_deal"] = dict(zip(abh.ALL, np.round(W[idx == MATCH_LEN - 1].mean(0), 4).tolist()))
        res[t] = r
        print(t, {k: (v["t239"], v["ece239"]) for k, v in r.items() if isinstance(v, dict) and "t239" in v},
              flush=True)
    meta.update(scores=res, wall_s=round(time.time() - t0))
    (out / "belief.json").write_text(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()

"""T-5894 open-loop encoder diagnostic on T_clean (Geoff, 2026-11-25).

Question: is slot_exog's T_eval gain over base_cc (+21) and its near-zero T_clean gain (+2) quote leakage, or is the
T_eval-trained encoder (teval_quotes_trades.pt) just out of distribution on T_clean's opponents?

  1. Record PPOv2-ego trajectories on T_clean (Bayesian, fig.AdaptiveMM, PPO_REF).
  2. Train tclean_quotes_trades (opponly mask, hand-prior residual GRU, same recipe as E2a) and a matched placebo
     (same recipe, labels shuffled across games) on T_clean train games.
  3. Score on held-out T_clean games: MI bits (2 - CE), delta over the exact hand prior and over card-count, accuracy,
     and calibration (ECE). Known-answer canary first: a true-goal provider must score ~2 bits and the hand prior
     must equal itself, or the run stops.
  4. Plug-in $/game on T_clean for PPOv2 and Bayesian actors, paired per deal against hand_only and card_count.

Seed blocks (disjoint from E2a 300k-321k, ladder pilot 500k-520k, confirm 600k):
  train 700_000.., test 710_000.., plug-in 720_000..
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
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
from figgie.rl.neon_belief import CHECK_TICKS, FEATURE_MASKS, TABLES, load_ppo_cached, make_opp  # noqa: E402
from neon_e1_voi import eval_probs_by_tick  # noqa: E402
from neon_e2a_ablation import _plugin_worker, _RecorderAgent, train_masked_gru  # noqa: E402
from t5894_prov import provenance  # noqa: E402

TABLE = "T_clean"
TEVAL_ENC = ROOT / "encoders/neon_e2a/teval_quotes_trades.pt"
PPO = str(ROOT / "checkpoints/ppo_v2.pt")


def _record_chunk(job):
    rec_kind, deal_seeds = job
    torch.set_num_threads(1)
    net = load_ppo_cached(PPO) if rec_kind == "PPOv2" else None
    out = []
    for g in deal_seeds:
        names = ["EGO"] + TABLES[TABLE]
        rot = g % 4
        seated = names[rot:] + names[:rot]
        ego_seat = seated.index("EGO")
        ego = _RecorderAgent(rec_kind, net=net, seed=g * 10 + ego_seat)
        agents = [ego if n == "EGO" else make_opp(n, seed=g * 10 + i, ppo_ckpt=PPO) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs).astype(np.float32)))
    return out


def record(start, n, workers):
    seeds = list(range(start, start + n))
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_record_chunk, [("PPOv2", seeds[w::workers]) for w in range(workers)])
                      for r in c), key=lambda r: r[0])
    T = min(r[3].shape[0] for r in got)
    return (np.stack([r[3][:T] for r in got]), np.array([r[1] for r in got], np.int64), [r[2] for r in got])


def ece(probs, y, bins=10):
    """Expected calibration error of the argmax probability (pure)."""
    conf, pred = probs.max(1), probs.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def score(probs, y):
    """Per-tick acc, ce, mi (eval_probs_by_tick) plus ECE (pure)."""
    out = eval_probs_by_tick(probs, y)
    for t in CHECK_TICKS:
        out[str(t)]["ece"] = round(ece(np.clip(probs[:, t], 1e-6, 1), y), 4)
    return out


@torch.no_grad()
def enc_probs(path, X, h0):
    """Open-loop goal probabilities [G, T, 4] for an E2a-format encoder (same forward as eval_openloop_masked)."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    gru = torch.nn.GRU(d["in_dim"], d["hidden"], batch_first=True).eval()
    head = torch.nn.Linear(d["hidden"], 4).eval()
    gru.load_state_dict(d["gru"]); head.load_state_dict(d["head"])
    mask = FEATURE_MASKS[d["mask_kind"]]
    Xu = X * mask[None, None, :] if mask is not None else X
    Xn = ((Xu - d["mu"].numpy()) / d["sd"].numpy()).astype(np.float32)
    lp = np.log(np.clip(np.array([goal_posterior(h) for h in h0], np.float32), 1e-6, 1))[:, None, :]
    out = []
    for b in range(0, len(Xn), 256):
        h, _ = gru(torch.from_numpy(Xn[b:b + 256]))
        out.append(torch.softmax(head(h) + torch.from_numpy(lp[b:b + 256]), -1).numpy())
    return np.concatenate(out)


def t95(d):
    d = np.asarray(d, float)
    from scipy import stats
    return float(d.mean()), float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/t5894/tclean_diag"))
    ap.add_argument("--train-games", type=int, default=6000)
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--plugin-games", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    meta = dict(provenance=provenance(), host=socket.gethostname(), gpu=os.environ.get("PHYS_GPU"),
                job=os.environ.get("T5894_JOB"), args=vars(a), started=time.strftime("%F %T"))

    X_te, y_te, h0_te = record(710_000, a.test_games, a.workers)
    hand = np.repeat(np.array([goal_posterior(h) for h in h0_te])[:, None, :], X_te.shape[1], 1)
    cc = X_te[:, :, 45:49].astype(np.float64)
    truth = np.full_like(hand, 1e-6)
    truth[np.arange(len(y_te)), :, y_te] = 1.0
    y_null = np.random.default_rng(0).permutation(y_te)
    canary = dict(true_goal_mi=score(truth, y_te)["239"]["mi_bits"],             # known answer: ~2 bits
                  hand_shuffled_label_mi=score(hand, y_null)["239"]["mi_bits"])  # null: no signal, <= ~0
    meta["canary"] = canary
    meta["canary_pass"] = canary["true_goal_mi"] > 1.99 and canary["hand_shuffled_label_mi"] < 0.05
    print("canary", canary, flush=True)
    if not meta["canary_pass"]:
        (out / "diag.json").write_text(json.dumps(meta, indent=1))
        raise SystemExit("canary failed: evaluator does not score a known answer correctly")
    print(f"recorded test {X_te.shape} in {time.time() - t0:.0f}s", flush=True)

    X_tr, y_tr, h0_tr = record(700_000, a.train_games, a.workers)
    print(f"recorded train {X_tr.shape} at {time.time() - t0:.0f}s", flush=True)
    enc_dir = out / "encoders"
    encs = {"teval_quotes_trades": TEVAL_ENC}
    train = {}
    for name, placebo in (("tclean_quotes_trades", False), ("tclean_placebo", True)):
        p = enc_dir / f"{name}.pt"
        train[name] = train_masked_gru(name, X_tr, y_tr, h0_tr, p, mask_kind="opponly", placebo=placebo,
                                       epochs=a.epochs, device=dev)
        encs[name] = p
        print(name, train[name], flush=True)
    del X_tr

    openloop = {"hand_only": score(hand, y_te), "card_count": score(cc, y_te)}
    for name, p in encs.items():
        openloop[name] = score(enc_probs(p, X_te, h0_te).astype(np.float64), y_te)
    delta = {name: {k: {str(t): round(openloop[name][str(t)]["mi_bits"] - openloop[k][str(t)]["mi_bits"], 4)
                        for t in CHECK_TICKS} for k in ("hand_only", "card_count")} for name in encs}
    print("open-loop t120/t239 mi:", {k: (v["120"]["mi_bits"], v["239"]["mi_bits"]) for k, v in openloop.items()},
          flush=True)

    deals = list(range(720_000, 720_000 + a.plugin_games))
    arms = ["hand_only", "card_count", *encs]
    plugin = {}
    with Pool(a.workers) as pool:
        for actor in ("PPOv2", "Bayesian"):
            prof = {}
            for arm in arms:
                ep = None if arm in ("hand_only", "card_count") else str(encs[arm])
                rows = pool.map(_plugin_worker, [(actor, TABLE, arm, ep, d, PPO) for d in deals])
                prof[arm] = np.array([r["profit"] for r in rows])
            plugin[actor] = {arm: dict(mean=float(v.mean()),
                                       minus_hand=t95(v - prof["hand_only"]),
                                       minus_cc=t95(v - prof["card_count"])) for arm, v in prof.items()}
            np.savez(out / f"plugin_{actor}.npz", **prof)
            print(actor, {k: (round(v["mean"], 2), [round(x, 2) for x in v["minus_hand"]]) for k, v in
                          plugin[actor].items()}, flush=True)

    meta.update(train=train, openloop=openloop, delta_mi=delta, plugin=plugin, wall_s=round(time.time() - t0),
                plugin_ci="95% t interval over per-deal paired differences (one encoder, deals are the unit)")
    (out / "diag.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out / "diag.json", flush=True)


if __name__ == "__main__":
    main()

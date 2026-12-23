"""T-5894 matched-pool belief encoder (proposal to Geoff, 2026-11-30, after the tclean encoder failed the gate).

The tclean encoder, trained on pure T_clean games, keeps only +0.25 bits over the hand prior (ECE 0.19) once 30% of
the seats are PFSP snapshots (pool_gate, 71c4094a). Here the same recipe (opponly mask, hand-prior residual GRU,
matched placebo) is trained on games from the matched training pool itself, then put through Geoff's binding gate.

  1. Record held-out matched-pool test games (750_000..) and check the known-answer canary.
  2. Record matched-pool train games (740_000..) and train pool_quotes_trades plus pool_placebo.
  3. Score all encoders on the held-out matched-pool games and on pure T_clean games (710_000.., the diag's test
     block), then apply Geoff's three gates (RULE). The pilot launches only if all three pass.
Exits 3 when the gate fails (not under SMOKE=1). No PPO here.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
from neon_e2a_ablation import train_masked_gru  # noqa: E402
from t5894_ladder import TCLEAN_ENC, bc_path  # noqa: E402
from t5894_pool_gate import _chunk, gate_verdict  # noqa: E402
from t5894_prov import provenance  # noqa: E402
from t5894_tclean_diag import enc_probs, record, score  # noqa: E402

POOL_ENC = "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"


def record_pool(start, n, workers, snap):
    seeds = list(range(start, start + n))
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_chunk, [(seeds[w::workers], snap) for w in range(workers)]) for r in c),
                     key=lambda r: r[0])
    T = min(r[3].shape[0] for r in got)
    return np.stack([r[3][:T] for r in got]), np.array([r[1] for r in got], np.int64), [r[2] for r in got]


def hand_probs(h0, T):
    return np.repeat(np.array([goal_posterior(h) for h in h0])[:, None, :], T, 1)


def evaluate(encs, X, y, h0):
    """MI/ECE for every encoder and the hand prior, and each encoder's delta bits over the hand prior."""
    s_hand = score(hand_probs(h0, X.shape[1]), y)
    out = {"hand_only": {t: s_hand[t] for t in ("120", "239")}}
    for name, p in encs.items():
        s = score(enc_probs(p, X, h0).astype(np.float64), y)
        out[name] = {t: s[t] for t in ("0", "120", "239")}
        out[name]["delta_bits_over_hand"] = {t: round(s[t]["mi_bits"] - s_hand[t]["mi_bits"], 4)
                                             for t in ("120", "239")}
    return out


def rescore(a):
    """Safeguard: the PFSP seats drift from the BC net during PPO. Rescore on games against a later snapshot."""
    out = Path(a.out)
    encs = {n: out / "encoders" / f"{n}.pt" for n in ("pool_quotes_trades", "pool_placebo")}
    encs["tclean_quotes_trades"] = ROOT / TCLEAN_ENC
    X, y, h0 = record_pool(760_000, a.test_games, a.workers, a.rescore)
    res = dict(snapshot=a.rescore, snapshot_meta={k: v for k, v in torch.load(a.rescore, map_location="cpu",
                                                                              weights_only=False).items()
                                                  if k in ("update", "arm", "seed")},
               games=a.test_games, provenance=provenance(), scores=evaluate(encs, X, y, h0))
    (out / f"rescore_{Path(a.rescore).parent.name}.json").write_text(json.dumps(res, indent=1, default=str))
    print({n: (v["delta_bits_over_hand"]["239"], v["239"]["ece"]) for n, v in res["scores"].items() if n != "hand_only"},
          flush=True)


RULE = ("1 canary pass and pool_placebo <= +0.02 bits over hand on the matched pool, 2 pool_quotes_trades on held-out "
        "matched-pool games >= +0.50 bits and ECE <= 0.12, 3 on held-out pure T_clean >= +0.70 bits and ECE <= 0.08 "
        "(all at t239). Geoff, 2026-11-30")


def three_gates(canary_pass, pool_eval, tc_eval):
    """Pure: Geoff's three gates for auto-launching the pilot."""
    g, t = pool_eval["pool_quotes_trades"], tc_eval["pool_quotes_trades"]
    return dict(canary_placebo=bool(canary_pass and pool_eval["pool_placebo"]["delta_bits_over_hand"]["239"] <= 0.02),
                matched_pool=gate_verdict(g["delta_bits_over_hand"]["239"], g["239"]["ece"]),
                pure_tclean=bool(t["delta_bits_over_hand"]["239"] >= 0.70 and t["239"]["ece"] <= 0.08))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/t5894/pool_enc"))
    ap.add_argument("--train-games", type=int, default=6000)
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128, help="BC width used as the PFSP snapshot")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--rescore", default=None, help="snapshot ckpt: only rescore the trained encoders on matched-pool "
                    "games with this snapshot in the PFSP seats (760_000..), no training, no gate")
    a = ap.parse_args()
    if a.rescore:
        return rescore(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    snap = str(bc_path(a.hidden, "tclean"))
    meta = dict(provenance=provenance(), host=socket.gethostname(), job=os.environ.get("COMPUTE_JOB_ID"),
                args=vars(a), snapshot=snap, started=time.strftime("%F %T"))

    X_te, y_te, h0_te = record_pool(750_000, a.test_games, a.workers, snap)
    hand = hand_probs(h0_te, X_te.shape[1])
    truth = np.full_like(hand, 1e-6)
    truth[np.arange(len(y_te)), :, y_te] = 1.0
    canary = dict(true_goal_mi=score(truth, y_te)["239"]["mi_bits"],
                  hand_shuffled_label_mi=score(hand, np.random.default_rng(0).permutation(y_te))["239"]["mi_bits"])
    meta.update(canary=canary, canary_pass=canary["true_goal_mi"] > 1.99 and canary["hand_shuffled_label_mi"] < 0.05)
    print("canary", canary, f"test {X_te.shape} at {time.time() - t0:.0f}s", flush=True)
    if not meta["canary_pass"]:
        (out / "pool_enc.json").write_text(json.dumps(meta, indent=1))
        raise SystemExit("canary failed")

    X_tr, y_tr, h0_tr = record_pool(740_000, a.train_games, a.workers, snap)
    print(f"train {X_tr.shape} at {time.time() - t0:.0f}s", flush=True)
    encs, train = {"tclean_quotes_trades": ROOT / TCLEAN_ENC}, {}
    for name, placebo in (("pool_quotes_trades", False), ("pool_placebo", True)):
        p = out / "encoders" / f"{name}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        train[name] = train_masked_gru(name, X_tr, y_tr, h0_tr, p, mask_kind="opponly", placebo=placebo,
                                       epochs=a.epochs, device=dev)
        encs[name] = p
        print(name, train[name], flush=True)
    del X_tr

    pool_eval = evaluate(encs, X_te, y_te, h0_te)
    X_tc, y_tc, h0_tc = record(710_000, a.test_games, a.workers)
    tc_eval = evaluate(encs, X_tc, y_tc, h0_tc)
    gates = three_gates(meta["canary_pass"], pool_eval, tc_eval)
    passed = all(gates.values())
    meta.update(passed=passed, gates=gates, rule=RULE, train=train, matched_pool=pool_eval, pure_tclean=tc_eval,
                wall_s=round(time.time() - t0))
    (out / "pool_enc.json").write_text(json.dumps(meta, indent=1))
    for k in ("matched_pool", "pure_tclean"):
        print(k, {n: (v["delta_bits_over_hand"]["239"], v["239"]["ece"]) for n, v in meta[k].items()
                  if n != "hand_only"}, flush=True)
    print("gates", gates, "passed", passed, flush=True)
    if not passed and os.environ.get("SMOKE") != "1":
        raise SystemExit(3)


if __name__ == "__main__":
    main()

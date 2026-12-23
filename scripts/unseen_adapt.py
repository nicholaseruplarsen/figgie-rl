"""Unseen-opponent belief adaptation (Geoff, Track 1, 2026-12-06).

Why does the matched-pool encoder (pool_quotes_trades.pt) lose its read on T_heldout (AdaptiveMM, PotMM, Hoarder),
and can a domain-randomized encoder, or online calibration from goals revealed at the end of earlier deals at the same
table, get it back without ever training on PotMM or Hoarder?

  diag   record PPOv2-ego test games with the eval's own seating on T_clean_rs, T_eval and T_heldout, record a
         domain-randomized (DR) training set, train DR encoders, and score every encoder: bits over the exact hand
         prior, accuracy and ECE at t120/t239, temperature scaling, and an online session simulation.

Leakage rule. The DR pool never seats a T_heldout-only agent (fb.PotMM, fa.TheHoarder) or anything sharing PotMM's
quoting engine (ValueMM family: fb.HandMM, fb.FlowMM, fb.ConstVal, fb.PotValShuffled). It also leaves out the
T_eval-only quoters (FairValue, MarketMaker), so T_eval is a second unseen-opponent table. fig.AdaptiveMM is in the
training pool already (T_clean), so it is not new here. Model selection uses DR validation games only.

Online calibration. Figgie reveals the goal suit when a deal ends, so after k deals at one table an agent has k
labelled trajectories of its own observations. The session simulation refits a small adapter (temperature, or the
linear head with an L2 pull to the frozen head) on deals 0..k-1 and scores deal k onward, in blocks.

Seed blocks (disjoint from every earlier one): tests T_clean_rs 850_000, T_eval 855_000, T_heldout 860_000,
DR train 920_000.., DR seat draws use their own RNG. No PPO here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.belief import goal_posterior  # noqa: E402
from figgie.engine import play  # noqa: E402
from figgie.rl.features import FLOW_DIM  # noqa: E402
from figgie.rl.neon_belief import FEATURE_MASKS, TABLES, load_ppo_cached, make_opp  # noqa: E402
from neon_e2a_ablation import _RecorderAgent  # noqa: E402
from t5894_prov import provenance  # noqa: E402
from t5894_tclean_diag import score  # noqa: E402

PPO = str(ROOT / "checkpoints/ppo_v2.pt")
POOL_ENC = ROOT / "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"
POOL_PLACEBO = ROOT / "results/t5894/pool_enc/encoders/pool_placebo.pt"
TCLEAN_POOL = ("Bayesian", "fig.AdaptiveMM", "PPO_REF")
HELDOUT_ONLY = ("fb.PotMM", "fa.TheHoarder")
EXCLUDED = HELDOUT_ONLY + ("fb.HandMM", "fb.FlowMM", "fb.ConstVal", "fb.PotValShuffled", "FairValue", "MarketMaker")
DR_POOL = ("Bayesian", "fig.AdaptiveMM", "PPO_REF", "Conservative", "Random", "fig.Fundamental", "fig.BayesianMM",
           "fig.Momentum", "fig.Random", "fb.FixedSpread", "fb.Momentum", "fb.Random", "fa.TiltInventory",
           "fa.Spread", "fa.Seller", "fa.Noisy", "fa.PickOff", "fa.PrayingMantis")
TEST_BLOCKS = {"T_clean_rs": 850_000, "T_eval": 855_000, "T_heldout": 860_000}
DR_BLOCK = 920_000
# opponent blocks of the 85-d flow features, one row per opponent j = 0..2 (own seat excluded, rotated from EGO)
OPP_BLOCKS = [[9 + j] + list(range(16 + 4 * j, 20 + 4 * j)) + list(range(32 + 4 * j, 36 + 4 * j))
              + list(range(69 + 4 * j, 73 + 4 * j)) for j in range(3)]


# ----------------------------------------------------------------------------------------------- pure core
def leakage_audit(pool=DR_POOL):
    """Pure: the DR pool shares no agent with the excluded set, and each heldout-only agent is excluded."""
    return dict(pool=list(pool), excluded=list(EXCLUDED), overlap=sorted(set(pool) & set(EXCLUDED)),
                heldout_only_excluded=all(a in EXCLUDED for a in HELDOUT_ONLY),
                ok=not (set(pool) & set(EXCLUDED)))


def dr_seats(g, p_tclean, pool=DR_POOL):
    """Pure: seat names for DR game g. EGO at g mod 4; each other seat iid, from the T_clean trio with p_tclean,
    else uniform over the DR pool."""
    rng = random.Random(g * 104_729 + 3)
    seats = []
    for i in range(4):
        if i == g % 4:
            seats.append("EGO")
        else:
            seats.append(rng.choice(TCLEAN_POOL) if rng.random() < p_tclean else rng.choice(pool))
    return seats


def table_seats(table, g):
    """Pure: the evaluator's seating (neon_e2b_train_eval.seat_table, copied to avoid its heavy imports)."""
    if table.endswith("_rs"):
        opps = list(TABLES[table[:-3]])
        random.Random(g * 7919 + 13).shuffle(opps)
        slots = ["EGO"] + opps
    else:
        slots = ["EGO"] + TABLES[table]
    rot = g % 4
    return slots[rot:] + slots[:rot]


def perm_index(perm):
    """Pure: an 85-long gather index that reorders the three opponent blocks by perm."""
    idx = np.arange(FLOW_DIM)
    for j_new, j_old in enumerate(perm):
        idx[OPP_BLOCKS[j_new]] = OPP_BLOCKS[j_old]
    return idx


PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def symmetrize(v):
    """Pure: average a per-feature statistic over the three opponent blocks (so seat permutations keep it)."""
    v = v.copy()
    m = np.mean([v[b] for b in OPP_BLOCKS], 0)
    for b in OPP_BLOCKS:
        v[b] = m
    return v


def hand_logp(h0, T):
    p = np.clip(np.array([goal_posterior(h) for h in h0], np.float32), 1e-6, 1)
    return np.repeat(np.log(p)[:, None, :], T, 1)


def delta_bits(probs, y, h0):
    """Pure: score() plus bits over the hand prior at t120 and t239."""
    s = score(probs.astype(np.float64), y)
    sh = score(np.exp(hand_logp(h0, probs.shape[1])).astype(np.float64), y)
    return dict(t120=dict(s["120"], delta_bits=round(s["120"]["mi_bits"] - sh["120"]["mi_bits"], 4)),
                t239=dict(s["239"], delta_bits=round(s["239"]["mi_bits"] - sh["239"]["mi_bits"], 4)),
                hand_mi_t239=sh["239"]["mi_bits"])


def fit_temperature(logits, y):
    """Pure: the scalar T minimising CE of softmax(logits / T) (logits [N, 4], y [N])."""
    lt = torch.from_numpy(np.asarray(logits, np.float32))
    yt = torch.from_numpy(np.asarray(y, np.int64))
    best = (1.0, float("inf"))
    for T in np.exp(np.linspace(math.log(0.25), math.log(8), 61)):
        ce = float(F.cross_entropy(lt / T, yt))
        if ce < best[1]:
            best = (float(T), ce)
    return best[0]


def adapt_head(H, lp, y, W0, b0, lam, steps=150, lr=0.05):
    """Pure (torch, CPU): fine-tune the linear head on labelled games with an L2 pull to the frozen head.
    H [N, T', hid], lp [N, T', 4] hand log-prior, y [N]. Returns (W, b)."""
    Ht, Lp = torch.from_numpy(H).float(), torch.from_numpy(lp).float()
    Y = torch.from_numpy(y).long()[:, None].expand(-1, H.shape[1]).reshape(-1)
    W0t, b0t = torch.from_numpy(W0).float(), torch.from_numpy(b0).float()
    W, b = W0t.clone().requires_grad_(True), b0t.clone().requires_grad_(True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        logits = Ht @ W.T + b + Lp
        loss = F.cross_entropy(logits.reshape(-1, 4), Y) + lam * ((W - W0t) ** 2).sum() + lam * ((b - b0t) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach().numpy(), b.detach().numpy()


# ----------------------------------------------------------------------------------------------- shell
def _rec_chunk(job):
    kind, arg, seeds = job
    torch.set_num_threads(1)
    net = load_ppo_cached(PPO)
    out = []
    for g in seeds:
        seated = dr_seats(g, arg) if kind == "dr" else table_seats(arg, g)
        ego_seat = seated.index("EGO")
        ego = _RecorderAgent("PPOv2", net=net, seed=g * 10 + ego_seat)
        agents = [ego if n == "EGO" else make_opp(n, seed=g * 10 + i, ppo_ckpt=PPO) for i, n in enumerate(seated)]
        res = play(agents, seed=1_000_000 + g)
        out.append((g, int(res.game.goal), ego.hand0, np.stack(ego.xs).astype(np.float32), seated))
    return out


def record(kind, arg, start, n, workers):
    seeds = list(range(start, start + n))
    with Pool(workers) as pool:
        got = sorted((r for c in pool.map(_rec_chunk, [(kind, arg, seeds[w::workers]) for w in range(workers)])
                      for r in c), key=lambda r: r[0])
    T = min(r[3].shape[0] for r in got)
    return (np.stack([r[3][:T] for r in got]), np.array([r[1] for r in got], np.int64), [r[2] for r in got],
            [r[4] for r in got])


def train_enc(name, X, y, h0, out_path, *, mask_kind="opponly", aug=True, placebo=False, hidden=128, epochs=20,
              batch=128, device="cpu", wd=1e-4, lr=3e-3):
    """Same format and recipe as neon_e2a_ablation.train_masked_gru (hand-prior residual GRU, best-val
    checkpoint), plus symmetric normalisation and per-game opponent-seat permutation augmentation."""
    torch.manual_seed(0)
    lp = hand_logp(h0, X.shape[1])
    Xr = X[np.random.default_rng(0).permutation(len(y))] if placebo else X
    mask = FEATURE_MASKS[mask_kind]
    Xu = Xr * mask[None, None, :] if mask is not None else Xr
    mu = symmetrize(Xu.reshape(-1, FLOW_DIM).mean(0)).astype(np.float32)
    sd = (symmetrize(Xu.reshape(-1, FLOW_DIM).std(0)) + 1e-6).astype(np.float32)
    dev = torch.device(device)
    Xn = torch.from_numpy(((Xu - mu) / sd).astype(np.float32)).to(dev)
    LP, Y = torch.from_numpy(lp).to(dev), torch.from_numpy(y).to(dev)
    perm = np.random.default_rng(1).permutation(len(y))
    nv = max(1, len(y) // 10)
    va, tr = torch.from_numpy(perm[:nv]).to(dev), torch.from_numpy(perm[nv:]).to(dev)
    PIDX = torch.from_numpy(np.stack([perm_index(p) for p in PERMS])).to(dev)
    gru = torch.nn.GRU(FLOW_DIM, hidden, batch_first=True).to(dev)
    head = torch.nn.Linear(hidden, 4).to(dev)
    torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)
    opt = torch.optim.Adam(list(gru.parameters()) + list(head.parameters()), lr=lr, weight_decay=wd)

    def val_loss():
        gru.eval(); head.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in va.split(512):
                o, _ = gru(Xn[b])
                lg = head(o) + LP[b]
                tot += float(F.cross_entropy(lg.reshape(-1, 4), Y[b][:, None].expand(-1, lg.shape[1]).reshape(-1),
                                             reduction="sum"))
                n += lg.shape[0] * lg.shape[1]
        return tot / n

    best, best_ep = val_loss(), 0
    best_state = ({k: v.cpu().clone() for k, v in gru.state_dict().items()},
                  {k: v.cpu().clone() for k, v in head.state_dict().items()})
    gen = torch.Generator(device="cpu").manual_seed(0)
    hist = []
    for ep in range(1, epochs + 1):
        gru.train(); head.train()
        s, n = 0.0, 0
        for bi in tr[torch.randperm(len(tr), generator=gen).to(dev)].split(batch):
            xb = Xn[bi]
            if aug:
                pid = torch.randint(0, len(PERMS), (len(bi),), device=dev)
                xb = torch.gather(xb, 2, PIDX[pid][:, None, :].expand(-1, xb.shape[1], -1))
            o, _ = gru(xb)
            lg = head(o) + LP[bi]
            loss = F.cross_entropy(lg.reshape(-1, 4), Y[bi][:, None].expand(-1, lg.shape[1]).reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            s += float(loss) * len(bi); n += len(bi)
        vl = val_loss()
        hist.append(dict(epoch=ep, train=round(s / n, 4), val=round(vl, 4)))
        if vl < best:
            best, best_ep = vl, ep
            best_state = ({k: v.cpu().clone() for k, v in gru.state_dict().items()},
                          {k: v.cpu().clone() for k, v in head.state_dict().items()})
        print(name, hist[-1], flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(gru=best_state[0], head=best_state[1], mu=torch.from_numpy(mu), sd=torch.from_numpy(sd),
                    in_dim=FLOW_DIM, hidden=hidden, every_tick=True, mask_kind=mask_kind,
                    opp_only=(mask_kind == "opponly"), residual=True, residual_base="hand", placebo=placebo,
                    best_epoch=best_ep, dr_pool=list(DR_POOL), seat_aug=aug), out_path)
    return dict(name=name, mask_kind=mask_kind, aug=aug, placebo=placebo, hidden=hidden, best_epoch=best_ep,
                best_val=round(best, 4), n_train=int(len(tr)), hist=hist)


@torch.no_grad()
def enc_forward(path, X, h0):
    """(probs [G,T,4], hidden [G,T,hid], head W, head b) for an E2a-format encoder."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    gru = torch.nn.GRU(d["in_dim"], d["hidden"], batch_first=True).eval()
    head = torch.nn.Linear(d["hidden"], 4).eval()
    gru.load_state_dict(d["gru"]); head.load_state_dict(d["head"])
    mask = FEATURE_MASKS[d["mask_kind"]]
    Xu = X * mask[None, None, :] if mask is not None else X
    Xn = ((Xu - d["mu"].numpy()) / d["sd"].numpy()).astype(np.float32)
    lp = hand_logp(h0, X.shape[1])
    Hs, Ps = [], []
    for b in range(0, len(Xn), 256):
        h, _ = gru(torch.from_numpy(Xn[b:b + 256]))
        Hs.append(h.numpy().astype(np.float32))
        Ps.append(torch.softmax(head(h) + torch.from_numpy(lp[b:b + 256]), -1).numpy())
    return np.concatenate(Ps), np.concatenate(Hs), head.weight.numpy().copy(), head.bias.numpy().copy()


def session_sim(P, H, W0, b0, y, h0, block=100, lam=1e-3, ticks_sub=4):
    """Online calibration along the deal sequence: before block k, fit temperature and an L2-pulled head on all earlier
    deals (labels revealed at deal end) and score the block. Returns per-block delta bits at t239 for frozen, temp,
    head; and cumulative means after warm-up."""
    G = len(y)
    lp = hand_logp(h0, P.shape[1])
    tsel = list(range(0, P.shape[1], ticks_sub)) + [P.shape[1] - 1]
    rows = []
    for k in range(block, G, block):
        past, cur = slice(0, k), slice(k, min(G, k + block))
        logit_past = np.log(np.clip(P[past][:, tsel], 1e-6, 1)).reshape(-1, 4)
        T = fit_temperature(logit_past, np.repeat(y[past], len(tsel)))
        W, b = adapt_head(H[past][:, tsel], lp[past][:, tsel], y[past], W0, b0, lam)
        pc = P[cur]
        pt = torch.softmax(torch.from_numpy(np.log(np.clip(pc, 1e-6, 1)) / T), -1).numpy()
        ph = torch.softmax(torch.from_numpy(H[cur] @ W.T + b + lp[cur]), -1).numpy()
        hc = [h0[i] for i in range(cur.start, cur.stop)]
        r = dict(k=k, T=round(T, 3))
        for nm, pp in (("frozen", pc), ("temp", pt), ("head", ph)):
            d = delta_bits(pp, y[cur], hc)
            r[nm] = dict(t120=d["t120"]["delta_bits"], t239=d["t239"]["delta_bits"], ece239=d["t239"]["ece"],
                         acc239=d["t239"]["acc"])
        rows.append(r)
        print("session", r, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/unseen_adapt/stageA"))
    ap.add_argument("--test-games", type=int, default=2000)
    ap.add_argument("--dr-games", type=int, default=24000)
    ap.add_argument("--p-tclean", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--session-block", type=int, default=100)
    a = ap.parse_args()
    if os.environ.get("SMOKE") == "1":          # compute's pre-flight: the same path, tiny
        a.test_games, a.dr_games, a.epochs, a.session_block = 40, 60, 1, 10
    torch.set_num_threads(min(8, a.workers))
    out = Path(a.out)
    (out / "encoders").mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    audit = leakage_audit()
    assert audit["ok"], audit
    meta = dict(provenance=provenance(), host=socket.gethostname(), job=os.environ.get("COMPUTE_JOB_ID"),
                args=vars(a), leakage_audit=audit, started=time.strftime("%F %T"))

    tests = {t: record("table", t, b, a.test_games, a.workers) for t, b in TEST_BLOCKS.items()}
    print("recorded tests", {t: v[0].shape for t, v in tests.items()}, f"{time.time() - t0:.0f}s", flush=True)
    y_ = tests["T_heldout"][1]
    hand = np.exp(hand_logp(tests["T_heldout"][2], tests["T_heldout"][0].shape[1]))
    truth = np.full_like(hand, 1e-6); truth[np.arange(len(y_)), :, y_] = 1.0
    meta["canary"] = dict(true_goal_mi=score(truth.astype(np.float64), y_)["239"]["mi_bits"],
                          hand_shuffled_mi=score(hand.astype(np.float64),
                                                 np.random.default_rng(0).permutation(y_))["239"]["mi_bits"])
    meta["canary_pass"] = meta["canary"]["true_goal_mi"] > 1.99 and (os.environ.get("SMOKE") == "1" or meta["canary"]["hand_shuffled_mi"] < 0.05)
    print("canary", meta["canary"], flush=True)
    if not meta["canary_pass"]:
        (out / "stageA.json").write_text(json.dumps(meta, indent=1))
        raise SystemExit("canary failed")

    X, y, h0, seats = record("dr", a.p_tclean, DR_BLOCK, a.dr_games, a.workers)
    seen = sorted({n for s in seats for n in s if n != "EGO"})
    assert not set(seen) & set(EXCLUDED), seen
    meta["dr_seat_names"] = seen
    print("recorded DR", X.shape, f"{time.time() - t0:.0f}s", flush=True)
    encs = {"pool_quotes_trades": POOL_ENC, "pool_placebo": POOL_PLACEBO}
    train = {}
    for name, kw in (("dr_opp_aug", dict(mask_kind="opponly", aug=True)),
                     ("dr_opp_noaug", dict(mask_kind="opponly", aug=False)),
                     ("dr_trades_aug", dict(mask_kind="trades_only", aug=True)),
                     ("dr_placebo", dict(mask_kind="opponly", aug=True, placebo=True))):
        p = out / "encoders" / f"{name}.pt"
        train[name] = train_enc(name, X, y, h0, p, epochs=a.epochs, device=dev, **kw)
        encs[name] = p
    del X
    meta["train"] = train

    scores, sessions, temps = {}, {}, {}
    for t, (Xt, yt, h0t, _) in tests.items():
        scores[t] = {}
        for name, p in encs.items():
            P, H, W0, b0 = enc_forward(p, Xt, h0t)
            scores[t][name] = delta_bits(P, yt, h0t)
            # zero-shot temperature, fit on T_clean_rs (in-distribution, legal) and on the table itself (diagnostic
            # only: uses this table's labels, never deployed)
            if t == "T_clean_rs":
                temps[name] = fit_temperature(np.log(np.clip(P, 1e-6, 1)).reshape(-1, 4), np.repeat(yt, P.shape[1]))
            Pz = torch.softmax(torch.from_numpy(np.log(np.clip(P, 1e-6, 1)) / temps[name]), -1).numpy()
            Tself = fit_temperature(np.log(np.clip(P, 1e-6, 1)).reshape(-1, 4), np.repeat(yt, P.shape[1]))
            Ps = torch.softmax(torch.from_numpy(np.log(np.clip(P, 1e-6, 1)) / Tself), -1).numpy()
            scores[t][name]["temp_clean_rs"] = dict(T=round(temps[name], 3), **{
                k: v for k, v in delta_bits(Pz, yt, h0t).items() if k != "hand_mi_t239"})
            scores[t][name]["temp_self_DIAGNOSTIC"] = dict(T=round(Tself, 3), **{
                k: v for k, v in delta_bits(Ps, yt, h0t).items() if k != "hand_mi_t239"})
            if t in ("T_heldout", "T_eval") and not name.endswith("placebo"):
                sessions[f"{t}|{name}"] = session_sim(P, H, W0, b0, yt, h0t, block=a.session_block)
            print(t, name, scores[t][name]["t239"], flush=True)
    meta.update(scores=scores, sessions=sessions, wall_s=round(time.time() - t0))
    (out / "stageA.json").write_text(json.dumps(meta, indent=1, default=str))
    for t in scores:
        print(t, {n: (v["t239"]["delta_bits"], v["t239"]["ece"], v["t239"]["acc"]) for n, v in scores[t].items()})
    (out / "stageA.done").write_text("ok\n")


if __name__ == "__main__":
    main()

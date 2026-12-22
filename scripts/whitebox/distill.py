"""Analysis 3: WhiteBox-style fit control. Plain refit vs symbolic structural features, for M2 and the oracle.

Mirrors WhiteBox's control (Stockfish 16 -> 19: refitting the existing terms gains ~0, explicit new structural
terms fitted to the stronger engine's evaluations gain): a ridge model reads only the observation (no GRU memory, no
neural hypernetwork) and is fitted to the network's outputs on recorded states.

  plain     [1, x]                       x = the 85-d observation, which already holds the 16 belief slots b
  +family   [1, x, b_k * phi(x)]         phi = suit-matched structural variables, one family at a time and cumulative
  random    [1, x, b_k * x_j]            the same number of interaction features with random (k, j): capacity control

Targets (M2, per h512 seed): the belief-dependent bilinear term d = sum_k (b_k - b_bar_k) W_k z (what mean-ablating
hyp_w removes), the full bilinear term, the full logits and the critic value. Oracle: its goal pathway (logits with
the true goal one-hot minus with a uniform one, same GRU state) and its full logits, with b := the goal one-hot.
Deal-disjoint split: first 75% of each seed's recorded deals train, the rest test. Ridge strength by validation.
Writes results/t5894/whitebox/metrics_distill.json and grafts/graft_{plain,sym}_h512_s{S}.pt (live test: ablate.py).

  python scripts/whitebox/distill.py --states ~/scratch/2026-12-05/wb_states
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_core as W  # noqa: E402
from decompose import kl, masked_softmax  # noqa: E402

LAMS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
TEST_SUB = 12000                                              # held-out states scored per seed


# ------------------------------------------------------------------ pure fitting core
def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge on standardised features with an unpenalised intercept; returns theta in raw feature space [F, A]
    (X[:, 0] must be the constant 1)."""
    if Y.ndim == 1:
        return ridge_fit(X, Y[:, None], lam)[:, 0]
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = (X[:, 1:] - mu) / sd
    ym = Y.mean(0)
    A = Xs.T @ Xs + lam * len(X) * np.eye(Xs.shape[1])
    B = np.linalg.solve(A, Xs.T @ (Y - ym))
    theta = np.zeros((X.shape[1], Y.shape[1]))
    theta[1:] = B / sd[:, None]
    theta[0] = ym - (mu / sd) @ B
    return theta


def r2(pred, y, m=None, centre=False):
    """R^2 over legal entries (m) of [N, A] targets; centre: remove each state's legal mean first (logits are
    shift-invariant)."""
    if y.ndim == 1:
        return float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    if centre:
        n = m.sum(-1, keepdims=True)
        pred = pred - np.where(m, pred, 0).sum(-1, keepdims=True) / n
        y = y - np.where(m, y, 0).sum(-1, keepdims=True) / n
    e = np.where(m, (pred - y) ** 2, 0).sum()
    yc = y - np.where(m, y, 0).sum() / m.sum() if not centre else y
    return float(1 - e / np.where(m, yc ** 2, 0).sum())


def fit_select(Xtr, Ytr, Xva, Yva, mva):
    best = None
    for lam in LAMS:
        th = ridge_fit(Xtr, Ytr, lam)
        s = r2(Xva @ th, Yva, mva, centre=Yva.ndim > 1) if Yva.ndim > 1 else r2(Xva @ th, Yva)
        if best is None or s > best[0]:
            best = (s, lam, th)
    return best[1], best[2]


def feature_sets(n_rand: int):
    fams = list(W.FAMILIES)
    sets = {"plain": ()}
    for f in fams:
        sets[f"plain+{f}"] = (f,)
    for i in range(1, len(fams) + 1):
        sets["cum:" + "+".join(fams[:i])] = tuple(fams[:i])
    sets[f"random:{n_rand}"] = (f"random:{n_rand}",)
    return sets


# ------------------------------------------------------------------ shell
@torch.no_grad()
def m2_run(path: Path, seed: int, sub: int, out_dir: Path) -> dict:
    d = W.open_states(path)                                   # memory-mapped; only the rows used are read
    deals = np.asarray(d["deal"])
    ud = np.unique(deals)
    tr_d, te_d = ud[: int(0.75 * len(ud))], ud[int(0.75 * len(ud)):]
    rng = np.random.default_rng(seed)
    tr = np.flatnonzero(np.isin(deals, tr_d))
    tr = np.sort(rng.choice(tr, min(sub, len(tr)), replace=False))
    va = tr[np.isin(deals[tr], tr_d[-len(tr_d) // 5:])]
    fi = tr[~np.isin(deals[tr], tr_d[-len(tr_d) // 5:])]
    te = np.flatnonzero(np.isin(deals, te_d))
    te = np.sort(rng.choice(te, min(TEST_SUB, len(te)), replace=False))
    R = np.r_[fi, va, te]                                     # rows actually used; indices below are positions in R
    fi, va, te = np.arange(len(fi)), len(fi) + np.arange(len(va)), len(fi) + len(va) + np.arange(len(te))
    net = W.build_net("m2_pool", 512, seed)
    aux = torch.load(out_dir / f"ablation_aux_h512_s{seed}.pt", weights_only=False)
    bb = torch.as_tensor(aux["b_bar"], dtype=torch.float32)
    X = torch.from_numpy(np.asarray(d["x"][R]))
    Z = torch.from_numpy(np.asarray(d["z_m2"][R]))
    m = np.asarray(d["mask"][R])
    u = net.hyp_w(Z).unflatten(-1, (16, -1))
    b = X[:, W.M2_IDX]
    dev = ((b - bb)[:, :, None] * u).sum(1).numpy()                     # belief-dependent bilinear term
    bil = (b[:, :, None] * u).sum(1).numpy()
    base = (net.actor(Z) + net.hyp_c(b) + (bb[None, :, None] * u).sum(1)).numpy()   # = mean_hyp_w logits
    del u
    full = base + dev
    val = net.critic(Z).squeeze(-1).numpy()
    zo = torch.from_numpy(np.asarray(d["z_oracle"][R]))
    orc = W.build_net("oracle", 512, seed)
    l_or = orc.actor(zo).numpy()
    n_int = W.n_sym(W.FAMILIES) - 86
    sets = feature_sets(n_int)
    res = {"n_train": int(len(fi)), "n_val": int(len(va)), "n_test": int(len(te)), "train_deals": [int(tr_d[0]), int(tr_d[-1])],
           "test_deals": [int(te_d[0]), int(te_d[-1])], "n_interaction_features": n_int, "sets": {}}
    p_full = masked_softmax(full[te], m[te])
    p_base = masked_softmax(base[te], m[te])
    p_or = masked_softmax(l_or[te], m[te])
    a_full, a_or = p_full.argmax(-1), p_or.argmax(-1)
    res["baseline_mean_hyp_w"] = dict(kl_m2_to=float(kl(p_full, p_base, m[te]).mean()),
                                      top1_m2=float((p_base.argmax(-1) == a_full).mean()),
                                      top1_oracle=float((p_base.argmax(-1) == a_or).mean()))
    res["m2_top1_oracle"] = float((a_full == a_or).mean())
    grafts = {}
    for name, fams in sets.items():
        F = W.sym_features(X, fams).double().numpy()
        row = {"n_features": int(F.shape[1]), "n_params": int(F.shape[1] * W.N_A)}
        lam, th = fit_select(F[fi], dev[fi], F[va], dev[va], m[va])
        pred = F[te] @ th
        p = masked_softmax(base[te] + pred, m[te])
        row["dev"] = dict(lam=lam, r2_centred=r2(pred, dev[te], m[te], True), r2=r2(pred, dev[te], m[te]),
                          kl_m2_to=float(kl(p_full, p, m[te]).mean()), top1_m2=float((p.argmax(-1) == a_full).mean()),
                          top1_oracle=float((p.argmax(-1) == a_or).mean()))
        row["dev"]["kl_closed_frac"] = 1 - row["dev"]["kl_m2_to"] / res["baseline_mean_hyp_w"]["kl_m2_to"]
        if name in ("plain", "cum:" + "+".join(W.FAMILIES)):
            grafts["plain" if name == "plain" else "sym"] = dict(theta=th.astype(np.float32), families=list(fams),
                                                                 b_bar=aux["b_bar"], lam=lam, set=name)
        lam2, th2 = fit_select(F[fi], bil[fi], F[va], bil[va], m[va])
        row["bilinear"] = dict(lam=lam2, r2_centred=r2(F[te] @ th2, bil[te], m[te], True))
        lam3, th3 = fit_select(F[fi], full[fi], F[va], full[va], m[va])
        pf = masked_softmax(F[te] @ th3, m[te])
        row["full_logits"] = dict(lam=lam3, r2_centred=r2(F[te] @ th3, full[te], m[te], True),
                                  kl_m2_to=float(kl(p_full, pf, m[te]).mean()), top1_m2=float((pf.argmax(-1) == a_full).mean()))
        lam4, th4 = fit_select(F[fi], val[fi], F[va], val[va], None)
        row["value"] = dict(lam=lam4, r2=r2(F[te] @ th4, val[te]))
        res["sets"][name] = row
        print(f"s{seed} {name:40s} dev R2c {row['dev']['r2_centred']:.3f} KLclosed {row['dev']['kl_closed_frac']:.3f} "
              f"top1 {row['dev']['top1_m2']:.3f} | full R2c {row['full_logits']['r2_centred']:.3f} | V R2 {row['value']['r2']:.3f}", flush=True)
    (out_dir / "grafts").mkdir(exist_ok=True)
    for k, g in grafts.items():
        torch.save(dict(graft=g, b_bar=aux["b_bar"]), out_dir / "grafts" / f"graft_{k}_h512_s{seed}.pt")
    return res


@torch.no_grad()
def oracle_run(path: Path, seed: int, sub: int) -> dict:
    d = W.open_states(path)
    deals = np.asarray(d["deal"])
    ud = np.unique(deals)
    tr_d = ud[: int(0.75 * len(ud))]
    rng = np.random.default_rng(seed + 1)
    tr = np.flatnonzero(np.isin(deals, tr_d))
    tr = np.sort(rng.choice(tr, min(sub, len(tr)), replace=False))
    vmask = np.isin(deals[tr], tr_d[-len(tr_d) // 5:])
    va, fi = tr[vmask], tr[~vmask]
    te = np.flatnonzero(~np.isin(deals, tr_d))
    te = np.sort(rng.choice(te, min(TEST_SUB, len(te)), replace=False))
    R = np.r_[fi, va, te]
    fi, va, te = np.arange(len(fi)), len(fi) + np.arange(len(va)), len(fi) + len(va) + np.arange(len(te))
    o = W.build_net("oracle", 512, seed)
    zo = d["z_oracle"]
    same = np.r_[False, deals[1:] == deals[:-1]][R]           # h_prev = previous tick's z within the deal
    prev = np.where(same[:, None], zo[np.maximum(R - 1, 0)], 0).astype(np.float32)
    xo = torch.from_numpy(np.asarray(d["xo"][R]))
    xu = xo.clone()
    xu[:, 85:] = 0.25
    hp = torch.from_numpy(prev)
    l_g = o.actor(o.gru(o.enc(xo), hp)).numpy()
    l_u = o.actor(o.gru(o.enc(xu), hp)).numpy()
    path_ = l_g - l_u
    m = np.asarray(d["mask"][R])
    X85 = xo[:, :85]
    g = xo[:, 85:89]
    btile = g.repeat(1, 4)
    n_int = W.n_sym(W.FAMILIES) - 86
    res = {"sets": {}}
    p_full = masked_softmax(l_g[te], m[te])
    p_u = masked_softmax(l_u[te], m[te])
    res["baseline_uniform_goal"] = dict(kl_oracle_to=float(kl(p_full, p_u, m[te]).mean()),
                                        top1=float((p_u.argmax(-1) == p_full.argmax(-1)).mean()))
    for name, fams in feature_sets(n_int).items():
        F = W.sym_features(X85, fams, b=btile, plain=xo).double().numpy()
        lam, th = fit_select(F[fi], path_[fi], F[va], path_[va], m[va])
        p = masked_softmax(l_u[te] + F[te] @ th, m[te])
        k = float(kl(p_full, p, m[te]).mean())
        lam3, th3 = fit_select(F[fi], l_g[fi], F[va], l_g[va], m[va])
        pf = masked_softmax(F[te] @ th3, m[te])
        res["sets"][name] = dict(n_features=int(F.shape[1]),
                                 goal_path=dict(lam=lam, r2_centred=r2(F[te] @ th, path_[te], m[te], True), kl_oracle_to=k,
                                                kl_closed_frac=1 - k / res["baseline_uniform_goal"]["kl_oracle_to"],
                                                top1=float((p.argmax(-1) == p_full.argmax(-1)).mean())),
                                 full_logits=dict(lam=lam3, r2_centred=r2(F[te] @ th3, l_g[te], m[te], True),
                                                  top1=float((pf.argmax(-1) == p_full.argmax(-1)).mean())))
        print(f"oracle s{seed} {name:40s} path R2c {res['sets'][name]['goal_path']['r2_centred']:.3f} "
              f"KLclosed {res['sets'][name]['goal_path']['kl_closed_frac']:.3f} | full R2c {res['sets'][name]['full_logits']['r2_centred']:.3f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--sub", type=int, default=20000)
    ap.add_argument("--seeds", default="301,303,305,307")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    os.chdir(W.ROOT)
    st = Path(os.path.expanduser(a.states))
    mp = W.OUT / "metrics_distill.json"
    for s in map(int, a.seeds.split(",")):
        m2 = m2_run(st / f"states_h512_s{s}.npz", s, a.sub, W.OUT)
        orc = oracle_run(st / f"states_h512_s{s}.npz", s, a.sub)
        out = json.loads(mp.read_text()) if mp.exists() else {"m2": {}, "oracle": {}}   # merge: seeds may run apart
        out["m2"][f"s{s}"], out["oracle"][f"s{s}"] = m2, orc
        mp.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

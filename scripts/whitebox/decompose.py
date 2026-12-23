"""Analysis 1: algebraic and spectral decomposition of M2's hypernetwork head, and M2 vs oracle / slot_pool / base_cc.

Reads the states from record.py and the checkpoints. Everything is computed on recorded states (T_clean_rs, fit
block deals 9x0000+, disjoint from the sealed evaluation deals). Writes results/t5894/whitebox/metrics_decompose.json
and ablation_aux_h{H}_s{S}.pt (mean belief b_bar and the z-unit ranking that the live ablations use).

  python scripts/whitebox/decompose.py --states ~/scratch/2026-12-05/wb_states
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

FAM = W.action_family()
ASUIT = W.action_suit()
APRICE = W.action_price()
GROUPS = list(W.SLOT_GROUPS)


# ------------------------------------------------------------------ pure helpers
def energy_rank(s: np.ndarray, frac: float) -> int:
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, frac) + 1)


def masked_softmax(l: np.ndarray, m: np.ndarray) -> np.ndarray:
    l = np.where(m, l, -np.inf)
    l = l - l.max(-1, keepdims=True)
    p = np.exp(l)
    return p / p.sum(-1, keepdims=True)


def kl(p: np.ndarray, q: np.ndarray, m: np.ndarray) -> np.ndarray:
    """KL(p || q) over legal actions, per row."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(m & (p > 0), p * (np.log(np.maximum(p, 1e-30)) - np.log(np.maximum(q, 1e-30))), 0.0)
    return t.sum(-1)


def linear_cka(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(0)
    b = b - b.mean(0)
    hsic = np.linalg.norm(a.T @ b) ** 2
    return float(hsic / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def pathway_shares(comps: dict[str, np.ndarray], m: np.ndarray) -> dict:
    """Additive decomposition of within-state logit variance over legal actions: share_c = sum_t Cov_L(c, tot) /
    sum_t Var_L(tot), which sums to 1 over components. Also the mean within-state SD of each component."""
    tot = sum(comps.values())
    n = m.sum(-1, keepdims=True)

    def centred(v):
        mu = np.where(m, v, 0).sum(-1, keepdims=True) / n
        return np.where(m, v - mu, 0)
    tc = centred(tot)
    vt = (tc ** 2).sum()
    out = {}
    for k, v in comps.items():
        c = centred(v)
        out[k] = dict(var_share=float((c * tc).sum() / vt),
                      mean_sd=float(np.sqrt((c ** 2).sum(-1) / np.maximum(n[:, 0] - 1, 1)).mean()))
    return out


def margin_shares(comps: dict[str, np.ndarray], m: np.ndarray) -> dict:
    """Contribution of each component to the chosen action's lead over the runner-up, and how often removing the
    component alone (single step, same z) changes the argmax."""
    tot = sum(comps.values())
    tl = np.where(m, tot, -np.inf)
    order = np.argsort(-tl, -1)
    a1, a2 = order[:, 0], order[:, 1]
    ok = m.sum(-1) >= 2
    r = np.arange(len(tot))
    marg = tot[r, a1] - tot[r, a2]
    out = {"mean_margin": float(marg[ok].mean())}
    for k, v in comps.items():
        d = v[r, a1] - v[r, a2]
        rest = np.where(m, tot - v, -np.inf)
        out[k] = dict(mean_margin_contrib=float(d[ok].mean()),
                      share_of_margin=float(d[ok].sum() / marg[ok].sum()),
                      flip_rate=float((rest.argmax(-1) != a1)[ok].mean()))
    return out


def family_of(a: np.ndarray) -> np.ndarray:
    names = np.empty(W.N_A, dtype=object)
    for k, v in FAM.items():
        names[v] = k
    return names[a]


# ------------------------------------------------------------------ weight-level structure
def weight_structure(net, b_rms: np.ndarray) -> dict:
    Wt = net.hyp_w.weight.detach().double().numpy().reshape(16, W.N_A, -1)      # [k, a, j]
    raw = (Wt ** 2).sum((1, 2))
    scaled = raw * b_rms ** 2
    out = {"frob_raw_slot": raw.tolist(), "frob_scaled_slot": scaled.tolist(),
           "group_share_raw": {g: float(raw[ix].sum() / raw.sum()) for g, ix in W.SLOT_GROUPS.items()},
           "group_share_scaled": {g: float(scaled[ix].sum() / scaled.sum()) for g, ix in W.SLOT_GROUPS.items()}}
    # action family x slot group energy (b-scaled), as share of total
    ea = (Wt ** 2).sum(2) * (b_rms ** 2)[:, None]                                  # [k, a]
    out["family_by_group_share"] = {g: {f: float(ea[ix][:, msk].sum() / ea.sum()) for f, msk in FAM.items()}
                                    for g, ix in W.SLOT_GROUPS.items()}
    # suit-matched vs off-suit: mean energy per action, matched / off
    ratio = []
    for k in range(16):
        s = k % 4
        on = ea[k][ASUIT == s].mean()
        off = ea[k][(ASUIT >= 0) & (ASUIT != s)].mean()
        ratio.append(float(on / off))
    out["suit_matched_over_off_ratio_slot"] = ratio
    out["suit_matched_share"] = float(sum(ea[k][ASUIT == k % 4].sum() for k in range(16)) / ea[:, ASUIT >= 0].sum())
    # price profile of matched-suit bid / ask rows, per group (RMS over the group's 4 slots)
    prof = {}
    for g, ix in W.SLOT_GROUPS.items():
        for side, lo in (("bid", 1), ("ask", 121)):
            rows = np.array([[ea[k][lo + 30 * (k % 4) + p] for p in range(30)] for k in ix])
            prof[f"{g}|{side}"] = np.sqrt(rows.mean(0)).tolist()
    out["price_profile_matched"] = prof
    # hyp_c
    C = net.hyp_c.weight.detach().double().numpy()                                 # [a, k]
    cs = (C ** 2) * (b_rms ** 2)[None]
    out["hyp_c_group_share_scaled"] = {g: float(cs[:, ix].sum() / cs.sum()) for g, ix in W.SLOT_GROUPS.items()}
    return out


def spectrum(net, b_rms: np.ndarray, Z: np.ndarray) -> dict:
    Wm = net.hyp_w.weight.detach().double().numpy()                                # [16*257, H]
    s_raw = np.linalg.svd(Wm, compute_uv=False)
    D = np.repeat(b_rms, W.N_A)[:, None]
    U, s_sc, Vt = np.linalg.svd(D * Wm, full_matrices=False)
    C = np.cov(Z.T)
    ev, evec = np.linalg.eigh(C)
    Ch = (evec * np.sqrt(np.clip(ev, 0, None))) @ evec.T
    s_live = np.linalg.svd(D * Wm @ Ch, compute_uv=False)
    out = {}
    for name, s in (("raw", s_raw), ("b_scaled", s_sc), ("live", s_live)):
        out[name] = dict(r90=energy_rank(s, 0.90), r95=energy_rank(s, 0.95), r99=energy_rank(s, 0.99),
                         top1_energy=float(s[0] ** 2 / (s ** 2).sum()), sv=(s[:64] / s[0]).tolist())
    # where the top b-scaled directions live: slot-group and action-family mass of u_i
    comp = []
    for i in range(8):
        u = U[:, i].reshape(16, W.N_A) ** 2
        comp.append(dict(group={g: float(u[ix].sum()) for g, ix in W.SLOT_GROUPS.items()},
                         family={f: float(u[:, msk].sum()) for f, msk in FAM.items()},
                         suit_matched=float(sum(u[k][ASUIT == k % 4].sum() for k in range(16)))))
    out["top_dirs"] = comp
    return out, Vt


def game_vars(x: np.ndarray, goal: np.ndarray) -> dict[str, np.ndarray]:
    v = {k: t.numpy() for k, t in W.state_vars(torch.from_numpy(x)).items()}
    p = v["p"]
    bs = p.argmax(-1)
    r = np.arange(len(x))
    return {"time t/240": v["t"], "own hand in believed goal": v["hand"][r, bs],
            "own hand in true goal": v["hand"][r, goal], "cash": v["cash"], "belief margin": v["margin"],
            "belief entropy": v["entropy"], "P(true goal)": p[r, goal], "trades so far": v["trades"].sum(-1),
            "mean ext spread": v["spread"].mean(-1), "ext asks posted": v["has_ask"].sum(-1),
            "max lift opportunity": x[:, 65:69].max(-1), "max e_b buy": x[:, 49:53].max(-1)}


def direction_correlates(Vt: np.ndarray, Z: np.ndarray, gv: dict) -> list:
    out = []
    for i in range(6):
        sc = Z @ Vt[i]
        cor = {k: float(np.corrcoef(sc, v)[0, 1]) for k, v in gv.items() if np.std(v) > 0}
        top = sorted(cor.items(), key=lambda kv: -abs(kv[1]))[:5]
        out.append(dict(dir=i, top=top, all=cor))
    return out


# ------------------------------------------------------------------ per-run analysis
@torch.no_grad()
def analyse_run(path: Path, hidden: int, seed: int, out_dir: Path, sub: int) -> dict:
    d = W.open_states(path)                                   # memory-mapped; only idx rows are read
    n = len(d["tick"])
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, min(sub, n), replace=False))
    x, m, goal = d["x"][idx], d["mask"][idx], d["goal"][idx]
    Z = d["z_m2"][idx]
    m2 = W.build_net("m2_pool", hidden, seed)
    nets = {a: W.build_net(a, hidden, seed) for a in ("slot_pool", "oracle", "base_cc")}
    xt, zt = torch.from_numpy(x), torch.from_numpy(Z)
    dec = W.decompose(m2, zt, xt)
    actor, hc, ps = dec["actor"].numpy(), dec["hyp_c"].numpy(), dec["per_slot"].numpy()   # ps [N,16,A]
    hw = ps.sum(1)
    b = x[:, W.M2_IDX]
    b_rms = np.sqrt((b ** 2).mean(0))
    res = {"n_states": int(len(idx)), "n_deals": int(len(np.unique(d["deal"]))),
           "mean_profit_fitblock": float(d["profit_deal"][:, 1].mean())}
    comps = {"actor": actor, "hyp_c": hc, "hyp_w": hw}
    res["pathway_var"] = pathway_shares(comps, m)
    res["pathway_margin"] = margin_shares(comps, m)
    grp = {g: ps[:, ix].sum(1) for g, ix in W.SLOT_GROUPS.items()}
    res["slot_group_var"] = pathway_shares(dict(actor=actor, hyp_c=hc, **grp), m)
    res["slot_group_margin"] = margin_shares(dict(actor=actor, hyp_c=hc, **grp), m)
    # live swing of hyp_w by action family (mean |centred contribution| on legal actions of that family)
    nl = m.sum(-1, keepdims=True)
    hwc = np.where(m, hw - np.where(m, hw, 0).sum(-1, keepdims=True) / nl, 0)
    res["hyp_w_abs_by_family"] = {f: float(np.abs(hwc[:, msk]).sum() / max(m[:, msk].sum(), 1)) for f, msk in FAM.items()}
    tot = actor + hc + hw
    a_full = np.where(m, tot, -np.inf).argmax(-1)
    a_nohw = np.where(m, actor + hc, -np.inf).argmax(-1)
    flip = a_full != a_nohw
    fam_full, fam_no = family_of(a_full), family_of(a_nohw)
    pairs = {}
    for i in np.flatnonzero(flip):
        k = f"{fam_no[i]}->{fam_full[i]}"
        pairs[k] = pairs.get(k, 0) + 1
    res["hyp_w_flips"] = dict(rate=float(flip.mean()), top_transitions=sorted(pairs.items(), key=lambda kv: -kv[1])[:8])
    res["chosen_family_freq"] = {f: float(np.mean(fam_full == f)) for f in FAM}
    # weights and spectrum
    res["weights"] = weight_structure(m2, b_rms)
    res["spectrum"], Vt = spectrum(m2, b_rms, Z)
    gv = game_vars(x, goal)
    res["svd_dir_correlates"] = direction_correlates(Vt, Z, gv)
    # cross-model comparison on identical states
    pol = {"m2": masked_softmax(tot, m), "m2_minus_hyp_w": masked_softmax(actor + hc, m)}
    for a, net in nets.items():
        pol[a] = masked_softmax(net.actor(torch.from_numpy(d[f"z_{a}"][idx])).numpy(), m)
    top = {k: v.argmax(-1) for k, v in pol.items()}
    cmp = {}
    for a in ("m2", "m2_minus_hyp_w", "slot_pool", "base_cc"):
        cmp[f"{a}|oracle"] = dict(top1_agree=float(np.mean(top[a] == top["oracle"])),
                                  kl_oracle_to=float(kl(pol["oracle"], pol[a], m).mean()))
    cmp["m2|slot_pool"] = dict(top1_agree=float(np.mean(top["m2"] == top["slot_pool"])),
                               kl=float(kl(pol["m2"], pol["slot_pool"], m).mean()))
    res["policy_compare"] = cmp
    res["cka"] = {f"m2|{a}": linear_cka(Z[::4], d[f"z_{a}"][idx][::4]) for a in nets}
    res["cka"]["slot_pool|oracle"] = linear_cka(d["z_slot_pool"][idx][::4], d["z_oracle"][idx][::4])
    # oracle goal pathway: single-step counterfactual, one-hot -> uniform, same h_prev (= previous tick's z)
    zo_all = d["z_oracle"]
    deal_all = np.asarray(d["deal"])
    same = np.r_[False, (deal_all[1:] == deal_all[:-1])][idx]       # h_prev = previous tick's z within the deal
    prev_idx = np.where(same[:, None], zo_all[np.maximum(idx - 1, 0)], 0).astype(np.float32)
    xo = torch.from_numpy(d["xo"][idx])
    xu = xo.clone()
    xu[:, 85:] = 0.25
    o = nets["oracle"]
    hp = torch.from_numpy(prev_idx)
    zg = o.gru(o.enc(xo), hp)
    zu = o.gru(o.enc(xu), hp)
    assert torch.allclose(zg, torch.from_numpy(zo_all[idx]), atol=1e-4), "oracle replay mismatch"
    dl_or = (o.actor(zg) - o.actor(zu)).numpy()
    def cosl(u, v):
        uc = np.where(m, u - np.where(m, u, 0).sum(-1, keepdims=True) / nl, 0)
        vc = np.where(m, v - np.where(m, v, 0).sum(-1, keepdims=True) / nl, 0)
        return (uc * vc).sum(-1) / (np.linalg.norm(uc, axis=-1) * np.linalg.norm(vc, axis=-1) + 1e-12)
    # M2's belief-dependent bilinear part vs the oracle's goal pathway (mean-b baseline removes the b-independent part)
    b_bar = b.mean(0)
    u = m2.hyp_w(zt).unflatten(-1, (16, -1)).numpy()                                  # W_k z
    hw_dev = ((b - b_bar)[:, :, None] * u).sum(1)
    c = cosl(hw_dev, dl_or)
    correct = b[:, :4].argmax(-1) == goal
    res["m2_bilinear_vs_oracle_goal_path"] = dict(mean_cos=float(c.mean()), mean_cos_belief_correct=float(c[correct].mean()),
                                                  mean_cos_belief_wrong=float(c[~correct].mean()),
                                                  frac_belief_correct=float(correct.mean()),
                                                  oracle_goal_path_abs_by_family={f: float(np.abs(np.where(m, dl_or, 0)[:, msk]).sum() / max(m[:, msk].sum(), 1)) for f, msk in FAM.items()})
    # inputs for the live ablations: b_bar over all recorded states, z-unit ranking by contribution energy to hyp_w
    ball = sum(np.asarray(d["x"][i:i + 8192, W.M2_IDX], np.float64).sum(0) for i in range(0, n, 8192)) / n  # chunked
    Wt = m2.hyp_w.weight.detach().numpy().reshape(16, W.N_A, -1)
    sel = idx[:: max(1, len(idx) // 6000)]
    bb, zz, mm = d["x"][sel][:, W.M2_IDX], d["z_m2"][sel], d["mask"][sel]
    energy = np.zeros(Wt.shape[-1])
    for i in range(0, len(sel), 200):                          # chunks keep the [n, A, H] operator ~100 MB
        G = np.einsum("nk,kaj->naj", bb[i:i + 200] - ball, Wt, optimize=True)                # belief-varying operator
        energy += ((G * zz[i:i + 200, None, :]) ** 2 * mm[i:i + 200, :, None]).sum((0, 1))
    del G
    rank = np.argsort(-energy)
    rand = np.random.default_rng(1000 + seed).permutation(len(energy))
    torch.save(dict(b_bar=ball, neuron_rank=rank, neuron_rand=rand, neuron_energy=energy), out_dir / f"ablation_aux_h{hidden}_s{seed}.pt")
    cs = np.cumsum(np.sort(energy)[::-1]) / energy.sum()
    res["neuron_energy"] = dict(top16=float(cs[15]), top64=float(cs[63]), top128=float(cs[127]) if len(cs) > 127 else 1.0,
                                units_for_50pct=int(np.searchsorted(cs, 0.5) + 1), units_for_90pct=int(np.searchsorted(cs, 0.9) + 1))
    res["b_rms"] = b_rms.tolist()
    res["b_bar"] = ball.tolist()
    # goal decodability from z (logistic probe, deal-disjoint split)
    from sklearn.linear_model import LogisticRegression
    deals = d["deal"][idx]
    ud = np.unique(deals)
    tr = np.isin(deals, ud[: int(0.75 * len(ud))])
    late = d["tick"][idx] >= 120
    probe = {}
    for name, zz_ in (("m2", Z), ("slot_pool", d["z_slot_pool"][idx]), ("base_cc", d["z_base_cc"][idx])):
        s = np.flatnonzero(tr & late)[::3]
        t = np.flatnonzero(~tr & late)
        clf = LogisticRegression(max_iter=300, C=0.1).fit(zz_[s], goal[s])
        probe[name] = float(clf.score(zz_[t], goal[t]))
    probe["belief_argmax_slots"] = float(np.mean(b[~tr & late][:, :4].argmax(-1) == goal[~tr & late]))
    res["goal_probe_acc_late"] = probe
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--sub", type=int, default=20000)
    ap.add_argument("--runs", default="512:301,512:303,512:305,512:307,128:307")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    os.chdir(W.ROOT)
    W.OUT.mkdir(parents=True, exist_ok=True)
    st = Path(os.path.expanduser(a.states))
    torch.set_num_threads(a.threads)
    for r in a.runs.split(","):
        h, s = map(int, r.split(":"))
        res = analyse_run(st / f"states_h{h}_s{s}.npz", h, s, W.OUT, a.sub)
        print(f"h{h} s{s}", json.dumps({k: res[k] for k in ('pathway_var', 'hyp_w_flips', 'policy_compare')})[:900], flush=True)
        part = W.OUT / "decompose_parts" / f"h{h}_s{s}.json"          # one file per run: runs may go in parallel
        part.parent.mkdir(exist_ok=True)
        part.write_text(json.dumps(res, indent=1))
    parts = sorted((W.OUT / "decompose_parts").glob("h*_s*.json"))
    (W.OUT / "metrics_decompose.json").write_text(json.dumps({p.stem: json.loads(p.read_text()) for p in parts}, indent=1))


if __name__ == "__main__":
    main()

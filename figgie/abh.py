"""Adaptive Belief Hypernetwork (ABH) belief bank for Figgie, ported from iig-belief/iigb/adaptive_rps.py.

Goal-suit experts, each a [.., 4] posterior per decision tick from the ego's own 85-d flow observation:
  hand    exact initial-hand prior goal_posterior(hand0)
  cc      the CS224R CardCounter posterior (x85[45:49])
  pool    matched-pool flow encoder (results/t5894/pool_enc/encoders/pool_quotes_trades.pt)
  dr      domain-randomised flow encoder (results/unseen_adapt/stageA/encoders/dr_opp_aug.pt, slot_dr/m2_dr's encoder)
  flow85  fast order-flow likelihood filter, discount 0.85
  flow98  slow order-flow likelihood filter, discount 0.98

Combiners:
  Tracker (within deal)   a GRU over the experts' log-probs, entropies and disagreement that outputs gating weights over
                          the experts plus a zero-initialised residual: log q = log_softmax(logsumexp(g + log Q) + d).
  AdaShare (across deals) after each deal the goal is revealed; each expert's mean log-loss over the deal updates a
                          mixture of fixed-share weight vectors (switching rates ALPHAS), as in adaptive RPS. The tracker
                          output is the seventh expert, so a match starts near it and moves to whichever expert reads
                          the table best.

Leakage rule: filters and the tracker are fit on DR-pool games only (scripts/unseen_adapt.DR_POOL, which seats no
T_heldout agent, no ValueMM-family quoter and neither FairValue nor MarketMaker); assert_leakage_free() checks it.

Pure numpy/torch core; the only I/O is load_bundle(). The online featurizer lives in figgie.rl.abh_feats.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

BASE = ("hand", "cc", "pool", "dr", "flow85", "flow98")
ALL = BASE + ("trk",)
GAMMAS = {"flow85": 0.85, "flow98": 0.98}
K_PHI = 8
ALPHAS = np.array([1e-3, 1e-2, 5e-2, 0.2])
EXCLUDED = ("fb.PotMM", "fa.TheHoarder", "fb.HandMM", "fb.FlowMM", "fb.ConstVal", "fb.PotValShuffled",
            "FairValue", "MarketMaker")


def assert_leakage_free(seat_names):
    """Raise if any seat in the fitting data is a T_heldout-only / ValueMM-family / T_eval-only agent. It does NOT
    cover fig.AdaptiveMM, which sits in T_heldout and also in the training pools (as in unseen_adapt.EXCLUDED), so
    two of T_heldout's three opponents are unseen, not all three."""
    bad = sorted(set(seat_names) & set(EXCLUDED))
    assert not bad, f"leakage: {bad}"
    return True


# ----------------------------------------------------------------------------------------------- order-flow filters
def suit_phi(x):
    """Pure: per-suit order-flow features [..., 4, K_PHI] from flow observations x [..., 85].
    Opponent bids (rows 16:28), asks (32:44), net buys since own last turn (69:81), mean trade price (81:85),
    last price (57:61). Shared across suits, so the filter is suit-symmetric."""
    lead = x.shape[:-1]
    ob = x[..., 16:28].reshape(*lead, 3, 4)
    oa = x[..., 32:44].reshape(*lead, 3, 4)
    nb = x[..., 69:81].reshape(*lead, 3, 4)
    has_a = (oa > 0).astype(np.float32)
    ask_lvl = oa.sum(-2) / np.maximum(has_a.sum(-2), 1)
    phi = np.stack([ob.mean(-2), ob.max(-2), has_a.mean(-2), ask_lvl, nb.sum(-2), np.clip(nb, 0, None).sum(-2),
                    x[..., 81:85], x[..., 57:61]], -1)
    return phi.astype(np.float32)


def disc_cumsum(phi, gamma):
    """Pure: Phi_t = gamma Phi_{t-1} + phi_t along axis 1 of phi [G, T, ...]."""
    out = np.empty_like(phi)
    acc = np.zeros_like(phi[:, 0])
    for t in range(phi.shape[1]):
        acc = gamma * acc + phi[:, t]
        out[:, t] = acc
    return out


def filter_logp(Phi, beta, lp_hand):
    """Pure: log posterior of a filter, log_softmax(log p_hand + Phi @ beta). Phi [..., 4, K], lp_hand [..., 4]."""
    z = lp_hand + Phi @ beta
    return z - np.logaddexp.reduce(z, -1, keepdims=True)


def fit_filter(Phi, lp_hand, y, l2=1e-3, sub=4):
    """Fit beta [K] by penalised maximum likelihood of the goal at every sub-th tick (convex; LBFGS)."""
    P = torch.from_numpy(np.ascontiguousarray(Phi[:, ::sub])).double()
    L = torch.from_numpy(np.ascontiguousarray(lp_hand[:, ::sub])).double()
    Y = torch.from_numpy(y).long()[:, None].expand(-1, P.shape[1]).reshape(-1)
    sd = P.reshape(-1, P.shape[-1]).std(0) + 1e-6
    b = torch.zeros(P.shape[-1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = L + (P / sd) @ b
        loss = nn.functional.cross_entropy(z.reshape(-1, 4), Y) + l2 * (b ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (b.detach() / sd).numpy()


# ----------------------------------------------------------------------------------------------- tracker
N_E = len(BASE)
N_TRK = 4 * N_E + N_E + 2


def tracker_features(logQ, tfrac):
    """Pure: tracker input [..., N_TRK] from expert log-probs logQ [..., E, 4] and tick fraction [...].
    log-probs (E*4), per-expert entropy (E), mean KL of experts to their linear pool (1), tick fraction (1)."""
    Q = np.exp(logQ)
    ent = -(Q * logQ).sum(-1)
    m = Q.mean(-2, keepdims=True)
    dis = (Q * (logQ - np.log(np.clip(m, 1e-9, 1)))).sum(-1).mean(-1, keepdims=True)
    lead = logQ.shape[:-2]
    return np.concatenate([logQ.reshape(*lead, -1), ent, dis, np.asarray(tfrac, np.float32)[..., None]],
                          -1).astype(np.float32)


class Tracker(nn.Module):
    """Within-deal meta-combiner: log q = log_softmax(logsumexp(g + log Q) + d), g = log_softmax over experts,
    d zero-initialised. Starts at a learned-free uniform linear pool."""

    def __init__(self, H=64):
        super().__init__()
        self.inp = nn.Linear(N_TRK, H)
        self.gru = nn.GRU(H, H, batch_first=True)
        self.g = nn.Linear(H, N_E)
        self.d = nn.Linear(H, 4)
        for m in (self.g, self.d):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.H = H

    def forward(self, x, h=None):  # x [B, T, N_TRK]
        z, h = self.gru(torch.relu(self.inp(x)), h)
        B, T = x.shape[:2]
        logQ = x[..., :4 * N_E].reshape(B, T, N_E, 4)
        g = torch.log_softmax(self.g(z), -1)
        mix = torch.logsumexp(g[..., None] + logQ, 2)
        return torch.log_softmax(mix + self.d(z), -1), g.exp(), h


def train_tracker(F_tr, y_tr, F_va, y_va, epochs=12, batch=128, lr=2e-3, H=64, seed=0):
    """Fit a Tracker on DR games (CE at every tick), keep the best DR-validation state. F [G, T, N_TRK]."""
    torch.manual_seed(seed)
    net = Tracker(H)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Ft, Yt = torch.from_numpy(F_tr), torch.from_numpy(y_tr).long()
    Fv, Yv = torch.from_numpy(F_va), torch.from_numpy(y_va).long()

    def ce(F, Y):
        lq, _, _ = net(F)
        return nn.functional.nll_loss(lq.reshape(-1, 4), Y[:, None].expand(-1, F.shape[1]).reshape(-1))

    with torch.no_grad():
        best, best_state, hist = float(ce(Fv, Yv)), {k: v.clone() for k, v in net.state_dict().items()}, []
    gen = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Ft), generator=gen).split(batch):
            loss = ce(Ft[idx], Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            v = float(ce(Fv, Yv))
        hist.append(round(v, 5))
        if v < best:
            best, best_state = v, {k: v_.clone() for k, v_ in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net.eval(), dict(best_val=round(best, 5), hist=hist)


# ----------------------------------------------------------------------------------------------- cross-deal AdaShare
def adashare_init(E, w0=None, K=len(ALPHAS)):
    w0 = np.full(E, 1 / E) if w0 is None else np.asarray(w0, float) / np.sum(w0)
    return np.tile(w0, (K, 1)), np.full(K, 1 / K)


def adashare_update(w, u, loss, eta=1.0, alphas=ALPHAS, w0=None, top_share=1e-3):
    """Pure. w [K, E] fixed-share weights per switching rate, u [K] posterior over rates, loss [E] = each expert's
    mean log-loss on the deal just revealed. Likelihood exp(-eta * loss). Shares back toward w0 (uniform default)."""
    lik = np.exp(-eta * (loss - loss.min()))
    pk = (w * lik[None]).sum(1)
    u = u * pk
    u = u / u.sum()
    u = (1 - top_share) * u + top_share / len(u)
    w = w * lik[None]
    w = w / w.sum(1, keepdims=True)
    base = np.full(w.shape[1], 1 / w.shape[1]) if w0 is None else np.asarray(w0, float) / np.sum(w0)
    a = alphas[:, None]
    return (1 - a) * w + a * base[None], u


def adashare_weights(w, u):
    """Pure: the effective expert weights sum_k u_k w_k, [E]."""
    return u @ w


def deal_loss(logQ, y, ticks=None):
    """Pure: mean NLL of the revealed goal y per expert over a deal's ticks. logQ [T, E, 4] -> [E]."""
    lq = logQ if ticks is None else logQ[ticks]
    return -lq[:, :, y].mean(0)


def match_combine(logQ_deals, ys, eta=1.0, w0=None, alphas=ALPHAS):
    """Pure: run AdaShare along a match. logQ_deals [D, T, E, 4] in play order, ys [D] goals (revealed after each
    deal). Returns the combined probs [D, T, 4] (each deal uses weights from earlier deals only) and weights [D, E]."""
    D, T, E, _ = logQ_deals.shape
    w, u = adashare_init(E, w0, len(alphas))
    out, ws = np.empty((D, T, 4)), np.empty((D, E))
    for d in range(D):
        we = adashare_weights(w, u)
        ws[d] = we
        out[d] = np.einsum("e,tes->ts", we, np.exp(logQ_deals[d]))
        w, u = adashare_update(w, u, deal_loss(logQ_deals[d], ys[d]), eta, alphas, w0)
    return out, ws


def entropy_bits(p):
    return -(p * np.log2(np.clip(p, 1e-12, 1))).sum(-1)


def log_clip(p):
    return np.log(np.clip(p, 1e-6, 1))


def ln2():
    return math.log(2)

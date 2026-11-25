"""Belief-substitution actors, synthetic noisy channels, and VoI evaluation for the Neon Figgie track.

Separates:
  - H_info (convex VoI ceiling V(I, t_rev) = V0 * (I/2)^gamma * (1 - t/T)^delta)
  - H_align (tick-239-only encoder supervision & probe-vs-eval opponent-table shift)
  - H_interface (128-d raw latent vs calibrated 4-d posterior / generalized DiSilvio valuation slots)
  - H_shift (closed-loop policy-induced covariate shift: full-85-d vs opponent-flow-only)
  - H_priced_in (private noisy channel VoI integral vs real public order-flow profit)
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Callable

import numpy as np

from ..actions import decode, legal_mask
from ..agents import cs224r as C
from ..agents.figment import AdaptiveMM, EXPECTED_GOAL_CARDS, belief_entropy, figment_obs, to_primitive
from ..agents.registry import make as make_agent
from ..belief import (
    channel_alpha_from_mi,
    eb_from_posterior,
    goal_posterior,
    noisy_channel_posterior,
    sample_channel_cue,
)
from ..engine import ASK, BID, HIT, LIFT, NOOP, play
from .features import FLOW_DIM, Featurizer, FlowFeaturizer

TABLES: dict[str, list[str]] = {
    "T_eval": ["FairValue", "Bayesian", "MarketMaker"],
    "T_probe": ["Bayesian", "fb.PotMM", "fig.Fundamental"],
    "T_heldout": ["fig.AdaptiveMM", "fb.PotMM", "fa.TheHoarder"],
    # T-5894 (Feynman review 2026-11-24): FairValue and MarketMaker quote off P(goal|hand), so their quotes leak
    # hands. T_clean has no such quoter. PPO_REF is the frozen PPO snapshot (checkpoints/ppo_v2.pt).
    "T_clean": ["Bayesian", "fig.AdaptiveMM", "PPO_REF"],
}

CHECK_TICKS: tuple[int, ...] = (0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 239)


def make_opp_only_mask() -> np.ndarray:
    """Boolean mask over the 85-dim FlowFeaturizer removing ego endogenous hand/cash/quotes/eb slots.
    Keeps: initial_hand(4:8), opp_cash(9:12), opp_bids(16:28), opp_asks(32:44), tick(44),
           last_price(57:61), trades_per_suit(61:65), opp_net_buys(69:81), mean_price(81:85)."""
    m = np.zeros(FLOW_DIM, dtype=np.float32)
    m[4:8] = 1.0
    m[9:12] = 1.0
    m[16:28] = 1.0
    m[32:44] = 1.0
    m[44] = 1.0
    m[57:65] = 1.0
    m[69:85] = 1.0
    return m


OPP_ONLY_MASK = make_opp_only_mask()


def make_trades_only_mask() -> np.ndarray:
    """Exogenous mask with ZERO resting quotes (opp_bids 16:28 & opp_asks 32:44 zeroed).
    Keeps: initial_hand(4:8), opp_cash(9:12), tick(44), last_price(57:61),
           trades_per_suit(61:65), opp_net_buys(69:81), mean_price(81:85)."""
    m = np.zeros(FLOW_DIM, dtype=np.float32)
    m[4:8] = 1.0
    m[9:12] = 1.0
    m[44] = 1.0
    m[57:65] = 1.0
    m[69:85] = 1.0
    return m


def make_quotes_only_mask() -> np.ndarray:
    """Exogenous mask with resting opponent quotes ONLY (no trade flow or cash changes).
    Keeps: initial_hand(4:8), opp_bids(16:28), opp_asks(32:44), tick(44)."""
    m = np.zeros(FLOW_DIM, dtype=np.float32)
    m[4:8] = 1.0
    m[16:28] = 1.0
    m[32:44] = 1.0
    m[44] = 1.0
    return m


TRADES_ONLY_MASK = make_trades_only_mask()
QUOTES_ONLY_MASK = make_quotes_only_mask()

FEATURE_MASKS: dict[str, np.ndarray | None] = {
    "full85": None,
    "opponly": OPP_ONLY_MASK,
    "trades_only": TRADES_ONLY_MASK,
    "quotes_only": QUOTES_ONLY_MASK,
}


# ---------------------------------------------------------------------------
# Belief providers: reset(obs) + __call__(obs, counts) -> (p0, p1, p2, p3)
# ---------------------------------------------------------------------------
class CardCountProvider:
    """Exact baseline card-counting goal posterior."""

    def reset(self, obs) -> None:
        pass

    def __call__(self, obs, counts: tuple) -> tuple[float, float, float, float]:
        return goal_posterior(counts)


class HandOnlyProvider:
    """Exact zero-selection-bias initial-hand Bayes posterior P(goal | initial_hand)."""

    def reset(self, obs) -> None:
        self.p = goal_posterior(tuple(obs.initial_hand))

    def __call__(self, obs, counts: tuple) -> tuple[float, float, float, float]:
        return self.p


class NoisyChannelProvider:
    """Exact 4-ary symmetric channel of mutual information `mi_bits` revealed at tick `t_rev`,
    Bayes-fused with card-counting posterior. Monotonically coupled across mi_bits per (deal_seed, seat)."""

    def __init__(self, mi_bits: float, t_rev: int, deal_seed: int, seat: int):
        self.mi_bits = float(mi_bits)
        self.alpha = channel_alpha_from_mi(self.mi_bits)
        self.t_rev = int(t_rev)
        self.deal_seed = int(deal_seed)
        self.seat = int(seat)
        self.cue = 0

    def reset(self, obs) -> None:
        rng = random.Random(self.deal_seed * 10007 + self.seat * 31 + 17)
        u = rng.random()
        wrong_idx = rng.randrange(3)
        self.cue = sample_channel_cue(obs.game.goal, self.alpha, u, wrong_idx)

    def __call__(self, obs, counts: tuple) -> tuple[float, float, float, float]:
        if self.alpha <= 0.25 or obs.tick < self.t_rev:
            return goal_posterior(counts)
        return noisy_channel_posterior(counts, self.cue, self.alpha)


_FLOW_CACHE: dict[str, tuple] = {}


def load_flow_encoder(path: str | Path) -> tuple:
    """Load a trained flow GRU + head from disk: (gru, head, mu, sd, mask_kind, residual, residual_base)."""
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[2] / p
    key = str(p.resolve())
    if key not in _FLOW_CACHE:
        import torch

        torch.set_num_threads(1)
        d = torch.load(key, map_location="cpu", weights_only=True)
        gru = torch.nn.GRU(d["in_dim"], d["hidden"], batch_first=True)
        head = torch.nn.Linear(d["hidden"], 4)
        gru.load_state_dict(d["gru"])
        head.load_state_dict(d["head"])
        mask_kind = d.get("mask_kind") or ("opponly" if d.get("opp_only", False) else "full85")
        _FLOW_CACHE[key] = (
            gru.eval(),
            head.eval(),
            d["mu"].numpy().astype(np.float32),
            d["sd"].numpy().astype(np.float32),
            str(mask_kind),
            bool(d.get("residual", False)),
            str(d.get("residual_base", "card_count")),
        )
    return _FLOW_CACHE[key]


class FlowGRUProvider:
    """Causal per-tick goal-suit posterior from a frozen supervised flow GRU + linear head.
    If trained with residual=True, outputs softmax(log(p_base) + head(h_t)) where p_base is
    either exact initial-hand posterior ('hand') or card-counting ('card_count')."""

    def __init__(self, encoder_path: str | Path):
        self.path = str(encoder_path)
        self.gru, self.head, self.mu, self.sd, self.mask_kind, self.residual, self.residual_base = load_flow_encoder(self.path)
        self.mask = FEATURE_MASKS.get(self.mask_kind)
        self.feat: FlowFeaturizer | None = None
        self.h = None
        self._log_p_hand = None

    def reset(self, obs) -> None:
        import torch

        self.feat = FlowFeaturizer(obs)
        self.h = torch.zeros(1, 1, self.gru.hidden_size)
        p_h = np.clip(np.array(goal_posterior(tuple(obs.initial_hand)), dtype=np.float32), 1e-6, 1.0)
        self._log_p_hand = torch.from_numpy(np.log(p_h))

    def __call__(self, obs, counts: tuple) -> tuple[float, float, float, float]:
        import torch

        assert self.feat is not None
        x = self.feat(obs)
        if self.mask is not None:
            x = x * self.mask
        xn = (x - self.mu) / self.sd
        with torch.no_grad():
            out, self.h = self.gru(torch.from_numpy(xn).view(1, 1, -1), self.h)
            logits = self.head(out[0, 0])
            if self.residual:
                if self.residual_base == "hand":
                    logits = logits + self._log_p_hand
                else:
                    p_cc = np.clip(np.array(goal_posterior(counts), dtype=np.float32), 1e-6, 1.0)
                    logits = logits + torch.from_numpy(np.log(p_cc))
            probs = torch.softmax(logits, dim=-1).numpy()
        return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))


# ---------------------------------------------------------------------------
# Belief-consuming actors (zero retraining)
# ---------------------------------------------------------------------------
class BeliefBayesian:
    """DiSilvio/CS224R Bayesian trader generalized to consume any goal-suit posterior provider.
    Bit-for-bit identical to cs224r.Bayesian when provider is CardCountProvider."""

    name = "BeliefBayesian"

    def __init__(self, provider, r: float = 2.0, seed: int | None = None, record_ticks: tuple[int, ...] = ()):
        self.provider = provider
        self.r = r
        self.rng = random.Random(seed)
        self.record_ticks = set(record_ticks)
        self.belief_log: dict[int, tuple[float, ...]] = {}

    def reset(self, obs) -> None:
        self.cc = C.CardCounter(obs)
        self.provider.reset(obs)
        self.belief_log = {}

    def act(self, obs):
        c = self.cc.update(obs)
        p = self.provider(obs, c)
        if obs.tick in self.record_ticks:
            self.belief_log[obs.tick] = p
        s = self.rng.randrange(4)
        hand = obs.hand
        if self.rng.random() < 0.5:
            v = eb_from_posterior(p, c, s, hand[s], self.r)
            hi = min(30, math.floor(v))
            if hi < 1:
                return (NOOP,)
            px = self.rng.randint(1, hi)
            a = obs.best_ask(s, True)
            if a and a[0] <= px:
                return (LIFT, s) if obs.cash >= a[0] else (NOOP,)
            if obs.asks[obs.me][s] and obs.asks[obs.me][s] <= px:
                return (NOOP,)
            return (BID, s, px) if obs.cash >= px else (NOOP,)
        if hand[s] == 0:
            return (NOOP,)
        v = eb_from_posterior(p, c, s, hand[s] - 1, self.r)
        lo = max(1, math.ceil(v))
        if lo > 30:
            return (NOOP,)
        px = self.rng.randint(lo, min(30, lo + 10))
        b = obs.best_bid(s, True)
        if b and b[0] >= px:
            return (HIT, s)
        if obs.bids[obs.me][s] and obs.bids[obs.me][s] >= px:
            return (NOOP,)
        return (ASK, s, px)


class BeliefAdaptiveMM(AdaptiveMM):
    """figment AdaptiveMM (evolved MMParams) generalized to consume any goal-suit posterior provider."""

    name = "BeliefAdaptiveMM"

    def __init__(self, provider, record_ticks: tuple[int, ...] = ()):
        super().__init__()
        self.provider = provider
        self.record_ticks = set(record_ticks)
        self.belief_log: dict[int, tuple[float, ...]] = {}
        self._cur_p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    def reset(self, obs) -> None:
        super().reset(obs)
        self.cc = C.CardCounter(obs)
        self.provider.reset(obs)
        self.belief_log = {}

    def _belief(self, o):
        return self._cur_p

    def act(self, obs):
        c = self.cc.update(obs)
        p = self.provider(obs, c)
        if obs.tick in self.record_ticks:
            self.belief_log[obs.tick] = p
        self._cur_p = np.array(p, dtype=np.float64)
        return to_primitive(self.decide(figment_obs(obs)))


class BeliefPPOv2:
    """Zero-shot belief-slot substitution on a frozen 69-dim CS224R PPO checkpoint (checkpoints/ppo_v2.pt).
    Replaces ONLY the 16 belief-derived slots f[45:49], f[49:53], f[53:57], f[65:69] using p_t."""

    name = "BeliefPPOv2"

    def __init__(self, provider, net, deterministic: bool = True, record_ticks: tuple[int, ...] = ()):
        self.provider = provider
        self.net = net
        self.det = deterministic
        self.record_ticks = set(record_ticks)
        self.belief_log: dict[int, tuple[float, ...]] = {}

    def reset(self, obs) -> None:
        self.feat = Featurizer(obs)
        self.provider.reset(obs)
        self.h = self.net.init_state(1)
        self.belief_log = {}

    def act(self, obs):
        import torch

        f = self.feat(obs)
        c = self.feat.counts
        p = self.provider(obs, c)
        if obs.tick in self.record_ticks:
            self.belief_log[obs.tick] = p
        hand = obs.hand
        r = self.feat.r
        f[45:49] = np.array(p, dtype=np.float32)
        buy = [eb_from_posterior(p, c, s, hand[s], r) for s in range(4)]
        f[49:53] = np.array(buy, dtype=np.float32) / 30.0
        f[53:57] = np.array(
            [eb_from_posterior(p, c, s, hand[s] - 1, r) / 30.0 if hand[s] else 0.0 for s in range(4)],
            dtype=np.float32,
        )
        for s in range(4):
            a = obs.best_ask(s, True)
            f[65 + s] = max(0.0, buy[s] - a[0]) / 10.0 if a is not None else 0.0

        with torch.no_grad():
            x = torch.from_numpy(f).unsqueeze(0)
            m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
            logits, _, self.h = self.net.step(x, self.h, m)
            a_idx = int(logits.argmax(-1)) if self.det else int(torch.multinomial(torch.softmax(logits, -1), 1))
        return decode(a_idx)


# ---------------------------------------------------------------------------
# CRN evaluation runner (seats rotated, identical deal/opponent seeds across arms)
# ---------------------------------------------------------------------------
_PPO_CACHE: dict[str, object] = {}


def load_ppo_cached(ckpt: str | Path):
    key = str(Path(ckpt).resolve())
    if key not in _PPO_CACHE:
        import torch
        from .policy import load_net

        torch.set_num_threads(1)
        _PPO_CACHE[key] = load_net(key)
    return _PPO_CACHE[key]


def build_actor(actor_kind: str, provider, deal_seed: int, seat: int, ppo_ckpt: str | Path | None = None,
                record_ticks: tuple[int, ...] = ()):
    if actor_kind == "Bayesian":
        return BeliefBayesian(provider, seed=deal_seed * 10 + seat, record_ticks=record_ticks)
    if actor_kind == "AdaptiveMM":
        return BeliefAdaptiveMM(provider, record_ticks=record_ticks)
    if actor_kind == "PPOv2":
        assert ppo_ckpt is not None
        return BeliefPPOv2(provider, load_ppo_cached(ppo_ckpt), deterministic=True, record_ticks=record_ticks)
    raise ValueError(f"unknown actor_kind: {actor_kind}")


PPO_REF_CKPT = Path(__file__).resolve().parents[2] / "checkpoints/ppo_v2.pt"


def make_opp(name: str, seed: int, ppo_ckpt: str | Path | None = None):
    """Table opponent by name. PPO_REF is the frozen PPO snapshot, sampled (not argmax), as in the e2b evaluator."""
    if name == "PPO_REF":
        from .policy import PolicyAgent
        return PolicyAgent(load_ppo_cached(ppo_ckpt or PPO_REF_CKPT), deterministic=False, seed=seed)
    return make_agent(name, seed=seed)


def play_one_crn(
    actor_kind: str,
    provider_factory: Callable[[int, int], object],
    table_name: str,
    deal_seed: int,
    ppo_ckpt: str | Path | None = None,
    record_ticks: tuple[int, ...] = (),
) -> dict:
    """Play one deal with seat rotation `rot = deal_seed % 4`, game seed `1_000_000 + deal_seed`."""
    opp_names = TABLES[table_name]
    names = ["EGO"] + opp_names
    rot = deal_seed % 4
    seated = names[rot:] + names[:rot]
    ego_seat = seated.index("EGO")
    agents = []
    ego_agent = None
    for i, n in enumerate(seated):
        if n == "EGO":
            prov = provider_factory(deal_seed, ego_seat)
            ego_agent = build_actor(actor_kind, prov, deal_seed, ego_seat, ppo_ckpt=ppo_ckpt, record_ticks=record_ticks)
            agents.append(ego_agent)
        else:
            agents.append(make_opp(n, seed=deal_seed * 10 + i, ppo_ckpt=ppo_ckpt))
    res = play(agents, seed=1_000_000 + deal_seed)
    profit = float(res.profits[ego_seat])
    top = max(res.profits)
    nw = sum(p == top for p in res.profits)
    win = float((profit == top) / nw)
    out = dict(
        deal=deal_seed,
        profit=profit,
        win=win,
        lifts=int(res.stats[ego_seat]["lifts"]),
        goal=int(res.game.goal),
    )
    if record_ticks and ego_agent is not None:
        out["beliefs"] = ego_agent.belief_log
    return out


def score_belief_log(goals: np.ndarray, beliefs_by_tick: dict[int, np.ndarray]) -> dict[str, dict[str, float]]:
    """Compute accuracy (%) and mutual information proxy (2 - CE_bits) at each recorded tick."""
    out = {}
    for tick, P in sorted(beliefs_by_tick.items()):
        P_clip = np.clip(P, 1e-6, 1.0)
        P_clip = P_clip / P_clip.sum(axis=1, keepdims=True)
        acc = float((P_clip.argmax(axis=1) == goals).mean()) * 100.0
        ce_bits = float(-np.log2(P_clip[np.arange(len(goals)), goals]).mean())
        mi_bits = 2.0 - ce_bits
        out[str(tick)] = dict(acc=round(acc, 3), ce_bits=round(ce_bits, 4), mi_bits=round(mi_bits, 4))
    return out

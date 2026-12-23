"""Goal-suit inference shared by the agents.

All posteriors are over the 12 deck compositions in engine.DECKS (uniform
prior), with multivariate-hypergeometric likelihood prod_s C(d_s, c_s).
"""
from __future__ import annotations

from functools import lru_cache
from math import comb, log2

from .engine import DECKS, DECK_GOAL, POT, CARD_VALUE


@lru_cache(maxsize=None)
def deck_posterior(counts: tuple) -> tuple:
    """P(deck=i | observed suit counts) for the 12 decks."""
    w = [0.0] * 12
    for i, d in enumerate(DECKS):
        x = 1
        for s in range(4):
            if counts[s] > d[s]:
                x = 0
                break
            x *= comb(d[s], counts[s])
        w[i] = x
    tot = sum(w)
    if tot == 0:
        return tuple([1 / 12] * 12)
    return tuple(x / tot for x in w)


@lru_cache(maxsize=None)
def goal_posterior(counts: tuple) -> tuple:
    m = deck_posterior(counts)
    p = [0.0] * 4
    for i in range(12):
        p[DECK_GOAL[i]] += m[i]
    return tuple(p)


# ---- DiSilvio et al. (2021) fundamentalist valuation, as written in CS224R §5 ----

def majority_threshold(goal_size: int) -> int:
    return goal_size // 2 + 1          # 5 for an 8-card goal suit, 6 for 10


@lru_cache(maxsize=None)
def eb(counts: tuple, j: int, jn: int, r: float = 2.0) -> float:
    """Expected value of acquiring one more card of suit j when holding jn,
    given card-count vector `counts` (CS224R eq. for e_b)."""
    m = deck_posterior(counts)
    v = 0.0
    for i, d in enumerate(DECKS):
        if DECK_GOAL[i] != j or m[i] == 0:
            continue
        x = majority_threshold(d[j])
        B = POT - CARD_VALUE * d[j]
        vm = B * (1 - r) / (1 - r ** x) * r ** jn if jn < x else 0.0
        v += m[i] * (CARD_VALUE + vm)
    return v


@lru_cache(maxsize=None)
def conditional_card_value(counts: tuple, j: int, jn: int, r: float = 2.0) -> float:
    """E[10 + vm(d_j, jn) | goal = j, counts], falling back to the exact Figgie prior
    P(d_j=8 | goal=j)=1/3, P(d_j=10 | goal=j)=2/3 when counts assign zero mass to goal=j."""
    m = deck_posterior(counts)
    p_j = 0.0
    v_j = 0.0
    for i, d in enumerate(DECKS):
        if DECK_GOAL[i] != j:
            continue
        p_j += m[i]
        if m[i] == 0.0:
            continue
        x = majority_threshold(d[j])
        B = POT - CARD_VALUE * d[j]
        vm = B * (1 - r) / (1 - r ** x) * r ** jn if jn < x else 0.0
        v_j += m[i] * (CARD_VALUE + vm)
    if p_j > 0.0:
        return v_j / p_j
    # Exact prior conditional on goal=j: 1 deck of size 8 (1/3), 2 decks of size 10 (2/3).
    out = 0.0
    for d_size, w in ((8, 1.0 / 3.0), (10, 2.0 / 3.0)):
        x = majority_threshold(d_size)
        B = POT - CARD_VALUE * d_size
        vm = B * (1 - r) / (1 - r ** x) * r ** jn if jn < x else 0.0
        out += w * (CARD_VALUE + vm)
    return out


def eb_from_posterior(p_goal, counts: tuple, j: int, jn: int, r: float = 2.0) -> float:
    """Generalized DiSilvio valuation using arbitrary goal-suit posterior p_goal in Delta^3.
    Reduces identically to eb(counts, j, jn, r) when p_goal == goal_posterior(counts)."""
    pj = float(p_goal[j])
    if pj <= 0.0:
        return 0.0
    return pj * conditional_card_value(counts, j, jn, r)


def channel_mi_from_alpha(alpha: float) -> float:
    """Exact mutual information I(G; G_tilde) in bits for a 4-ary symmetric channel
    with P(G_tilde = g | g) = alpha in [0.25, 1.0]."""
    if alpha <= 0.25:
        return 0.0
    if alpha >= 1.0:
        return 2.0
    off = (1.0 - alpha) / 3.0
    return 2.0 + alpha * log2(alpha) + (1.0 - alpha) * log2(off)


def channel_alpha_from_mi(mi_bits: float) -> float:
    """Invert channel_mi_from_alpha(alpha) = mi_bits for mi_bits in [0.0, 2.0]."""
    if mi_bits <= 0.0:
        return 0.25
    if mi_bits >= 2.0:
        return 1.0
    lo, hi = 0.25, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if channel_mi_from_alpha(mid) < mi_bits:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def noisy_channel_posterior(counts: tuple, cue: int, alpha: float) -> tuple[float, float, float, float]:
    """Exact Bayes fusion of card-counting posterior P(g | counts) with 4-SC likelihood
    P(cue | g) where P(cue=g | g) = alpha. At alpha=0.25 returns goal_posterior(counts) identically."""
    if alpha >= 1.0:
        return tuple(1.0 if s == cue else 0.0 for s in range(4))
    prior = goal_posterior(counts)
    if alpha <= 0.25:
        return prior
    off = (1.0 - alpha) / 3.0
    w = [prior[s] * (alpha if s == cue else off) for s in range(4)]
    tot = sum(w)
    if tot <= 0.0:
        return tuple(alpha if s == cue else off for s in range(4))
    return tuple(x / tot for x in w)


def sample_channel_cue(goal: int, alpha: float, u: float, wrong_idx: int) -> int:
    """Monotonically coupled 4-SC cue from pre-drawn u ~ U[0,1) and wrong_idx in {0,1,2}."""
    if u < alpha:
        return goal
    others = [s for s in range(4) if s != goal]
    return others[wrong_idx % 3]

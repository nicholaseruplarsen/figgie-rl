"""Unit tests for generalized belief valuation, 4-SC channel, and zero-shot belief actors."""
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figgie.agents import cs224r as C
from figgie.belief import (
    channel_alpha_from_mi,
    channel_mi_from_alpha,
    eb,
    eb_from_posterior,
    goal_posterior,
    noisy_channel_posterior,
    sample_channel_cue,
)
from figgie.engine import play
from figgie.rl.neon_belief import (
    BeliefBayesian,
    BeliefPPOv2,
    CardCountProvider,
    NoisyChannelProvider,
    TABLES,
    load_ppo_cached,
    play_one_crn,
)
from figgie.rl.policy import PolicyAgent


def test_eb_from_posterior_matches_exact_eb():
    rng = random.Random(0)
    for _ in range(200):
        c = tuple(rng.randint(0, 7) for _ in range(4))
        p = goal_posterior(c)
        for j in range(4):
            for jn in range(0, 8):
                assert math.isclose(eb_from_posterior(p, c, j, jn, 2.0), eb(c, j, jn, 2.0), abs_tol=1e-12)


def test_channel_mi_roundtrip_and_placebo_identity():
    assert channel_alpha_from_mi(0.0) == 0.25
    assert channel_alpha_from_mi(2.0) == 1.0
    assert channel_mi_from_alpha(0.25) == 0.0
    assert channel_mi_from_alpha(1.0) == 2.0
    for mi in (0.1, 0.25, 0.5, 0.65, 1.0, 1.15, 1.62, 1.9):
        a = channel_alpha_from_mi(mi)
        assert math.isclose(channel_mi_from_alpha(a), mi, abs_tol=1e-9)
    # Placebo identity at I=0 (alpha=0.25)
    c = (3, 4, 2, 1)
    for cue in range(4):
        assert noisy_channel_posterior(c, cue, 0.25) == goal_posterior(c)
    # Oracle identity at I=2 (alpha=1.0)
    assert noisy_channel_posterior(c, 2, 1.0) == (0.0, 0.0, 1.0, 0.0)


def test_channel_monotonic_coupling():
    # Higher alpha must never flip a correct cue to an incorrect one
    for seed in range(50):
        rng = random.Random(seed)
        u, w = rng.random(), rng.randrange(3)
        goal = seed % 4
        c_lo = sample_channel_cue(goal, 0.5, u, w)
        c_hi = sample_channel_cue(goal, 0.8, u, w)
        if c_lo == goal:
            assert c_hi == goal


def test_belief_bayesian_bit_identical_at_placebo():
    for g in range(15):
        ref = C.Bayesian(seed=g * 10)
        alt = BeliefBayesian(NoisyChannelProvider(0.0, 0, g, 0), seed=g * 10)
        opps1 = [C.FairValue(seed=g * 10 + 1), C.Bayesian(seed=g * 10 + 2), C.MarketMaker(seed=g * 10 + 3)]
        opps2 = [C.FairValue(seed=g * 10 + 1), C.Bayesian(seed=g * 10 + 2), C.MarketMaker(seed=g * 10 + 3)]
        r1 = play([ref] + opps1, seed=1_000_000 + g)
        r2 = play([alt] + opps2, seed=1_000_000 + g)
        assert r1.profits == r2.profits


def test_belief_ppo_v2_identical_at_baseline():
    ckpt = ROOT / "checkpoints/ppo_v2.pt"
    if not ckpt.exists():
        return
    net = load_ppo_cached(ckpt)
    for g in range(5):
        ref = PolicyAgent(net, deterministic=True)
        alt = BeliefPPOv2(CardCountProvider(), net, deterministic=True)
        opps1 = [C.FairValue(seed=g * 10 + 1), C.Bayesian(seed=g * 10 + 2), C.MarketMaker(seed=g * 10 + 3)]
        opps2 = [C.FairValue(seed=g * 10 + 1), C.Bayesian(seed=g * 10 + 2), C.MarketMaker(seed=g * 10 + 3)]
        r1 = play([ref] + opps1, seed=1_000_000 + g)
        r2 = play([alt] + opps2, seed=1_000_000 + g)
        assert r1.profits == r2.profits


def test_all_tables_and_actors_smoke():
    ckpt = ROOT / "checkpoints/ppo_v2.pt"
    for tbl in TABLES:
        for actor in ("Bayesian", "AdaptiveMM", "PPOv2"):
            r = play_one_crn(actor, lambda d, s: NoisyChannelProvider(1.0, 60, d, s), tbl, 42, ppo_ckpt=ckpt)
            assert math.isfinite(r["profit"])


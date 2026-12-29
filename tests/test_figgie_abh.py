"""Figgie ABH: pure-core tests, the online/offline bank equivalence, and the expert:dr == neon_slot identity."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie import abh  # noqa: E402

SMOKE_BUNDLE = os.environ.get("ABH_BUNDLE", str(ROOT / "results/figgie_abh/belief/bundle.pt"))


def test_adashare_moves_to_best_expert_and_keeps_share():
    w, u = abh.adashare_init(3)
    for _ in range(30):
        w, u = abh.adashare_update(w, u, np.array([1.0, 0.5, 1.2]), eta=1.0)
    we = abh.adashare_weights(w, u)
    assert we.argmax() == 1 and we[1] > 0.8
    assert (we > 0).all() and abs(we.sum() - 1) < 1e-9


def test_match_combine_uses_only_past_labels():
    rng = np.random.default_rng(0)
    lq = np.log(rng.dirichlet(np.ones(4), size=(5, 7, 3)))
    y = rng.integers(0, 4, 5)
    P1, W1 = abh.match_combine(lq, y)
    y2 = y.copy(); y2[-1] = (y[-1] + 1) % 4          # the last label can change nothing in the forecasts
    P2, W2 = abh.match_combine(lq, y2)
    np.testing.assert_array_equal(P1, P2)
    np.testing.assert_allclose(W1[0], np.full(3, 1 / 3))
    np.testing.assert_allclose(P1.sum(-1), 1, atol=1e-9)


def test_filter_normalised_and_zero_beta_is_hand():
    rng = np.random.default_rng(1)
    Phi = rng.normal(size=(2, 6, 4, abh.K_PHI)).astype(np.float32)
    lp = np.log(rng.dirichlet(np.ones(4), size=(2, 6)))
    np.testing.assert_allclose(np.exp(abh.filter_logp(Phi, rng.normal(size=abh.K_PHI), lp)).sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(abh.filter_logp(Phi, np.zeros(abh.K_PHI), lp), lp - np.logaddexp.reduce(lp, -1, keepdims=True),
                               atol=1e-6)


def test_tracker_zero_init_is_uniform_linear_pool():
    rng = np.random.default_rng(2)
    Q = rng.dirichlet(np.ones(4), size=(3, 5, abh.N_E))
    F = abh.tracker_features(np.log(Q), np.zeros((3, 5)))
    lq, g, _ = abh.Tracker()(torch.from_numpy(F))
    np.testing.assert_allclose(np.exp(lq.detach().numpy()), Q.mean(2), atol=1e-5)
    np.testing.assert_allclose(g.detach().numpy(), 1 / abh.N_E, atol=1e-6)


def test_leakage_assert():
    import unseen_adapt as UA
    assert abh.assert_leakage_free(UA.DR_POOL + UA.TCLEAN_POOL)
    with pytest.raises(AssertionError):
        abh.assert_leakage_free(["Bayesian", "fb.PotMM"])
    assert set(abh.EXCLUDED) == set(UA.EXCLUDED)


def test_seat_table_copy_matches_evaluator():
    import figgie_abh_eval as E
    import neon_e2b_train_eval as N
    for t in ("T_clean_rs", "T_eval", "T_heldout"):
        for g in range(610_000, 610_040):
            assert E.seat_table(t, g) == N.seat_table(t, g)


@pytest.mark.skipif(not Path(SMOKE_BUNDLE).exists(), reason="needs a fitted bundle")
def test_online_matches_offline_and_expert_dr_is_neon_slot():
    """One real game: the online featurizer's expert bank equals the offline bank on the same 85-d stream, and
    abh_slot|expert:dr writes exactly the neon_slot:dr_opp_aug observation."""
    import figgie_abh as OFF
    from figgie.agents.registry import make as make_agent
    from figgie.engine import play
    from figgie.rl.abh_feats import AbhSlotFeaturizer, load_bundle
    from figgie.rl.features import FlowFeaturizer
    from figgie.rl.neon_e2b_feats import SlotExogFeaturizer

    b = load_bundle(SMOKE_BUNDLE)

    class Dual:
        def reset(self, obs):
            self.a = AbhSlotFeaturizer(obs, spec=f"{SMOKE_BUNDLE}|expert:dr")
            self.s = SlotExogFeaturizer(obs, path=b["dr_enc"])
            self.f = FlowFeaturizer(obs)
            self.inner = make_agent("Bayesian", seed=5)
            self.inner.reset(obs)
            self.hand0 = tuple(obs.initial_hand)
            self.xa, self.xs, self.x85 = [], [], []

        def act(self, obs):
            self.xa.append(self.a(obs)); self.xs.append(self.s(obs)); self.x85.append(self.f(obs))
            return self.inner.act(obs)

        def __getattr__(self, k):
            if k in ("inner",):
                raise AttributeError(k)
            return getattr(self.inner, k)

    ego = Dual()
    agents = [ego] + [make_agent(n, seed=i) for i, n in enumerate(("Bayesian", "fig.AdaptiveMM", "fa.Spread"))]
    play(agents, seed=1_234_567)
    np.testing.assert_array_equal(np.stack(ego.xa), np.stack(ego.xs))
    X = np.stack(ego.x85)[None]
    betas = {k: v for k, v in b["betas_np"].items()}
    off, _, _ = OFF.base_bank(dict(X=X, h0=[ego.hand0]), betas)
    on = np.stack(ego.a.hist)[None]
    np.testing.assert_allclose(on[..., :6, :], off, atol=2e-4)
    trk_off = OFF.run_tracker(b["net"], OFF.trk_inputs(off))
    np.testing.assert_allclose(on[..., 6, :], trk_off, atol=2e-4)


def test_summary_gates():
    import figgie_abh_summary as S
    assert S.placebo_gate(dict(lo=-0.1, hi=0.2)) == "PASS"
    assert S.placebo_gate(dict(lo=0.1, hi=0.9)) == "FAIL"
    assert S.seeds_distinct({301: 1.0, 302: 2.0}) and not S.seeds_distinct({301: 1.0, 302: 1.0})


@pytest.mark.skipif(not Path(SMOKE_BUNDLE).exists(), reason="needs a fitted bundle")
def test_belief_fairvalue_on_hand_prior_is_fairvalue():
    """No-learner pin: BeliefFairValue fed its own hand prior replays the plain FairValue trader deal by deal."""
    import figgie_abh_eval as E
    deals = E.eval_deals(301, 3)
    ref = [r["profit"] for r in E.eval_table("FairValue", "", "expert:hand", "T_heldout", deals, 1, 1.0, None)]
    got = [r["profit"] for r in E.eval_table("fv", f"abh_slot:{SMOKE_BUNDLE}|expert:hand", "expert:hand", "T_heldout",
                                             deals, 1, 1.0, None)]
    assert got == ref

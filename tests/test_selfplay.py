"""Both self-play runners, replayed action by action through the reference Python rules (engine, features).

Deals and turn order are read off the recorded rows themselves (each seat's first look shows its starting hand, and
`seat` is the order), so the check does not depend on either runner's random stream.
"""
import os
import random

import numpy as np
import pytest
from test_c_engine import Reference

from figgie import engine

torch = pytest.importorskip("torch")

from figgie.selfplay.c_torch import Policy, Rollout  # noqa: E402

DEVICE = os.environ.get("FIGGIE_DEVICE", "cpu")          # "cuda" exercises the pinned-memory overlap path
SHAPING = (0.5, 0.995, 0.0, 0.1)
ENVS, STEPS, CHUNK = 2, 1100, 110          # a game is 960 rows, so every env crosses a restart, in several collects


def replay(d, tol):
    """d: runner fields as numpy [T, envs, ...]. tol 0 demands identical bits."""
    def same(a, b):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol) if tol else np.testing.assert_array_equal(a, b)

    finished = trades = 0
    for i in range(d["seat"].shape[1]):
        ref, start = None, 0
        for t in range(d["seat"].shape[0]):
            if t == 0 or d["done"][t, i]:
                if ref is not None:
                    profits, finals = ref.finals()
                    np.testing.assert_allclose(d["final_reward"][t, i], finals, rtol=0, atol=max(tol, 1e-6))
                    assert t % (240 * 4) == 0 and abs(sum(profits)) < 1e-9
                    trades += len(ref.g.trades)
                    finished += 1
                deck = int(d["deck"][t, i])
                g = engine.Game(None, 0, deck=deck)
                first = {int(d["seat"][t + k, i]): d["obs"][t + k, i, 4:8] for k in range(4)}
                g.hands = [[int(round(float(x) * 10)) for x in first[p]] for p in range(4)]
                g.hands0 = [h[:] for h in g.hands]
                ref, start = Reference(g, random.Random(0), [None] * 4, SHAPING), t
            g.tick = (t - start) // 4
            p = int(d["seat"][t, i])
            f, m, r = ref.observe(p)
            same(d["obs"][t, i], f)
            np.testing.assert_array_equal(d["mask"][t, i], m)
            same(d["reward"][t, i], np.float32(r))
            assert (d["deck"][t, i], d["goal"][t, i]) == (g.deck_id, g.goal)
            assert d["mask"][t, i, d["action"][t, i]]
            ref.play(p, int(d["action"][t, i]))
    assert finished == d["seat"].shape[1] and trades > 0


def run_torch(policy):
    torch.manual_seed(3)
    r = Rollout(policy, ENVS, CHUNK, device=DEVICE, seed=11)
    chunks = [{k: v.cpu().numpy().copy() for k, v in r.collect().items()} for _ in range(STEPS // CHUNK)]
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def run_jax(policy):
    jax = pytest.importorskip("jax")
    from figgie.selfplay import jax_run

    # XLA's GPU default drifts past the tolerances below against a float32 recompute
    jax.config.update("jax_default_matmul_precision", "highest")
    w, carry = jax_run.from_torch(policy.state_dict()), jax_run.init(jax.random.PRNGKey(3), ENVS)
    chunks = []
    for _ in range(STEPS // CHUNK):
        carry, data = jax_run.collect(w, carry, CHUNK)
        chunks.append({k: np.asarray(v) for k, v in data.items()})
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def check_recurrence(policy, d):
    """Each row's state, value and log-probability come from that seat's own history in that game, one row at a time."""
    with torch.no_grad():
        for i in range(d["seat"].shape[1]):
            h = torch.zeros(4, policy.hidden)
            for t in range(d["seat"].shape[0]):
                if d["done"][t, i]:
                    h.zero_()
                p = int(d["seat"][t, i])
                np.testing.assert_allclose(d["h"][t, i], h[p].numpy(), atol=1e-4)
                logits, value, belief, new = policy(torch.from_numpy(d["obs"][t, i:i + 1].copy()), h[p:p + 1],
                                                    torch.from_numpy(d["mask"][t, i:i + 1].copy()))
                h[p] = new[0]
                assert abs(float(value) - d["value"][t, i]) < 1e-4
                assert abs(float(logits.log_softmax(-1)[0, int(d["action"][t, i])]) - d["logp"][t, i]) < 1e-4
                np.testing.assert_allclose(d["belief"][t, i], belief[0].numpy(), atol=1e-4)


@pytest.mark.parametrize("run,tol", [(run_torch, 0), (run_jax, 1e-5)], ids=["c_torch", "jax"])
def test_runner_matches_the_reference_rules(run, tol):
    torch.manual_seed(0)
    policy = Policy()
    d = run(policy)
    policy.cpu()
    replay(d, tol)
    check_recurrence(policy, d)

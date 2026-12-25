"""figgie/jax_env.py against the C engine (itself bit-checked against the Python rules), turn by turn."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from figgie import jax_env as fj  # noqa: E402
from figgie.c_engine import CEnv  # noqa: E402

STATE = ("deck", "goal", "tick", "hands", "hands0", "cash", "bids", "asks", "last_price")


def choose(rng, mask):
    """A random legal action, favouring lifts and hits so that games trade, and sometimes one the engine must reject."""
    if rng.random() < 0.1:
        return int(rng.integers(fj.N_ACTIONS))
    takes = np.flatnonzero(mask[249:]) + 249
    if len(takes) and rng.random() < 0.3:
        return int(rng.choice(takes))
    return int(rng.choice(np.flatnonzero(mask)))


@pytest.mark.parametrize("lift_alpha,games", [(0.0, 12), (0.3, 3)])
def test_turns_match_the_c_engine(lift_alpha, games):
    turn = jax.jit(fj.turn, static_argnames=())
    observe, settle, final = jax.jit(fj.observe), jax.jit(fj.settle), jax.jit(fj.final_reward)
    rng = np.random.default_rng(0)
    env = CEnv(shaping=(0.5, 0.995, lift_alpha, 0.1))
    env.seed(5)
    trades = 0
    for _ in range(games):
        env.start_episode()
        st = env.state()
        pile = np.concatenate([np.repeat(np.arange(4), st["hands"][p]) for p in range(4)])
        s = fj.deal(jnp.int32(st["deck"].reshape(())), jnp.asarray(pile), jnp.arange(4))
        while (p := env.peek()) >= 0:
            obs, mask, reward = env.observe(p)
            s, j_obs, j_mask, j_reward = observe(s, p)
            np.testing.assert_allclose(np.asarray(j_obs), obs, atol=1e-6)
            np.testing.assert_array_equal(np.asarray(j_mask), mask)
            np.testing.assert_allclose(float(j_reward), reward, atol=1e-4)
            a = choose(rng, mask)
            env.turn(a)
            s = turn(s, p, a, lift_alpha)
            st = env.state()
            if bool(s.done):
                st["tick"] = np.asarray(s.tick)[None]       # the C clock also stops at the last tick
            for k in STATE:
                np.testing.assert_array_equal(np.asarray(getattr(s, k)).reshape(st[k].shape), st[k], err_msg=k)
            trades += len(env.trades())
        assert bool(s.done)
        profit = settle(s)
        np.testing.assert_allclose(np.asarray(profit), env.settle(), atol=1e-4)
        np.testing.assert_allclose(np.asarray(final(s, profit)), [env.final_reward(i) for i in range(4)], atol=1e-4)
    assert trades > 20 * games


def test_a_player_can_spend_the_last_dollar():
    """Cash rarely runs down to the price in random play, so the C parity games do not reach this boundary."""
    s = fj.deal(jnp.int32(0), jnp.arange(40) % 4, jnp.arange(4))                  # everyone holds suit 0
    s = s._replace(cash=s.cash.at[0].set(5))
    assert bool(fj.legal_mask(s, 0)[5]) and not bool(fj.legal_mask(s, 0)[6])          # bid suit 0 at 5, not 6
    assert int(fj.turn(s, 0, 5).bids[0, 0]) == 5
    s = fj.turn(s, 1, 120 + 5)                                                        # seat 1 asks 5 for suit 0
    assert int(fj.turn(s, 0, 249).cash[0]) == 0                                       # seat 0 lifts it

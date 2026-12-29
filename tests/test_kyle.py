"""Pure checks of the E3-Kyle seats, batch and wiring. No game is played: single states, crafted rows and tracing."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from figgie import jax_env as fj  # noqa: E402
from figgie.selfplay import jax_ppo as J, jax_run, kyle, kyle_bots as B  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import e3_kyle_run as R  # noqa: E402

KEYS = jax.random.split(jax.random.PRNGKey(3), 400)
ORACLE = jax.jit(jax.vmap(B.oracle_action, (None, None, None, 0)))
NOISE = jax.jit(jax.vmap(B.noise_action, (None, None, None, 0, None, None)))


def state(goal=0, bids=(), asks=()):
    """A crafted table: bids and asks are (seat, suit, price)."""
    deck = int(np.flatnonzero(fj.DECK_GOAL == goal)[0])
    s = fj.deal(jnp.int32(deck), jnp.arange(40) % 4, jnp.arange(4))
    for field, quotes in (("bids", bids), ("asks", asks)):
        for seat, suit, price in quotes:
            s = s._replace(**{field: getattr(s, field).at[seat, suit].set(price)})
    return s


def acts(f, s, seat, *extra):
    mask = fj.legal_mask(s, seat)
    a = np.asarray(f(s, seat, mask, KEYS, *extra))
    assert np.asarray(mask)[a].all()
    return [tuple(int(x) for x in fj.decode(int(v))) for v in np.unique(a)]


def test_action_indices_match_the_decoder():
    for suit in range(4):
        assert tuple(map(int, fj.decode(int(B.quote(B.BID0, suit, 7))))) == (fj.BID, suit, 7)
        assert tuple(map(int, fj.decode(int(B.quote(B.ASK0, suit, 30))))) == (fj.ASK, suit, 30)
        assert tuple(map(int, fj.decode(B.LIFT0 + suit)))[:2] == (fj.LIFT, suit)
        assert tuple(map(int, fj.decode(B.HIT0 + suit)))[:2] == (fj.HIT, suit)


def test_oracle_takes_only_trades_that_pay():
    assert acts(ORACLE, state(goal=2, asks=[(1, 2, 9)]), 0) == [(fj.LIFT, 2, 0)]             # cheap goal card
    assert acts(ORACLE, state(goal=2, bids=[(1, 0, 6)]), 0) == [(fj.HIT, 0, 0)]              # paid for a zero card
    kinds = acts(ORACLE, state(goal=2, asks=[(1, 0, 1), (1, 2, 30)]), 0)                      # nothing worth taking
    assert not [k for k in kinds if k[0] in (fj.LIFT, fj.HIT)]


def test_oracle_quotes_only_the_goal_bid_and_hides_its_value():
    kinds = acts(ORACLE, state(goal=1), 3)
    bids, asks = [k for k in kinds if k[0] == fj.BID], [k for k in kinds if k[0] == fj.ASK]
    assert bids and {k[1] for k in bids} == {1} and max(k[2] for k in bids) <= B.QUOTE_CAP
    assert {k[1] for k in asks} == {0, 2, 3}
    high = acts(ORACLE, state(goal=1, bids=[(0, 1, B.QUOTE_CAP)]), 3)
    assert not [k for k in high if k[0] == fj.BID]


def test_noise_chases_its_favorite_and_quotes_every_suit():
    kinds = acts(NOISE, state(), 0, 3, 0.5)
    assert {k[1] for k in kinds if k[0] == fj.BID} == {0, 1, 2, 3} == {k[1] for k in kinds if k[0] == fj.ASK}
    top = {s: max(k[2] for k in kinds if k[0] == fj.BID and k[1] == s) for s in range(4)}
    assert top[3] > max(top[s] for s in range(3))
    assert (fj.LIFT, 3, 0) in acts(NOISE, state(asks=[(1, 3, 10)]), 0, 3, 0.5)


def test_only_the_oracle_depends_on_the_hidden_goal():
    """One observable history, all twelve hidden decks."""
    w = kyle.init_params(0, 16)
    s = state(bids=[(1, 0, 8), (2, 1, 9)], asks=[(1, 2, 9), (3, 3, 8)])

    def turn(deck):
        t, obs, mask, reward = fj.observe(s._replace(deck=deck, goal=jnp.asarray(fj.DECK_GOAL, jnp.int32)[deck]), 0)
        out = jax_run.forward(w, obs[None], jnp.linspace(-1, 1, 16)[None], mask[None])
        return (obs, mask, reward, out), NOISE(t, 0, mask, KEYS, 1, 0.3), ORACLE(t, 0, mask, KEYS)

    seen, noise, oracle = jax.jit(jax.vmap(turn))(jnp.arange(12))
    for x in jax.tree.leaves(seen):                                     # observation, mask, reward, every output
        assert float(jnp.abs(x.astype(jnp.float32) - x[:1].astype(jnp.float32)).max()) == 0
    assert bool((noise == noise[:1]).all())
    for i in range(12):
        for j in range(12):
            assert bool((oracle[i] == oracle[j]).all()) == (fj.DECK_GOAL[i] == fj.DECK_GOAL[j])


def test_swap_goal_changes_only_the_hidden_fields():
    c = kyle.fixed_carry(R.TRAIN_KEY, 16, jax.random.PRNGKey(0), 8)
    d = kyle.swap_goal(c)
    assert (np.asarray(c["states"].goal) != np.asarray(d["states"].goal)).all()
    assert (np.asarray(d["states"].goal) == fj.DECK_GOAL[np.asarray(d["states"].deck)]).all()
    same = lambda x, y: jax.tree.all(jax.tree.map(lambda a, b: bool((a == b).all()), x, y))     # noqa: E731
    z = jnp.zeros(())
    assert same(c["states"]._replace(deck=z, goal=z), d["states"]._replace(deck=z, goal=z))
    assert same({k: v for k, v in c.items() if k != "states"}, {k: v for k, v in d.items() if k != "states"})


def test_roster_mix_seats_and_favorites():
    envs = 8192
    r = jax.tree.map(np.asarray, B.kyle_roster(jax.random.PRNGKey(1), envs))
    count = np.stack([(r.role == k).sum(1) for k in range(3)], 1)
    kinds, n = np.unique(count, axis=0, return_counts=True)
    assert {tuple(k.tolist()): int(v) for k, v in zip(kinds, n)} == {(4, 0, 0): 2048, (2, 1, 1): 2048, (1, 1, 2): 4096}
    assert (r.role == B.LEARNER).sum() == 4 * 4096 == 2 * envs                      # the self-play arm's learner seats
    five_sigma = lambda p, m: 5 * (p * (1 - p) / m) ** 0.5                           # noqa: E731
    for seat in range(4):
        assert abs((r.role[2048:, seat] == B.ORACLE).mean() - 0.25) < five_sigma(0.25, 6144)
    noise = r.role == B.NOISE
    fav = np.bincount(r.fav[noise], minlength=4) / noise.sum()
    assert np.abs(fav - 0.25).max() < five_sigma(0.25, noise.sum())
    with pytest.raises(ValueError):
        B.table_mix(12)


def rows(envs, seed=0):
    """Crafted rollout rows: every tick a random seat order, random numbers elsewhere."""
    g = np.random.default_rng(seed)
    T = J.GAME_STEPS
    seat = np.concatenate([np.stack([g.permutation(4) for _ in range(envs)], 1) for _ in range(fj.TICKS)])
    mask = g.random((T, envs, fj.N_ACTIONS)) < 0.5
    mask[..., 0] = True
    f = lambda *s: jnp.asarray(g.normal(size=(T, envs, *s)), jnp.float32)            # noqa: E731
    data = dict(obs=f(85), mask=jnp.asarray(mask), action=jnp.zeros((T, envs), jnp.int32), logp=f() - 5, value=f(),
                seat=jnp.asarray(seat, jnp.int32), deck=jnp.asarray(g.integers(0, 12, (T, envs)), jnp.int32),
                goal=jnp.asarray(g.integers(0, 4, (T, envs)), jnp.int32), reward=f())
    return data, jnp.asarray(g.normal(size=(envs, 4)), jnp.float32)


def test_all_learner_batch_equals_the_stock_one():
    data, final = rows(8)
    seq = kyle.learner_batch(data, final, jnp.zeros((8, 4), jnp.int32), 32)
    assert bool(seq.pop("seat_ok")) and bool((seq.pop("weight") == 1).all())
    want = J.seat_sequences(data, final)
    assert set(seq) == set(want)
    for k in want:
        np.testing.assert_array_equal(seq[k], want[k], err_msg=k)


def test_scripted_rows_cannot_reach_the_learner_batch():
    """Overwrite everything the scripted seats did with NaN and nonsense: the batch does not move."""
    data, final = rows(8)
    role = B.kyle_roster(jax.random.PRNGKey(5), 8).role
    bot = role[jnp.arange(8), data["seat"]] != B.LEARNER
    assert bot.any() and not bot.all()
    bad = {k: jnp.where(bot.reshape(bot.shape + (1,) * (v.ndim - 2)),
                        jnp.nan if v.dtype == jnp.float32 else False if v.dtype == bool else 3, v)
           for k, v in data.items() if k != "seat"}
    a = kyle.learner_batch(data, final, role, 16)
    b = kyle.learner_batch(dict(bad, seat=data["seat"]), jnp.where(role == B.LEARNER, final, jnp.nan), role, 16)
    assert bool(a["seat_ok"]) and bool(b["seat_ok"])
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        assert np.isfinite(np.asarray(a[k], np.float64)).all()
    env, seat = np.nonzero(np.asarray(role) == B.LEARNER)
    for c, (e, s) in enumerate(zip(env, seat)):
        t = np.flatnonzero(np.asarray(data["seat"])[:, e] == s)
        assert len(t) == J.SEAT_STEPS
        np.testing.assert_array_equal(a["obs"][:, c], np.asarray(data["obs"])[t, e])
        np.testing.assert_array_equal(a["reward"][:-1, c], np.asarray(data["reward"])[t[1:], e])
        assert a["reward"][-1, c] == final[e, s]


def test_high_bid_hits():
    bid = jnp.asarray([[[0, 9, 3, 0]], [[5, 5, 0, 0]], [[0, 0, 0, 0]], [[0, 9, 3, 0]], [[1, 0, 0, 0]]], jnp.int8)
    goal = jnp.asarray([[1], [0], [0], [1], [2]])
    counted = jnp.asarray([[True], [True], [True], [False], [True]])
    hit, seen = kyle.high_bid_hits(bid, goal, counted)                # a hit, a tie, no bid, a bot's turn, a miss
    assert (int(hit[0]), int(seen[0])) == (1, 2)


def test_fill_names_both_sides():
    s = state(asks=[(2, 1, 9)])
    after = fj.turn(s, 0, B.LIFT0 + 1)
    assert kyle._fill(s, after, after.trades_per_suit - s.trades_per_suit).tolist() == [0, 2, 1, 9, 1]


def test_config_is_the_sp_recipe_except_for_the_table_count():
    assert R.arm_config("sp_ctrl") == J.Config() and R.arm_config("sp_kyle") == J.Config(envs=8192)


def test_init_params_match_the_stock_ones():
    a, b = kyle.init_params(601, 32), J.init_params(601, 32)
    assert set(a) == set(b) and all(bool((a[k] == b[k]).all()) for k in a)


def test_full_size_shapes_and_the_same_ppo_problem():
    """Tracing only: at 8192 tables the PPO step gets exactly the shapes that 4096 self-play tables give it."""
    k, c = R.arm_config("sp_kyle"), R.arm_config("sp_ctrl")
    w, key = kyle.init_params(0, 512), jax.random.PRNGKey(0)
    carry, ctrl = (jax.eval_shape(lambda x, n=x_.envs: jax_run.init(x, n, 512), key) for x_ in (k, c))
    roster = jax.eval_shape(lambda x: B.kyle_roster(x, k.envs), key)
    nxt, data, end = jax.eval_shape(lambda *a: kyle.play(*a, k.lift_alpha), w, carry, roster)
    shapes = lambda t: jax.tree.map(lambda x: (x.shape, x.dtype), t)                 # noqa: E731
    assert shapes(nxt) == shapes(carry)                                              # the next game can start
    seq = jax.eval_shape(lambda *a: kyle.learner_batch(*a, 2 * k.envs), data, nxt["final_reward"], roster.role)
    seq.pop("seat_ok")
    n2, d2 = jax.eval_shape(lambda w, x: jax_run.collect(w, x, J.GAME_STEPS, slim=True), w, ctrl)
    s2 = jax.eval_shape(J.seat_sequences, d2, n2["final_reward"])
    s2["weight"] = jax.ShapeDtypeStruct((c.envs * 4,), jnp.float32)
    assert shapes(seq) == shapes(s2)
    assert seq["obs"].shape == (240, 16384, 85)
    opt = J.optimizer(k).init(w)
    jax.eval_shape(lambda *a: J.ppo_update(*a, k), w, opt, key, seq)
    jax.eval_shape(kyle.market_stats, data, end, roster.role)


def test_training_path_loads_no_evaluation_bots():
    code = ("import sys; sys.path[:0] = ['.', 'scripts']\n"
            "import e3_kyle_run as R, t7833_run\n"
            "from figgie.selfplay import jax_ppo as J, kyle\n"
            "from figgie.rl.policy import load_net\n"
            "J.to_checkpoint(kyle.init_params(0, 8), 8)\n"
            "print(R.eval_modules_loaded(sys.modules), sorted(m for m in sys.modules if m.startswith('figgie.agents')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[] ['figgie.agents', 'figgie.agents.cs224r']", out
    assert R.eval_modules_loaded(["figgie.c_eval", "neon_e1_voi", "jax"]) == ["figgie.c_eval", "neon_e1_voi"]


def test_deal_keys_are_registered_and_clear_of_every_other_block():
    from deal_blocks import parse

    got = parse((ROOT / "docs/TEST_BLOCKS.md").read_text())
    mine = [r for r in got if "E3-Kyle" in r["studies"]]
    assert len(mine) == 4
    sealed = [dict(first=a, last=b) for a, b in ((3_200_000, 3_229_999), (4_500_000, 4_501_999))]
    shifted = [dict(first=r["first"] + 1_000_000, last=r["last"] + 1_000_000) for r in got + sealed]    # engine seeds
    for m in mine:
        for r in [r for r in got if r is not m] + sealed + shifted:
            assert m["last"] < r["first"] or r["last"] < m["first"], (m, r)
    assert any(r["first"] <= R.TRAIN_KEY + min(R.SEEDS) and R.TRAIN_KEY + max(R.SEEDS) <= r["last"] for r in mine)

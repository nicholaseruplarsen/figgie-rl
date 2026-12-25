"""Bit-exact parity of figgie/c_engine against the Python reference.

Every comparison is exact: integers with ==, floats by their bytes. The Python side is the unmodified engine,
agents and featurizers; C gets the same seeds, so deals, turn order and bot randomness must come out identical.
FIGGIE_PARITY_DEALS sets the deals per table of the turn-by-turn test (default 400, so 1,200 deals).
"""
import os
import random

import numpy as np
import pytest

from figgie import engine
from figgie.actions import decode, legal_mask
from figgie.agents import cs224r, figment, figgieauto, figgiebot, registry
from figgie.c_engine import BOT_KINDS, EXTERNAL, CEnv, CFiggieVec
from figgie.rl.env import FiggieEnv
from figgie.rl.features import FlowFeaturizer
from figgie.rl.neon_belief import TABLES
from figgie.rl.neon_e2b_feats import SlotExogFeaturizer

DEALS = int(os.environ.get("FIGGIE_PARITY_DEALS", "400"))
SCRIPTED = sorted(BOT_KINDS, key=BOT_KINDS.get)
LABELS = {"T_eval": "Legacy", "T_heldout": "Unseen", "T_clean_rs": "Matched"}
SHAPING = (0.5, 0.995, 0.3, 0.1)                      # lift_alpha > 0 so the bonus path is exercised


def test_bot_names_match_the_registry_classes():
    want = {"Bayesian": cs224r.Bayesian, "fig.AdaptiveMM": figment.AdaptiveMM, "FairValue": cs224r.FairValue,
            "MarketMaker": cs224r.MarketMaker, "fb.PotMM": figgiebot.PotMM, "fa.TheHoarder": figgieauto.TheHoarder}
    assert {n: registry.AGENTS[n] for n in BOT_KINDS} == want


def seats_for(table, deal):
    """neon_e2b_train_eval.seat_table. PPO_REF is a network, so here that seat is external."""
    if table.endswith("_rs"):
        opps = list(TABLES[table[:-3]])
        random.Random(deal * 7919 + 13).shuffle(opps)
    else:
        opps = list(TABLES[table])
    slots = ["EGO"] + opps
    rot = deal % 4
    return slots[rot:] + slots[:rot]


def primitives(acts):
    """engine.play's normalisation of an agent's return value, padded to (kind, suit, price)."""
    if not acts:
        return []
    if isinstance(acts, tuple):
        acts = (acts,)
    return [tuple(a) + (0,) * (3 - len(a)) for a in acts]


def same_bits(a, b):
    return a.dtype == b.dtype and a.tobytes() == b.tobytes()


def check_state(cenv, g):
    s = cenv.state()
    assert (int(s["deck"]), int(s["goal"]), int(s["rejected"]), int(s["n_trades"])) == (
        g.deck_id, g.goal, g.rejected, len(g.trades))
    for name, ref in (("hands", g.hands), ("hands0", g.hands0), ("cash", g.cash), ("bids", g.bids),
                      ("asks", g.asks), ("last_price", [p or 0 for p in g.last_price])):
        assert s[name].tolist() == list(ref), name


class Reference:
    """One Python game advanced turn by turn, with every seat's featurizer and FiggieEnv reward bookkeeping."""

    def __init__(self, g, order_rng, agents, shaping):
        self.g, self.order_rng, self.agents = g, order_rng, agents     # agents[p] is None for an external seat
        self.beta, self.gamma, self.alpha, self.scale = shaping
        self.obs = [engine.Obs(g, p) for p in range(4)]
        for p, a in enumerate(agents):
            if a is not None:
                a.reset(self.obs[p])
        self.feats = [FlowFeaturizer(o) for o in self.obs]
        self.phi, self.prev, self.bonus, self.seen = [0.0] * 4, [0.0] * 4, [0.0] * 4, [False] * 4

    def turns(self):
        order = list(range(4))
        for t in range(self.g.cfg.ticks):
            self.g.tick = t
            self.order_rng.shuffle(order)
            yield from order

    def observe(self, p):
        f = self.feats[p](self.obs[p])
        self.prev[p] = self.phi[p]
        self.phi[p] = self.feats[p].potential(self.obs[p])
        r = (self.beta * (self.gamma * self.phi[p] - self.prev[p]) + self.bonus[p]) * self.scale if self.seen[p] else 0.0
        self.seen[p] = True
        return f, legal_mask(self.obs[p]), r

    def play(self, p, action):
        g = self.g
        if self.agents[p] is not None:
            acts = primitives(self.agents[p].act(self.obs[p]))
            for a in acts:
                g.apply(p, *a)
            return acts
        act = decode(action)
        s = act[1] if len(act) > 1 else 0
        jn, n0 = g.hands[p][s], len(g.trades)
        g.apply(p, act[0], s, act[2] if len(act) > 2 else 0)
        self.bonus[p] = 0.0
        if len(g.trades) > n0 and g.trades[-1].buyer == p and act[0] in (engine.LIFT, engine.BID):
            lv = cs224r.eb(self.feats[p].counts, s, jn)
            self.bonus[p] = self.alpha * max(0.0, lv - g.trades[-1].price)
        return primitives(act)

    def finals(self):
        profits = self.g.settle()
        return profits, [(profits[p] - self.beta * self.phi[p] + self.bonus[p]) * self.scale for p in range(4)]


def lockstep(cenv, ref, rng, slots=False):
    """Drive both sides to the end of the game, comparing after every turn. Returns (turns, trades).
    Every seat is observed on its own turns, bots included, so obs, mask and reward are compared everywhere."""
    turns = 0
    for p in ref.turns():
        assert cenv.peek() == p
        f, m, r = ref.observe(p)
        cf, cm, cr = cenv.observe(p)
        assert same_bits(cf, f), (turns, p, np.flatnonzero(cf != f))
        assert np.array_equal(cm, m), (turns, p, np.flatnonzero(cm != m))
        assert cr == r, (turns, p, cr, r)
        if slots and turns % 17 == 0:
            post = rng.dirichlet(np.ones(4))
            if turns % 51 == 0:                        # a posterior with zero mass on one suit
                post[rng.integers(4)] = 0.0
                post /= post.sum()
            p_t = tuple(float(v) for v in post)
            x = f.copy()
            SlotExogFeaturizer._fill_slots(ref.feats[p], x, p_t, ref.obs[p])
            assert same_bits(cenv.slots(p, p_t), np.concatenate([x[45:57], x[65:69]]))
        action = 0
        if ref.agents[p] is None:
            action = int(rng.choice(np.flatnonzero(m)))
            if rng.random() < 0.02:                    # also feed actions the engine must reject
                action = int(rng.integers(257))
        n0 = len(ref.g.trades)
        sent = ref.play(p, action)
        cenv.turn(action)
        assert cenv.orders() == sent, (turns, p, cenv.orders(), sent)
        assert cenv.trades() == [(t.tick, t.suit, t.price, t.buyer, t.seller, int(t.buyer_aggressed))
                                 for t in ref.g.trades[n0:]]
        check_state(cenv, ref.g)
        turns += 1
    assert cenv.peek() == -1
    profits, finals = ref.finals()
    assert cenv.settle().tobytes() == np.array(profits, np.float64).tobytes()
    for p in range(4):
        assert cenv.final_reward(p) == finals[p]
    return turns, len(ref.g.trades)


@pytest.mark.parametrize("table", list(LABELS), ids=list(LABELS.values()))
def test_turn_by_turn_parity_on_evaluator_deals(table):
    """engine.play with the evaluator's deal seeds (1_000_000+deal), agent seeds (deal*10+i) and seating."""
    cenv = CEnv(SHAPING)
    turns = trades = 0
    for deal in range(DEALS):
        names = seats_for(table, deal)
        external = [n in ("EGO", "PPO_REF") for n in names]
        kinds = [EXTERNAL if x else BOT_KINDS[n] for x, n in zip(external, names)]
        seeds = [deal * 10 + i for i in range(4)]
        agents = [None if x else registry.make(n, seed=seeds[i]) for i, (x, n) in enumerate(zip(external, names))]
        seed = 1_000_000 + deal
        ref = Reference(engine.Game(None, seed), random.Random(seed * 7919 + 1), agents, SHAPING)
        cenv.start_play(seed, kinds, seeds)
        check_state(cenv, ref.g)
        t, n = lockstep(cenv, ref, np.random.default_rng(deal), slots=deal % 10 == 0)
        turns, trades = turns + t, trades + n
    print(f"\n{LABELS[table]}: {DEALS} deals, {turns:,} turns, {trades:,} trades identical")


@pytest.mark.parametrize("name", SCRIPTED)
def test_all_scripted_table_matches_engine_play(name):
    """Four copies of one bot: C against engine.play() itself, so the reference loop above is not the only witness."""
    cenv = CEnv()
    for seed in range(25):
        res = engine.play([registry.make(name, seed=seed * 10 + i) for i in range(4)], seed=seed)
        cenv.start_play(seed, [BOT_KINDS[name]] * 4, [seed * 10 + i for i in range(4)])
        assert cenv.advance() == -1
        assert cenv.settle().tobytes() == np.array(res.profits, np.float64).tobytes()
        check_state(cenv, res.game)


@pytest.mark.parametrize("fill_removes_quote", [True, False])
def test_rule_variants_with_a_book_that_persists(fill_removes_quote):
    cenv = CEnv(SHAPING, False, fill_removes_quote)
    cfg = engine.Config(cancel_on_trade=False, fill_removes_quote=fill_removes_quote)
    for deal in range(20):
        names = [SCRIPTED[(deal + k) % 6] for k in range(2)] + [None, None]
        kinds = [BOT_KINDS[n] if n else EXTERNAL for n in names]
        seeds = [deal * 10 + i for i in range(4)]
        agents = [registry.make(n, seed=seeds[i]) if n else None for i, n in enumerate(names)]
        ref = Reference(engine.Game(cfg, deal), random.Random(deal * 7919 + 1), agents, SHAPING)
        cenv.start_play(deal, kinds, seeds)
        lockstep(cenv, ref, np.random.default_rng(deal))


def clone_next_game_seed(rng):
    twin = random.Random()
    twin.setstate(rng.getstate())
    return twin.getrandbits(48)


@pytest.mark.parametrize("table", ["T_eval", "T_heldout", "T_probe"])
def test_batched_learner_env_matches_FiggieEnv_across_resets(table):
    names = list(TABLES[table])
    if table == "T_probe":
        names = ["Bayesian", "fb.PotMM", "MarketMaker"]        # its third seat is not one of the six C bots
    n, seed, episodes = 8, 123, 12
    vec = CFiggieVec(n, opponents=names, seed=seed, shaping=SHAPING)
    refs, current = [], []

    def reset(env):
        game_seed = clone_next_game_seed(env.rng)
        env.sample_opps = lambda _rng: (names, [registry.make(a, seed=game_seed * 10 + k) for k, a in enumerate(names)])
        return env.reset()

    for i in range(n):
        refs.append(FiggieEnv(None, seed=seed + i, beta=SHAPING[0], gamma=SHAPING[1], lift_alpha=SHAPING[2],
                              reward_scale=SHAPING[3], flow=True))
        current.append(reset(refs[-1]))
    vec.reset()
    rng = np.random.default_rng(0)
    rewards, done = np.zeros(n, np.float32), np.zeros(n, bool)
    finished = 0
    while finished < n * episodes:
        for i, env in enumerate(refs):
            f, m = current[i]
            assert same_bits(vec.observations[i], f) and np.array_equal(vec.action_masks[i], m)
            assert vec.rewards[i] == rewards[i] and vec.terminals[i] == done[i]
            assert (vec.seats[i], vec.goals[i], vec.decks[i]) == (env.seat, env.g.goal, env.g.deck_id)
        actions = [int(rng.choice(np.flatnonzero(vec.action_masks[i]))) for i in range(n)]
        vec.step(actions)
        for i, env in enumerate(refs):
            f, m, r, d, info = env.step(actions[i])
            rewards[i], done[i] = r, d
            if d:
                finished += 1
                assert vec.profits[i][env.seat] == info["profit"]
                current[i] = reset(env)
            else:
                current[i] = (f, m)


@pytest.mark.parametrize("threads", [1, 4])
def test_batched_self_play_matches_the_reference_rules(threads):
    """All four seats external: every seat's obs, mask, shaped reward, goal label and settlement."""
    n, seed = 6, 77
    vec = CFiggieVec(n, seed=seed, shaping=SHAPING, threads=threads)
    env_rngs = [random.Random(seed + i) for i in range(n)]

    def new_game(r):
        game_seed = r.getrandbits(48)
        r.randrange(4)                                  # FiggieEnv's learner-seat draw
        ref = Reference(engine.Game(None, game_seed), r, [None] * 4, SHAPING)
        turns = ref.turns()
        return ref, turns, next(turns)

    games = [new_game(r) for r in env_rngs]
    rows = [ref.observe(p) for ref, _, p in games]
    vec.reset()
    rng = np.random.default_rng(1)
    finished = 0
    while finished < n * 3:
        for i, (ref, _, p) in enumerate(games):
            f, m, r = rows[i]
            assert same_bits(vec.observations[i], f) and np.array_equal(vec.action_masks[i], m)
            assert vec.rewards[i] == np.float32(r)
            assert (vec.seats[i], vec.goals[i], vec.decks[i]) == (p, ref.g.goal, ref.g.deck_id)
        actions = [int(rng.choice(np.flatnonzero(vec.action_masks[i]))) for i in range(n)]
        over = {}
        for i, (ref, turns, p) in enumerate(games):
            ref.play(p, actions[i])
            p = next(turns, None)
            if p is None:
                over[i] = ref.finals()
                ref, turns, p = new_game(env_rngs[i])
                finished += 1
            games[i] = (ref, turns, p)
            rows[i] = ref.observe(p)
        vec.step(actions)
        for i in range(n):
            assert vec.terminals[i] == (i in over)
            if i in over:
                profits, finals = over[i]
                assert vec.profits[i].tobytes() == np.array(profits, np.float64).tobytes()
                assert vec.final_rewards[i].tobytes() == np.array(finals, np.float32).tobytes()
                assert abs(vec.profits[i].sum()) < 1e-9

"""E3-Kyle training: PPO on self-play tables mixed with Oracle and noise tables.

The network, the PPO step and the optimizer are jax_ppo's own functions. This module changes who sits at the tables.
Only learner seats reach ppo_update: scripted rows are never put in the batch, so they cannot touch the policy,
value or belief loss, the advantage statistics or the gradient. Twice the tables give exactly the self-play arm's
number of learner seats, so batch shape, minibatches and optimizer steps match it too.
"""
import time
from functools import partial

import jax
import jax.numpy as jnp

from figgie import jax_env as fj
from figgie.selfplay import jax_ppo as J, jax_run
from figgie.selfplay.kyle_bots import LEARNER, NOISE, ORACLE, Roster, kyle_roster, scripted_action

FIELDS = ("obs", "mask", "action", "logp", "value", "deck", "goal", "reward")


def init_params(seed, hidden):
    """jax_ppo.init_params without c_torch, whose import loads the C engine and its bots."""
    import torch

    from figgie.rl.policy import ActorCritic

    torch.manual_seed(seed)
    ac, belief = ActorCritic(obs_dim=fj.OBS_DIM, hidden=hidden, arch="gru"), torch.nn.Linear(hidden, jax_run.N_DECKS)
    sd = {**{f"ac.{k}": v for k, v in ac.state_dict().items()},
          **{f"belief.{k}": v for k, v in belief.state_dict().items()}}
    return jax_run.from_torch(sd)


def self_play_roster(envs):
    z = jnp.zeros((envs, fj.NP), jnp.int32)
    return Roster(z, z, jnp.zeros((envs, fj.NP), jnp.float32))


def fixed_carry(first, count, key, hidden):
    """jax_run.init's carry for the deals with reset keys PRNGKey(first), PRNGKey(first + 1), ..."""
    states, obs, mask, seat = jax_run._first_look(
        jax.vmap(fj.reset)(jax.vmap(jax.random.PRNGKey)(jnp.arange(first, first + count))))
    return dict(key=key, states=states, obs=obs, mask=mask, seat=seat, reward=jnp.zeros(count, jnp.float32),
                done=jnp.zeros(count, bool), final_reward=jnp.zeros((count, fj.NP), jnp.float32),
                h=jnp.zeros((count, fj.NP, hidden), jnp.float32))


def swap_goal(carry):
    """The same carry with another hidden deck and goal in every game. Hands, book and observations are untouched."""
    s = carry["states"]
    deck = (s.deck + 3) % jax_run.N_DECKS                       # decks come in threes by common suit
    return dict(carry, states=s._replace(deck=deck, goal=jnp.asarray(fj.DECK_GOAL, s.goal.dtype)[deck]))


def _fill(before, after, suit_traded):
    """[5] int16 (buyer, seller, suit, price, traded) of the trade one turn made; meaningless when traded = 0."""
    suit = jnp.argmax(suit_traded)
    delta = after.hands[:, suit] - before.hands[:, suit]
    buyer, seller = jnp.argmax(delta), jnp.argmin(delta)
    return jnp.stack([buyer, seller, suit, before.cash[buyer] - after.cash[buyer], suit_traded.sum()]).astype(jnp.int16)


def step(w, roster, lift_alpha, c, _):
    """jax_run.step with scripted seats: same network call, same key splits and same learner draws."""
    n = c["seat"].shape[0]
    rows, seat = jnp.arange(n), c["seat"]
    key, k_act, k_order, k_reset = jax.random.split(c["key"], 4)
    h, s = c["h"][rows, seat], c["states"]
    logits, value, _, h_new = jax_run.forward(w, c["obs"], h, c["mask"])
    action = jax.random.categorical(k_act, logits)
    scripted, bot = jax.vmap(scripted_action)(s, seat, c["mask"], jax.random.split(jax.random.fold_in(k_act, 1), n),
                                              *(x[rows, seat] for x in roster))
    action = jnp.where(scripted, bot, action)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], 1)[:, 0]
    ask_who, ask, has_ask = jax.vmap(fj._best, (0, 0, 0, None))(s.asks, s.ask_seq, seat, 1)
    _, bid, has_bid = jax.vmap(fj._best, (0, 0, 0, None))(s.bids, s.bid_seq, seat, -1)
    out = dict(obs=c["obs"], mask=c["mask"], action=action, logp=logp, value=value, seat=seat, deck=s.deck,
               goal=s.goal, reward=c["reward"], legal=c["mask"][rows, action],
               bid=jnp.where(has_bid, bid, 0).astype(jnp.int8), ask=jnp.where(has_ask, ask, 0).astype(jnp.int8),
               ask_who=ask_who.astype(jnp.int8))
    hs = c["h"].at[rows, seat].set(h_new)

    after = jax.vmap(fj.turn, in_axes=(0, 0, 0, None))(s, seat, action, lift_alpha)
    out["traded"] = after.trades_per_suit - s.trades_per_suit
    out["fill"] = jax.vmap(_fill)(s, after, out["traded"])
    fresh = jax.vmap(fj.random_order)(jax.random.split(k_order, n))
    s = after._replace(order=jnp.where((after.pos == 0)[:, None], fresh, after.order))

    def carry_on(s):
        seat = s.order[rows, s.pos]
        s, obs, mask, reward = jax.vmap(fj.observe)(s, seat)
        return s, obs, mask, seat, reward, jnp.zeros((n, 4), jnp.float32), hs, c["dollars"], c["hands"]

    def restart(s):
        dollars = jax.vmap(fj.settle)(s)
        final = jax.vmap(fj.final_reward)(s, dollars).astype(jnp.float32)
        hands = s.hands
        s, obs, mask, seat = jax_run._first_look(jax.vmap(fj.reset)(jax.random.split(k_reset, n)))
        return (s, obs, mask, seat, jnp.zeros(n, jnp.float32), final, jnp.zeros_like(hs),
                dollars.astype(jnp.float32), hands)

    done = s.done
    s, obs, mask, seat, reward, final, hs, dollars, hands = jax.lax.cond(done[0], restart, carry_on, s)
    return dict(key=key, states=s, obs=obs, mask=mask, seat=seat, reward=reward.astype(jnp.float32), done=done,
                final_reward=final, h=hs, dollars=dollars, hands=hands), out


def play(w, carry, roster, lift_alpha):
    """One whole game per table: (next carry, rows [960, envs, ...], end = raw dollars and final hands)."""
    n = carry["seat"].shape[0]
    start = dict(carry, dollars=jnp.full((n, fj.NP), jnp.nan, jnp.float32), hands=jnp.zeros((n, fj.NP, fj.NS), jnp.int32))
    c, data = jax.lax.scan(partial(step, w, roster, lift_alpha), start, None, length=J.GAME_STEPS)
    end = dict(dollars=c.pop("dollars"), hands=c.pop("hands"), done=c["done"])
    return c, data, end


def learner_batch(data, final_reward, role, count):
    """The learner seats' episodes, [240, count, ...]: jax_ppo.seat_sequences without the scripted columns."""
    order = jnp.argsort(data["seat"], axis=0, stable=True)      # [960, envs]: seat 0's 240 turns, seat 1's, ...
    env, seat = jnp.nonzero(role == LEARNER, size=count)
    rows = order[seat * J.SEAT_STEPS + jnp.arange(J.SEAT_STEPS)[:, None], env]
    seq = {k: data[k][rows, env] for k in FIELDS}
    seq["reward"] = jnp.concatenate([seq["reward"][1:], final_reward[env, seat][None]])
    seq["weight"] = jnp.ones(count, jnp.float32)
    seq["seat_ok"] = (data["seat"][rows, env] == seat).all()
    return seq


def high_bid_hits(bid, goal, counted):
    """Per table: (turns the unique highest bid by others is in the goal suit, turns there is one)."""
    top = bid.max(-1)
    clear = counted & (top > 0) & ((bid == top[..., None]).sum(-1) == 1)
    return (clear & (jnp.argmax(bid, -1) == goal)).sum(0), clear.sum(0)


def market_stats(data, end, role):
    n = role.shape[0]
    acting = role[jnp.arange(n), data["seat"]]
    hit, seen = high_bid_hits(data["bid"], data["goal"], acting == LEARNER)
    pool = (role == LEARNER).all(1)
    ratio = lambda a, b: a.sum() / jnp.maximum(b.sum(), 1)      # noqa: E731
    traded = data["traded"]
    out = dict(trades_per_game=traded.sum() / n,
               goal_suit_share=ratio(traded * jax.nn.one_hot(data["goal"], fj.NS), traded),
               high_bid_goal_selfplay=ratio(hit * pool, seen * pool), high_bid_goal_kyle=ratio(hit * ~pool, seen * ~pool),
               settlement_residual=jnp.abs(end["dollars"].sum(1)).max(), illegal=(~data["legal"]).sum())
    for name, r in (("learner", LEARNER), ("oracle", ORACLE), ("noise", NOISE)):
        here = (role == r) & ~pool[:, None]
        out[f"{name}_dollars_kyle"] = ratio(end["dollars"] * here, here)
    return out


def compiled(cfg):
    """The jitted pieces of one update. A smoke test may replace them with ahead-of-time compiled ones."""
    count = 2 * cfg.envs
    return dict(play=jax.jit(partial(play, lift_alpha=cfg.lift_alpha)),
                batch=jax.jit(partial(learner_batch, count=count)), stats=jax.jit(market_stats),
                learn=partial(J.ppo_update, cfg=cfg))


def update(w, opt_state, carry, key, cfg, fns):
    """jax_ppo.update on Kyle tables, with its key order. Returns the same tuple."""
    key, k_seats, k_perm = jax.random.split(key, 3)
    roster = kyle_roster(k_seats, cfg.envs)
    t0 = time.time()
    carry, data, end = jax.block_until_ready(fns["play"](w, carry, roster))
    t1 = time.time()
    market = fns["stats"](data, end, roster.role)
    seq = fns["batch"](data, carry["final_reward"], roster.role)
    del data
    if not bool(seq.pop("seat_ok")) or int((roster.role == LEARNER).sum()) != seq["weight"].shape[0]:
        raise RuntimeError("the learner batch holds a row that is not a learner's")
    extra = dict(reward_per_step=seq["reward"].mean(), pass_rate=(seq["action"] == 0).mean(),
                 logp_min=seq["logp"].min())
    w, opt_state, stats = fns["learn"](w, opt_state, k_perm, seq)
    jax.block_until_ready(w)
    stats.update(market, **extra, collect_s=t1 - t0, learn_s=time.time() - t1)
    return w, opt_state, carry, key, stats

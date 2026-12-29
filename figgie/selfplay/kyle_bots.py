"""Scripted seats for the E3-Kyle tables: a goal-suit Oracle and synthetic noise traders, in pure JAX.

Written from the rules in figgie/jax_env.py alone. No bot of any evaluation pool was read, copied or imported.
All functions act on one game, and callers vmap them. An action the legal mask forbids becomes a pass.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from figgie import jax_env as fj

LEARNER, ORACLE, NOISE = range(3)
BID0, ASK0, LIFT0, HIT0 = 1, 121, 249, 253            # first action index of each kind, by suit (jax_env.decode)

# Marginal value of the goal card after n held: $10 plus the majority-bonus heuristic, averaged over the three decks
# that share a goal. So the Oracle knows the goal and its own hand, not the deck.
GOAL_VALUE = np.stack([fj.VALUE[fj.DECK_GOAL == g].mean(0) for g in range(fj.NS)]).astype(np.float32)
TAKE_EDGE = 2.0                                       # dollars of edge the Oracle needs to lift or hit
QUOTE_CAP = 12                                        # its resting goal bids stay below this: it hides what it knows
NOISE_BASE, NOISE_AGGR = 10, 12                       # favorite-suit limit = base + aggr * range, then +-2 per turn
FAV_PROB, CASH_RESERVE = 0.6, 120                     # cash the noise trader keeps for its favorite suit


class Roster(NamedTuple):
    role: jax.Array                                   # [envs, 4] LEARNER, ORACLE or NOISE
    fav: jax.Array                                    # [envs, 4] favorite suit, used by noise seats
    aggr: jax.Array                                   # [envs, 4] in [0, 1)


def table_mix(envs):
    """(self-play tables, two-learner tables, one-learner tables). Learner seats total 2 * envs."""
    if envs % 8:
        raise ValueError("envs must be a multiple of 8")
    return envs // 4, envs // 4, envs // 2


def kyle_roster(key, envs):
    """Random seats, favorites and aggression. It takes no game state, so it cannot depend on deck, hands or goal."""
    k_seat, k_fav, k_aggr = jax.random.split(key, 3)
    base = np.repeat(np.array([[LEARNER] * 4, [LEARNER, LEARNER, ORACLE, NOISE], [LEARNER, ORACLE, NOISE, NOISE]],
                              np.int32), table_mix(envs), axis=0)
    role = jax.vmap(jax.random.permutation)(jax.random.split(k_seat, envs), jnp.asarray(base))
    return Roster(role, jax.random.randint(k_fav, (envs, fj.NP), 0, fj.NS), jax.random.uniform(k_aggr, (envs, fj.NP)))


def quote(kind0, suit, price):
    """Action index of a bid (BID0) or an ask (ASK0)."""
    return kind0 + suit * fj.MAXP + jnp.clip(price, 1, fj.MAXP) - 1


def _legal(mask, action):
    return jnp.where(mask[action], action, fj.NOOP)


def oracle_action(state, seat, mask, key):
    """Take the best trade worth TAKE_EDGE against the true goal, else quote. The only reader of state.goal."""
    k_side, k_open, k_suit, k_ask = jax.random.split(key, 4)
    goal, suits = state.goal, jnp.arange(fj.NS)
    is_goal, hand = suits == goal, state.hands[seat]
    held = hand[goal]
    value = jnp.asarray(GOAL_VALUE)[goal]
    v_buy, v_sell = value[held], value[jnp.maximum(held - 1, 0)]
    _, ask, has_ask = fj._best(state.asks, state.ask_seq, seat, 1)
    _, bid, has_bid = fj._best(state.bids, state.bid_seq, seat, -1)
    lift = jnp.where(is_goal & has_ask & mask[LIFT0 + suits], v_buy - ask, -jnp.inf)
    hit = jnp.where(has_bid & mask[HIT0 + suits], bid - jnp.where(is_goal, v_sell, 0.0), -jnp.inf)
    edge = jnp.concatenate([lift, hit])
    best = jnp.argmax(edge)

    # resting goal bid: one better than the best other bid, up to the cap, and left alone while it leads
    cap = jnp.minimum(jnp.floor(v_buy).astype(jnp.int32) - 2, QUOTE_CAP)
    other, own = jnp.where(has_bid, bid, 0)[goal], state.bids[seat, goal]
    price = jnp.minimum(jnp.maximum(other + 1, jax.random.randint(k_open, (), 4, 9)), cap)
    bid_action = jnp.where((own > other) | (other >= cap), fj.NOOP, quote(BID0, goal, price))
    # resting ask in a random held suit that is not the goal: those cards settle at zero
    sellable = ~is_goal & (hand > 0)
    s = jnp.argmax(jnp.where(sellable, jax.random.uniform(k_suit, (fj.NS,)), -1.0))
    ask_price = jnp.maximum(jnp.where(has_ask[s], ask[s] - 1, jax.random.randint(k_ask, (), 6, 13)), 2)
    leads = (state.asks[seat, s] > 0) & (~has_ask[s] | (state.asks[seat, s] < ask[s]))
    ask_action = jnp.where(sellable.any() & ~leads, quote(ASK0, s, ask_price), fj.NOOP)

    rest = jnp.where(jax.random.bernoulli(k_side), bid_action, ask_action)
    return _legal(mask, jnp.where(edge[best] >= TAKE_EDGE, LIFT0 + best, rest))      # HIT0 = LIFT0 + 4


def noise_action(state, seat, mask, key, fav_suit, aggr):
    """Chase one random suit with lifts and a persistent bid, else quote one side of a random suit around a random
    price. It reads the book, its cash and the mask, never the goal or the deck."""
    k_fav, k_limit, k_open, k_suit, k_mid, k_half, k_side = jax.random.split(key, 7)
    _, ask, has_ask = fj._best(state.asks, state.ask_seq, seat, 1)
    _, bid, has_bid = fj._best(state.bids, state.bid_seq, seat, -1)
    f = fav_suit
    limit = NOISE_BASE + jnp.round(NOISE_AGGR * aggr).astype(jnp.int32) + jax.random.randint(k_limit, (), -2, 3)
    other, own = jnp.where(has_bid[f], bid[f], 0), state.bids[seat, f]
    price = jnp.minimum(jnp.maximum(other + 1, limit - jax.random.randint(k_open, (), 0, 4)), limit)
    chase = jnp.where((own > other) | (other >= limit), fj.NOOP, quote(BID0, f, price))
    chase = jnp.where(has_ask[f] & (ask[f] <= limit), LIFT0 + f, chase)

    q = jax.random.randint(k_suit, (), 0, fj.NS)
    mid, half = jax.random.randint(k_mid, (), 4, 11), jax.random.randint(k_half, (), 1, 4)
    ask_price = jnp.where(q == f, jnp.maximum(mid + half, limit + 1), mid + half)    # never dumps its favorite
    buy = jnp.where(state.cash[seat] > CASH_RESERVE, quote(BID0, q, mid - half), fj.NOOP)
    two_sided = jnp.where(jax.random.bernoulli(k_side), buy, quote(ASK0, q, ask_price))
    return _legal(mask, jnp.where(jax.random.bernoulli(k_fav, FAV_PROB), chase, two_sided))


def scripted_action(state, seat, mask, key, role, fav, aggr):
    """(is scripted, action) for the seat to act."""
    k_oracle, k_noise = jax.random.split(key)
    action = jnp.where(role == ORACLE, oracle_action(state, seat, mask, k_oracle),
                       noise_action(state, seat, mask, k_noise, fav, aggr))
    return role != LEARNER, action

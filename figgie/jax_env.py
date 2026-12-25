"""Figgie 4-seat self-play in pure JAX: the same rules, observation, mask and shaped reward as figgie/c_engine.

Default rules only (cancel_on_trade=True). Functions act on one game; callers vmap them. All games last exactly
240 ticks of 4 turns, so a batch that starts together finishes together.
"""
from itertools import permutations
from math import comb
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

NP = NS = 4
MAXP, TICKS, N_ACTIONS, OBS_DIM, NCOUNT = 30, 240, 257, 85, 13
POT, START_CASH, CARD_VALUE = 200, 350, 10
NOOP, BID, ASK, CANCEL_BID, CANCEL_ASK, LIFT, HIT = range(7)


def _tables():
    partner = (1, 0, 3, 2)
    decks, goal = [], []
    for c in range(NS):
        for e in range(NS):
            if c != e:
                decks.append([12 if s == c else 8 if s == e else 10 for s in range(NS)])
                goal.append(partner[c])
    keys = np.indices((NCOUNT,) * NS).reshape(NS, -1).T          # row k = the four counts of key k
    comb_t = np.array([[comb(n, k) for k in range(NCOUNT)] for n in range(NCOUNT)], np.float64)
    d = np.array(decks)
    like = np.prod(comb_t[d[None], keys[:, None]], axis=2)       # [keys, 12]; 0 when a count exceeds the deck
    tot = like.sum(1, keepdims=True)
    post = np.where(tot > 0, like / np.where(tot > 0, tot, 1), 1 / 12)
    post = np.vstack([post, np.full((1, 12), 1 / 12)])           # last row: counts out of range

    def worth(size, jn):
        x, bonus = size // 2 + 1, POT - CARD_VALUE * size
        return CARD_VALUE + (bonus * (1 - 2.0) / (1 - 2.0 ** x) * 2.0 ** jn if jn < x else 0.0)

    value = np.array([[worth(decks[i][goal[i]], jn) for jn in range(41)] for i in range(12)])
    cum = np.concatenate([np.zeros((12, 1)), np.cumsum(value, 1)], 1)     # cum[i, n] = sum of value[i, :n]
    return d, np.array(goal), post, value, cum


DECKS, DECK_GOAL, POST, VALUE, CUM = _tables()
IS_GOAL = np.eye(NS, dtype=np.float32)[DECK_GOAL]                            # [12, 4]
PERMS = np.array(list(permutations(range(NP))), np.int32)


class State(NamedTuple):
    deck: jax.Array
    goal: jax.Array
    tick: jax.Array
    pos: jax.Array
    order: jax.Array            # [4] acting order of this tick
    seq: jax.Array
    done: jax.Array
    hands: jax.Array            # [player, suit]
    hands0: jax.Array
    cash: jax.Array
    bids: jax.Array             # [player, suit], 0 = none
    asks: jax.Array
    bid_seq: jax.Array
    ask_seq: jax.Array
    last_price: jax.Array
    trades_per_suit: jax.Array
    known: jax.Array            # card-counting lower bound per player
    flow_net: jax.Array         # [viewer, trader, suit]
    flow_px: jax.Array          # [viewer, suit]
    flow_cnt: jax.Array
    seen: jax.Array             # [seat] has observed this game
    phi: jax.Array
    bonus: jax.Array


def deal(deck, pile_suits, order):
    """A new game: pile_suits is the shuffled 40-card pile, dealt ten in a row to each seat (as the Python engine)."""
    hands = jnp.zeros((NP, NS), jnp.int32).at[jnp.arange(40) // 10, pile_suits].add(1)
    z, z4 = jnp.zeros((), jnp.int32), jnp.zeros(NS, jnp.int32)
    z44 = jnp.zeros((NP, NS), jnp.int32)
    f4 = jnp.zeros(NP, jnp.float32)
    return State(deck=deck, goal=jnp.asarray(DECK_GOAL)[deck], tick=z, pos=z, order=order, seq=z,
                 done=jnp.zeros((), bool), hands=hands, hands0=hands,
                 cash=jnp.full(NP, START_CASH - POT // NP, jnp.int32), bids=z44, asks=z44, bid_seq=z44, ask_seq=z44,
                 last_price=z4, trades_per_suit=z4, known=z44, flow_net=jnp.zeros((NP, NP, NS), jnp.int32),
                 flow_px=z44, flow_cnt=z44, seen=jnp.zeros(NP, bool), phi=f4, bonus=f4)


def random_order(key):
    return jnp.asarray(PERMS)[jax.random.randint(key, (), 0, len(PERMS))]


def reset(key):
    kd, kp, ko = jax.random.split(key, 3)
    deck = jax.random.randint(kd, (), 0, 12)
    sizes = jnp.asarray(DECKS)[deck]
    pile = jnp.searchsorted(jnp.cumsum(sizes), jnp.arange(40), side="right")
    return deal(deck, jax.random.permutation(kp, pile), random_order(ko))


def _best(prices, seqs, me, sign):
    """Per suit, over players other than me: (player, price, exists). sign -1: highest bid, +1: lowest ask."""
    valid = (prices > 0) & (jnp.arange(NP)[:, None] != me)
    key = jnp.where(valid, sign * prices * (1 << 20) + seqs, jnp.iinfo(jnp.int32).max)
    who = jnp.argmin(key, axis=0)
    return who, prices[who, jnp.arange(NS)], valid.any(axis=0)


def apply(s: State, p, kind, suit, price):
    """One primitive by player p. Returns (state, traded, buyer, trade price)."""
    aq, ap, a_ok = _best(s.asks, s.ask_seq, p, 1)
    bq, bp, b_ok = _best(s.bids, s.bid_seq, p, -1)
    aq, ap, a_ok, bq, bp, b_ok = aq[suit], ap[suit], a_ok[suit], bq[suit], bp[suit], b_ok[suit]
    cash, held = s.cash[p], s.hands[p, suit]
    in_range = (price >= 1) & (price <= MAXP)
    can_bid = (kind == BID) & in_range & (cash >= price) & ~((s.asks[p, suit] > 0) & (s.asks[p, suit] <= price))
    can_ask = (kind == ASK) & in_range & (held >= 1) & ~((s.bids[p, suit] > 0) & (s.bids[p, suit] >= price))
    buy = ((kind == LIFT) & a_ok & (cash >= ap)) | (can_bid & a_ok & (ap <= price))
    sell = ((kind == HIT) & b_ok & (held >= 1)) | (can_ask & b_ok & (bp >= price))
    traded = buy | sell
    buyer = jnp.where(buy, p, bq)
    seller = jnp.where(buy, aq, p)
    px = jnp.where(buy, ap, bp)

    rest_bid = can_bid & ~buy
    rest_ask = can_ask & ~sell
    seq = s.seq + (rest_bid | rest_ask)
    bids = s.bids.at[p, suit].set(jnp.where(rest_bid, price, jnp.where(kind == CANCEL_BID, 0, s.bids[p, suit])))
    asks = s.asks.at[p, suit].set(jnp.where(rest_ask, price, jnp.where(kind == CANCEL_ASK, 0, s.asks[p, suit])))
    bid_seq = s.bid_seq.at[p, suit].set(jnp.where(rest_bid, seq, s.bid_seq[p, suit]))
    ask_seq = s.ask_seq.at[p, suit].set(jnp.where(rest_ask, seq, s.ask_seq[p, suit]))

    t = traded.astype(jnp.int32)
    hands = s.hands.at[buyer, suit].add(t).at[seller, suit].add(-t)
    known = s.known.at[seller, suit].set(
        jnp.where(traded, jnp.maximum(s.known[seller, suit], 1) - 1, s.known[seller, suit]))
    known = known.at[buyer, suit].add(t)
    s = s._replace(
        seq=seq, bid_seq=bid_seq, ask_seq=ask_seq, hands=hands, known=known,
        bids=jnp.where(traded, 0, bids), asks=jnp.where(traded, 0, asks),
        cash=s.cash.at[buyer].add(-t * px).at[seller].add(t * px),
        last_price=s.last_price.at[suit].set(jnp.where(traded, px, s.last_price[suit])),
        trades_per_suit=s.trades_per_suit.at[suit].add(t),
        flow_net=s.flow_net.at[:, buyer, suit].add(t).at[:, seller, suit].add(-t),
        flow_px=s.flow_px.at[:, suit].add(t * px), flow_cnt=s.flow_cnt.at[:, suit].add(t))
    return s, traded, buyer, px


def decode(a):
    """Action index -> (kind, suit, price)."""
    quote = (a >= 1) & (a <= 240)
    other = a > 240
    kind = jnp.where(a <= 0, NOOP, jnp.where(a <= 120, BID, jnp.where(
        a <= 240, ASK, jnp.asarray(np.array([CANCEL_BID, CANCEL_ASK, LIFT, HIT]))[jnp.clip((a - 241) // 4, 0, 3)])))
    suit = jnp.where(quote, ((a - 1) // MAXP) % NS, jnp.where(other, (a - 241) % NS, 0))
    price = jnp.where(quote, (a - 1) % MAXP + 1, 0)
    return kind, suit, price


def _posterior(counts):
    ok = jnp.all((counts >= 0) & (counts < NCOUNT))
    k = ((counts[0] * NCOUNT + counts[1]) * NCOUNT + counts[2]) * NCOUNT + counts[3]
    return jnp.asarray(POST, jnp.float32)[jnp.where(ok, k, NCOUNT ** 4)]


def card_counts(s: State, p):
    return s.hands[p] + s.known.sum(0) - s.known[p]


def turn(s: State, p, action, lift_alpha=0.0):
    """Player p's whole turn, and the clock. The caller supplies p and sets `order` when a new tick starts."""
    kind, suit, price = decode(action)
    held = s.hands[p, suit]
    counts = card_counts(s, p)           # nothing has traded since p last observed this tick
    s, traded, buyer, px = apply(s, p, kind, suit, price)
    edge = (_posterior(counts) * jnp.asarray(IS_GOAL)[:, suit] * jnp.asarray(VALUE, jnp.float32)[:, held]).sum()
    lifted = traded & (buyer == p) & ((kind == LIFT) | (kind == BID))
    bonus = jnp.where(lifted, lift_alpha * jnp.maximum(edge - px, 0.0), 0.0)
    pos = (s.pos + 1) % NP
    last = pos == 0
    done = last & (s.tick + 1 >= TICKS)
    return s._replace(bonus=s.bonus.at[p].set(bonus), pos=pos, done=done, tick=s.tick + (last & ~done))


def legal_mask(s: State, p):
    cash, own_ask, own_bid, held = s.cash[p], s.asks[p], s.bids[p], s.hands[p]
    prices = jnp.arange(1, MAXP + 1)
    hi = jnp.minimum(cash, MAXP)
    hi = jnp.where(own_ask > 0, jnp.minimum(own_ask - 1, hi), hi)
    can_bid = prices[None] <= hi[:, None]
    can_ask = (held[:, None] > 0) & (prices[None] > own_bid[:, None])
    _, ap, a_ok = _best(s.asks, s.ask_seq, p, 1)
    _, _, b_ok = _best(s.bids, s.bid_seq, p, -1)
    return jnp.concatenate([jnp.ones(1, bool), can_bid.reshape(-1), can_ask.reshape(-1), own_bid > 0, own_ask > 0,
                            a_ok & (ap <= cash), b_ok & (held > 0)])


def observe(s: State, p, beta=0.5, gamma=0.995, reward_scale=0.1):
    """Seat p looks: (state, obs[85], mask[257], reward for p's previous action)."""
    hands = s.hands[p]
    counts = card_counts(s, p)
    m = _posterior(counts)
    is_goal = jnp.asarray(IS_GOAL)
    value = jnp.asarray(VALUE, jnp.float32)
    gp = m @ is_goal                                                               # [4]
    w = m[:, None] * is_goal                                                       # [12, 4]
    buy = (w * value[:, hands]).sum(0)
    sell = jnp.where(hands > 0, (w * value[:, jnp.maximum(hands - 1, 0)]).sum(0), 0.0)
    _, ap, a_ok = _best(s.asks, s.ask_seq, p, 1)
    lift = jnp.where(a_ok, jnp.maximum(buy - ap, 0.0), 0.0)
    rel = (p + jnp.arange(NP)) % NP
    cnt = s.flow_cnt[p]
    obs = jnp.concatenate([
        hands / 10.0, s.hands0[p] / 10.0, s.cash[rel] / 350.0, s.bids[rel].reshape(-1) / 30.0,
        s.asks[rel].reshape(-1) / 30.0, (s.tick / TICKS)[None], gp, buy / 30.0, sell / 30.0, s.last_price / 30.0,
        s.trades_per_suit / 10.0, lift / 10.0, s.flow_net[p][rel[1:]].reshape(-1) / 3.0,
        jnp.where(cnt > 0, s.flow_px[p] / jnp.maximum(cnt, 1), 0.0) / 30.0]).astype(jnp.float32)
    # potential: cash + the value of every held card under the current posterior
    cum = jnp.asarray(CUM, jnp.float32)[jnp.arange(12), hands[jnp.asarray(DECK_GOAL)]]
    phi = s.cash[p] + (m * cum).sum() - START_CASH
    reward = jnp.where(s.seen[p], (beta * (gamma * phi - s.phi[p]) + s.bonus[p]) * reward_scale, 0.0)
    s = s._replace(flow_net=s.flow_net.at[p].set(0), flow_px=s.flow_px.at[p].set(0),
                   flow_cnt=s.flow_cnt.at[p].set(0), seen=s.seen.at[p].set(True), phi=s.phi.at[p].set(phi))
    return s, obs, legal_mask(s, p), reward


def settle(s: State):
    """$ profit of the four seats."""
    held = s.hands[:, s.goal]
    top = held == held.max()
    bonus = POT - CARD_VALUE * jnp.asarray(DECKS)[s.deck, s.goal]
    return s.cash + CARD_VALUE * held + jnp.where(top, bonus / top.sum(), 0.0) - START_CASH


def final_reward(s: State, profit, beta=0.5, reward_scale=0.1):
    return (profit - beta * s.phi + s.bonus) * reward_scale

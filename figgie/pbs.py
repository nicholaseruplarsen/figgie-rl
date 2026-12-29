"""Factored opponent-hand belief (a compact public belief state, PBS): targets, valuation and loss as pure functions.

Each function takes the array namespace first (xp = numpy, torch or jax.numpy), so both stacks share one definition.
Leading batch dimensions are free. Opponents are seat-relative: opponent k is seat (me + 1 + k) % 4, the order the
observation uses.

A belief travels as one flat vector, RAW_DIM = 20:
  raw[..., 0:4]    goal-suit logits
  raw[..., 4:16]   opponent card counts / 10, [3 opponents x 4 suits] row by row
  raw[..., 16:20]  logits of "some opponent holds at least as many of this suit as I do"

The targets need the hidden hands. They are training labels only: nothing here that a policy calls at play time
(head_output, summary, valuation_slots) accepts them.
"""
from typing import NamedTuple

N_OPP, NS, DECK, HAND = 3, 4, 40, 10
RAW_DIM = SUMMARY_DIM = 20
SLOT_DIM = 16
POT, CARD_VALUE = 200, 10
SURE_MAJORITY = 6            # goal suits have 8 or 10 cards, so 6 always wins the bonus outright
# columns of the 85-d observation
HANDS, ASKS, GOAL_PRIOR = slice(0, 4), slice(32, 44), slice(45, 49)


class PBSLossConfig(NamedTuple):
    """pbs_loss_coef * (CE(goal) + opp_count_weight * Huber(counts) + threat_weight * BCE(threat))."""
    pbs_loss_coef: float = 0.5
    opp_count_weight: float = 1.0
    threat_weight: float = 1.0


# ---- targets (privileged)

def relative_opponents(xp, hands, seat):
    """hands [..., 4 seats, 4 suits], seat [...] (int64 in torch) -> the opponents' counts [..., 3, 4]."""
    idx = xp.stack([(seat + k) % 4 for k in range(1, 4)], -1)
    take = getattr(xp, "take_along_dim", None) or xp.take_along_axis
    return take(hands, xp.stack([idx] * NS, -1), -2)


def own_hand(xp, hands, seat):
    take = getattr(xp, "take_along_dim", None) or xp.take_along_axis
    return take(hands, xp.stack([seat[..., None]] * NS, -1), -2)[..., 0, :]


def threat(xp, own, opp, majority=None):
    """Per suit, 1.0 where the largest opponent holding is >= my own (I would lose or split the bonus).
    With majority=5 the bar is five cards instead of my own count."""
    return (xp.amax(opp, -2) >= (own if majority is None else majority)) * 1.0


def targets(xp, hands, seat, goal, majority=None):
    """The ground truth for the seat that is looking, at the moment it looks."""
    opp = relative_opponents(xp, hands, seat)
    return dict(p_goal=one_hot(xp, goal), opp_counts=opp / float(HAND),
                opp_max_threat=threat(xp, own_hand(xp, hands, seat), opp, majority))


def one_hot(xp, goal):
    return xp.stack([(goal == s) * 1.0 for s in range(NS)], -1)


# ---- belief vector

def softmax(xp, x):
    e = xp.exp(x - xp.amax(x, -1)[..., None])
    return e / e.sum(-1)[..., None]


def log_softmax(xp, x):
    x = x - xp.amax(x, -1)[..., None]
    return x - xp.log(xp.exp(x).sum(-1))[..., None]


def sigmoid(xp, x):
    return 1.0 / (1.0 + xp.exp(-xp.clip(x, -30.0, 30.0)))


def split(raw):
    """raw [..., 20] -> (goal logits [..., 4], opponent counts / 10 [..., 3, 4], threat logits [..., 4])."""
    return raw[..., :4], raw[..., 4:16].reshape(raw.shape[:-1] + (N_OPP, NS)), raw[..., 16:]


def head_output(xp, x, obs):
    """Linear head output x [..., 20] -> the belief vector.

    Goal logits are a residual on the exact card-counting posterior, which the observation already carries. Counts are
    a softmax split of the 40 - |own hand| cards the opponents hold, so they are nonnegative and sum to the right total.
    """
    prior = xp.log(xp.clip(obs[..., GOAL_PRIOR], 1e-6, 1.0))
    held_by_opp = DECK / float(HAND) - obs[..., HANDS].sum(-1)
    return xp.concatenate([x[..., :4] + prior, softmax(xp, x[..., 4:16]) * held_by_opp[..., None], x[..., 16:]], -1)


def summary(xp, raw):
    """The 20 numbers a policy conditions on: [goal probabilities, opponent counts / 10, threat probabilities]."""
    return xp.concatenate([softmax(xp, raw[..., :4]), raw[..., 4:16], sigmoid(xp, raw[..., 16:])], -1)


# ---- valuation

def opp_max_tail(xp, k, own, opp_counts, threat_logit, tau):
    """P(largest opponent holding >= k), logistic in k with scale tau (cards). Its position averages two estimates of
    the logit at k = own: the threat head's, and the one implied by the largest predicted count."""
    at_own = 0.5 * (threat_logit + (xp.amax(opp_counts, -2) - own + 0.5) / tau)
    return sigmoid(xp, at_own + (own - k) / tau)


def pot_share(xp, k, own, opp_counts, threat_logit, tau):
    """Expected share of the majority bonus when holding k: P(win) + P(tie) / 2. Zero cards never share, and
    SURE_MAJORITY cards always win."""
    share = 1.0 - 0.5 * (opp_max_tail(xp, k, own, opp_counts, threat_logit, tau)
                         + opp_max_tail(xp, k + 1, own, opp_counts, threat_logit, tau))
    share = xp.where(k >= SURE_MAJORITY, xp.ones_like(share), share)
    return xp.where(k <= 0, xp.zeros_like(share), share)


def marginal_values(xp, own, p_goal, opp_counts, threat_logit, tau):
    """($ value of one more card, $ value of the last card held), each [..., 4]. own and opp_counts are in cards.

    p_goal * (10 + bonus * change in pot share). The bonus is 200 - 10 * suit size, i.e. $100 to $120, with the size
    read off own + predicted opponent cards and kept in the 8..10 a goal suit can have."""
    bonus = POT - CARD_VALUE * xp.clip(own + opp_counts.sum(-2), 8.0, 10.0)
    below, here, above = (pot_share(xp, own + d, own, opp_counts, threat_logit, tau) for d in (-1, 0, 1))
    buy = p_goal * (CARD_VALUE + bonus * (above - here))
    sell = p_goal * (CARD_VALUE + bonus * (here - below))
    return buy, xp.where(own > 0, sell, xp.zeros_like(sell))


def valuation_slots(xp, obs, raw, tau):
    """The 16 valuation slots, same layout and scale as obs[45:57] + obs[65:69], priced with the predicted opponent
    hands: [goal probability, buy value / 30, sell value / 30, max(0, buy value - best ask) / 10]."""
    goal_logits, counts, threat_logit = split(raw)
    p_goal, own = softmax(xp, goal_logits), xp.round(obs[..., HANDS] * HAND)
    buy, sell = marginal_values(xp, own, p_goal, counts * HAND, threat_logit, tau)
    asks = obs[..., ASKS].reshape(obs.shape[:-1] + (N_OPP, NS)) * 30.0
    ask = xp.amin(xp.where(asks > 0, asks, xp.full_like(asks, 1e6)), -2)          # 1e6: nobody is asking
    return xp.concatenate([p_goal, buy / 30.0, sell / 30.0, xp.clip(buy - ask, 0.0, 1e6) / 10.0], -1)


# ---- loss

def losses(xp, raw, target, cfg=PBSLossConfig(), weight=None):
    """Composite auxiliary loss. Returns (pbs_loss_coef * total, the three unweighted parts).

    raw [..., 20], target from targets(), weight [...] optional per-row weights (0 drops a row). The Huber error is in
    cards with its corner at one card; it is averaged over the 12 cells, the BCE over the 4 suits."""
    goal_logits, counts, z = split(raw)

    def mean(x):
        return x.mean() if weight is None else (x * weight).sum() / xp.clip(weight.sum(), 1e-8, None)

    e = xp.abs(counts - target["opp_counts"]) * HAND
    parts = dict(
        goal_ce=mean(-(target["p_goal"] * log_softmax(xp, goal_logits)).sum(-1)),
        count_huber=mean(xp.where(e <= 1.0, 0.5 * e * e, e - 0.5).mean(-1).mean(-1)),
        threat_bce=mean((xp.logaddexp(z, xp.zeros_like(z)) - z * target["opp_max_threat"]).mean(-1)))
    total = parts["goal_ce"] + cfg.opp_count_weight * parts["count_huber"] + cfg.threat_weight * parts["threat_bce"]
    return cfg.pbs_loss_coef * total, parts

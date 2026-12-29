"""Single-learner Figgie environment on the shared engine.

The learner occupies one random seat; the other seats are filled by an
opponent sampler. One env step = one learner turn (one tick). Reward:
  r_t = beta * (gamma * phi(s_{t+1}) - phi(s_t)) + lift bonus      (non-terminal)
  r_T = profit + beta * (0 - phi(s_T)) + lift bonus                  (terminal)
all multiplied by reward_scale (GUESS: 0.1; the report does not give one).
"""
from __future__ import annotations

import random

from ..actions import decode, legal_mask
from ..belief import eb
from ..engine import BID, LIFT, Config, Game, Obs
from .features import make_featurizer


class RemoteOpp:
    """A pool opponent whose network runs in the learner (batched across envs, T-5894).

    The worker keeps only its featurizer. Each turn the env yields (seat, member, fresh, x, mask) and gets back
    an action index, so no per-episode net is built and no batch-1 forward runs in the worker."""

    name = "PPO"

    def __init__(self, member, flow):
        self.member, self.flow = member, flow

    def reset(self, obs):
        self.feat = make_featurizer(self.flow)(obs)
        self.fresh = True


class FiggieEnv:
    def __init__(self, opp_sampler, seed=0, beta=0.5, gamma=0.995, lift_alpha=0.0, reward_scale=0.1, cfg=None,
                 flow=False):
        self.Feat = make_featurizer(flow)
        self.sample_opps = opp_sampler
        self.rng = random.Random(seed)
        self.beta, self.gamma, self.lift_alpha, self.scale = beta, gamma, lift_alpha, reward_scale
        self.cfg = cfg or Config()

    def reset(self, *, deal_seed=None, seat=None):
        """Optionally pin the deal and learner seat for paired benchmarks."""
        self.g = Game(self.cfg, self.rng.getrandbits(48) if deal_seed is None else deal_seed)
        self.seat = self.rng.randrange(self.g.n) if seat is None else seat
        if not 0 <= self.seat < self.g.n:
            raise ValueError("invalid learner seat")
        self.opp_ids, opps = self.sample_opps(self.rng)
        self.agents = {}
        k = 0
        for p in range(self.g.n):
            if p != self.seat:
                self.agents[p] = opps[k]
                k += 1
        self.obs = {p: Obs(self.g, p) for p in range(self.g.n)}
        for p, a in self.agents.items():
            a.reset(self.obs[p])
        self.me = self.obs[self.seat]
        self.feat = self.Feat(self.me)
        self.lifts = 0
        self.gen = self._run()
        self.pending = next(self.gen)
        return self.pending if self.pending is not None else self._observe()

    def _observe(self):
        f = self.feat(self.me)
        self.phi = self.feat.potential(self.me)
        return f, legal_mask(self.me)

    def _run(self):
        g = self.g
        order = list(range(g.n))
        for t in range(g.cfg.ticks):
            g.tick = t
            self.rng.shuffle(order)
            for p in order:
                if p == self.seat:
                    act = yield
                    self._apply_learner(act)
                elif isinstance(self.agents[p], RemoteOpp):
                    ag, o = self.agents[p], self.obs[p]
                    a_idx = yield (p, ag.member, ag.fresh, ag.feat(o), legal_mask(o))
                    ag.fresh = False
                    acts = decode(a_idx)
                    if acts:
                        for a in ((acts,) if isinstance(acts, tuple) else acts):
                            g.apply(p, a[0], a[1] if len(a) > 1 else 0, a[2] if len(a) > 2 else 0)
                else:
                    acts = self.agents[p].act(self.obs[p])
                    if acts:
                        for a in ((acts,) if isinstance(acts, tuple) else acts):
                            g.apply(p, a[0], a[1] if len(a) > 1 else 0, a[2] if len(a) > 2 else 0)

    def _apply_learner(self, act):
        g, s = self.g, act[1] if len(act) > 1 else 0
        jn = g.hands[self.seat][s]
        n0 = len(g.trades)
        g.apply(self.seat, act[0], s, act[2] if len(act) > 2 else 0)
        self.bonus = 0.0
        if len(g.trades) > n0 and g.trades[-1].buyer == self.seat and act[0] in (LIFT, BID):
            self.lifts += 1
            if self.lift_alpha:
                lv = self.feat.lift_value(s, jn) if hasattr(self.feat, "lift_value") else eb(self.feat.counts, s, jn)
                self.bonus = self.lift_alpha * max(0.0, lv - g.trades[-1].price)

    # ---- split stepping (remote opponents): each call returns an opponent request tuple or the learner result
    def step_begin(self, a: int):
        self._phi0 = self.phi
        return self._advance(decode(a))

    def opp_reply(self, a_idx: int):
        return self._advance(a_idx)

    def _advance(self, val):
        phi0 = self._phi0
        try:
            req = self.gen.send(val)
            if req is not None:
                return ("opp", req)
            f, m = self._observe()
            r = self.beta * (self.gamma * self.phi - phi0) + self.bonus
            return ("me", (f, m, r * self.scale, False, None))
        except StopIteration:
            return ("me", self._final(phi0))

    def reset_begin(self):
        """Like reset, but may first return opponent requests (seats before the learner in tick 0)."""
        f = self.reset()
        return ("opp", f) if self.pending is not None else ("me", f)

    def reset_reply(self, a_idx: int):
        req = self.gen.send(a_idx)
        self.pending = req
        return ("opp", req) if req is not None else ("me", self._observe())

    def _final(self, phi0):
        profits = self.g.settle()
        me = self.seat
        r = profits[me] - self.beta * phi0 + self.bonus
        info = dict(profit=profits[me], win=profits[me] == max(profits), lifts=self.lifts,
                    opp_ids=self.opp_ids, opp_profits=[profits[p] for p in self.agents])
        return None, None, r * self.scale, True, info

    def step(self, a: int):
        phi0 = self.phi
        try:
            self.gen.send(decode(a))
            f, m = self._observe()
            r = self.beta * (self.gamma * self.phi - phi0) + self.bonus
            return f, m, r * self.scale, False, None
        except StopIteration:
            profits = self.g.settle()
            me = self.seat
            r = profits[me] - self.beta * phi0 + self.bonus
            info = dict(profit=profits[me], win=profits[me] == max(profits), lifts=self.lifts,
                        opp_ids=self.opp_ids, opp_profits=[profits[p] for p in self.agents])
            return None, None, r * self.scale, True, info

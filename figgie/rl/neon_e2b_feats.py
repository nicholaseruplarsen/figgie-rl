"""Neon-E2b featurizers & belief-aligned shaping for controlled live RL training ablations.

Isolates three mechanisms cleanly during live PPO training from identical BC init:
  - H3 (Valuation-slot interface):
      `raw_exog:<enc>`   -> 85 + 128 = 213 dims (appends exogenous encoder hidden state h_t,
                            keeps stale CardCounter valuation slots & CardCounter shaping phi_cc).
      `slot_exog:<enc>`  -> 85 dims (replaces the 16 valuation slots f[45:49], f[49:53],
                            f[53:57], f[65:69] using exogenous encoder posterior p_t,
                            keeps standard CardCounter shaping phi_cc & lift bonus).
  - H5 (Potential-shaping belief alignment):
      `slot_shaped:<enc>` -> identical 85-dim observation to `slot_exog:<enc>`, PLUS aligns
                            both potential phi(p_t) and lift_alpha bonus to p_t.
"""
from __future__ import annotations

import hashlib
import itertools

import numpy as np
import torch

from ..belief import eb, eb_from_posterior, goal_posterior
from .features import ENC_H, FLOW_DIM, FlowFeaturizer
from .neon_belief import FEATURE_MASKS, load_flow_encoder


class _ExogBaseFeaturizer(FlowFeaturizer):
    """Shared causal exogenous flow GRU state updater matching FlowGRUProvider exactly."""

    def __init__(self, obs, r: float = 2.0, path: str | None = None):
        super().__init__(obs, r)
        assert path is not None, "encoder path required"
        (
            self.gru,
            self.head,
            self.mu,
            self.sd,
            self.mask_kind,
            self.residual,
            self.residual_base,
        ) = load_flow_encoder(path)
        self.mask = FEATURE_MASKS.get(self.mask_kind)
        self.h = torch.zeros(1, 1, self.gru.hidden_size)
        p_h = np.clip(np.array(goal_posterior(tuple(obs.initial_hand)), dtype=np.float32), 1e-6, 1.0)
        self._log_p_hand = torch.from_numpy(np.log(p_h))
        self.cur_p: tuple[float, float, float, float] = tuple(float(v) for v in p_h)

    def _step_encoder(self, x85: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        x_in = x85 * self.mask if self.mask is not None else x85
        xn = (x_in - self.mu) / self.sd
        with torch.no_grad():
            out, self.h = self.gru(torch.from_numpy(xn).float().view(1, 1, -1), self.h)
            logits = self.head(out[0, 0])
            if self.residual:
                if self.residual_base == "hand":
                    logits = logits + self._log_p_hand
                else:
                    p_cc = np.clip(np.array(goal_posterior(self.counts), dtype=np.float32), 1e-6, 1.0)
                    logits = logits + torch.from_numpy(np.log(p_cc))
            probs = torch.softmax(logits, dim=-1).numpy()
            h_vec = self.h.view(-1).numpy().astype(np.float32)
        p_t = (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))
        self.cur_p = p_t
        return h_vec, p_t


class RawExogFeaturizer(_ExogBaseFeaturizer):
    """H3 control: appends exogenous encoder hidden state (128-d) to 85-d flow obs -> 213-d.
    Valuation slots (f[45:57], f[65:69]) and potential shaping remain standard CardCounter."""

    def __call__(self, obs) -> np.ndarray:
        x85 = super().__call__(obs)
        h_vec, _ = self._step_encoder(x85)
        return np.concatenate([x85, h_vec]).astype(np.float32)


class SlotExogFeaturizer(_ExogBaseFeaturizer):
    """H3 + H4: replaces the 16 belief/valuation slots in the 85-d flow obs using exogenous p_t.
    Potential shaping and lift bonus remain standard CardCounter (shaped=False)."""

    aligned_shaping = False

    def __call__(self, obs) -> np.ndarray:
        x85 = super().__call__(obs)
        _, p_t = self._step_encoder(x85)
        self._fill_slots(x85, p_t, obs)
        return x85

    def _fill_slots(self, x85, p_t, obs):
        """Write the 16 belief slots for goal posterior p_t into x85, in place."""
        c = self.counts
        hand = obs.hand
        x85[45:49] = np.array(p_t, dtype=np.float32)
        buy = [eb_from_posterior(p_t, c, s, hand[s], self.r) for s in range(4)]
        x85[49:53] = np.array(buy, dtype=np.float32) / 30.0
        x85[53:57] = np.array(
            [eb_from_posterior(p_t, c, s, hand[s] - 1, self.r) / 30.0 if hand[s] else 0.0 for s in range(4)],
            dtype=np.float32,
        )
        for s in range(4):
            a = obs.best_ask(s, True)
            x85[65 + s] = max(0.0, buy[s] - a[0]) / 10.0 if a is not None else 0.0

    def potential(self, obs):
        if not self.aligned_shaping:
            return super().potential(obs)
        c = self.counts
        p = self.cur_p
        return obs.cash + sum(eb_from_posterior(p, c, j, k, self.r) for j in range(4) for k in range(obs.hand[j])) - 350

    def lift_value(self, s: int, jn: int) -> float:
        if not self.aligned_shaping:
            return eb(self.counts, s, jn, self.r)
        return eb_from_posterior(self.cur_p, self.counts, s, jn, self.r)


class SlotExogShapedFeaturizer(SlotExogFeaturizer):
    """H3 + H4 + H5: identical 85-d observation to SlotExogFeaturizer, PLUS belief-aligned
    potential shaping phi(p_t) and lift_alpha bonus using exogenous p_t."""

    aligned_shaping = True


SLOT_IDX = list(range(45, 57)) + list(range(65, 69))


def temper_to_prior(p, prior):
    """Prior-preserving likelihood tempering (pure): log p' = log prior + (log p - log prior) / T(u) + const, with
    1/T(u) = 1 - u^2 and u = H(p)/log 4. A confident posterior is kept and a uniform one becomes the prior."""
    p, prior = (np.clip(np.asarray(v, dtype=np.float64), 1e-12, 1.0) for v in (p, prior))
    p, prior = p / p.sum(), prior / prior.sum()
    u = min(1.0, float(-(p * np.log(p)).sum() / np.log(4.0)))
    inv_t = 1.0 - u * u
    logit = np.log(prior) + inv_t * (np.log(p) - np.log(prior))
    q = np.exp(logit - logit.max())
    return tuple(float(v) for v in q / q.sum())


class _TwoBeliefFeaturizer(SlotExogFeaturizer):
    """101 dims: the 85 of SlotExogFeaturizer unchanged (the frozen base reads these), then the same 16 slots filled from
    head_belief(p_t), which only the residual head reads (T-7766)."""

    def head_belief(self, p_t):
        raise NotImplementedError

    def __call__(self, obs) -> np.ndarray:
        x85 = super().__call__(obs)
        x2 = x85.copy()
        self._fill_slots(x2, self.head_belief(self.cur_p), obs)
        return np.concatenate([x85, x2[SLOT_IDX]]).astype(np.float32)


class SlotTemperFeaturizer(_TwoBeliefFeaturizer):
    """The head's belief is the encoder posterior tempered towards the exact hand posterior."""

    def head_belief(self, p_t):
        return temper_to_prior(p_t, np.exp(self._log_p_hand.numpy().astype(np.float64)))


PERMS = list(itertools.permutations(range(4)))


def placebo_perm(hands0, me):
    """One of the 24 suit permutations from a hash of all four dealt hands and the seat (pure). Hashing only the player's
    own hand failed the T-7766 gate: about 1000 such keys exist, so the draws did not average out over games, and the
    policy, which sees its own hand, could have learned to undo the permutation (results/t7766/AMENDMENT_1.md)."""
    key = repr(("t7766-placebo-2", tuple(tuple(int(c) for c in h) for h in hands0), int(me))).encode()
    return PERMS[int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 24]


class SlotShuffledBeliefFeaturizer(_TwoBeliefFeaturizer):
    """Goal-blind placebo: the head's belief is p_t with its suits permuted by one uniform draw per game (all 24
    permutations). Entropy, and so the gate, is unchanged, but which suit the belief names says nothing about the goal.
    The draw depends on hands the policy never sees. The same deal and seat give the same draw."""

    def __init__(self, obs, r: float = 2.0, path: str | None = None):
        super().__init__(obs, r, path)
        self.perm = placebo_perm(obs.game.hands0, obs.me)

    def head_belief(self, p_t):
        return tuple(p_t[i] for i in self.perm)


TWO_BELIEF_DIM = FLOW_DIM + len(SLOT_IDX)
RAW_EXOG_DIM = FLOW_DIM + ENC_H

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
        return self._write_slots(x85, obs, p_t)

    def _write_slots(self, x85: np.ndarray, obs, p_t) -> np.ndarray:
        """Overwrite the 16 valuation slots with values computed from goal posterior p_t."""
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
        return x85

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


RAW_EXOG_DIM = FLOW_DIM + ENC_H

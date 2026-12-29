"""Online ABH featurizer: the slot_dr / m2_dr observation with the valuation slots computed from the ABH belief.

Feature spec "abh_slot:<bundle.pt>|<mode>":
  mode "trk"          single deal: the within-deal tracker's belief
  mode "match"        multi deal: AdaShare over the 7 experts (6 + tracker), weights from the deals already revealed in
                      the current match (set_match / end_deal below, driven by the evaluator)
  mode "expert:<e>"   one expert alone (expert:dr reproduces slot_dr's neon_slot:dr_opp_aug observation exactly)

The DR expert is the parent SlotExogFeaturizer's own encoder step, so expert:dr is bit-identical to neon_slot. Every
tick the featurizer keeps the 7 expert log-probs (self.hist) and the belief it wrote (self.qs) for scoring and for the
cross-deal update.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .. import abh
from ..belief import goal_posterior
from .neon_belief import FEATURE_MASKS, load_flow_encoder
from .neon_e2b_feats import SlotExogFeaturizer

_BUNDLES: dict[str, dict] = {}
_MATCH: dict = {"state": None}


def load_bundle(path):
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = Path(__file__).resolve().parents[2] / p
    key = str(p.resolve())
    if key not in _BUNDLES:
        torch.set_num_threads(1)
        d = torch.load(key, map_location="cpu", weights_only=False)
        net = abh.Tracker(d["tracker_H"])
        net.load_state_dict(d["tracker"])
        d["net"] = net.eval()
        d["betas_np"] = {k: v.numpy().astype(np.float32) for k, v in d["betas"].items()}
        _BUNDLES[key] = d
    return _BUNDLES[key]


class MatchState:
    """Cross-deal AdaShare state for one match (one unknown table)."""

    def __init__(self, eta, w0=None, alphas=abh.ALPHAS):
        self.eta, self.w0, self.alphas = eta, w0, alphas
        self.w, self.u = abh.adashare_init(len(abh.ALL), w0, len(alphas))
        self.n = 0

    def weights(self):
        return abh.adashare_weights(self.w, self.u)

    def end_deal(self, logQ, goal):
        """logQ [T, 7, 4] the deal's expert log-probs, goal the revealed suit."""
        self.w, self.u = abh.adashare_update(self.w, self.u, abh.deal_loss(logQ, goal), self.eta, self.alphas, self.w0)
        self.n += 1


def set_match(state):
    _MATCH["state"] = state


def current_match():
    return _MATCH["state"]


class AbhSlotFeaturizer(SlotExogFeaturizer):
    def __init__(self, obs, r: float = 2.0, spec: str = ""):
        bundle, mode = spec.split("|")
        self.b = load_bundle(bundle)
        super().__init__(obs, r, path=self.b["dr_enc"])
        self.mode = mode
        (self.pgru, self.phead, self.pmu, self.psd, pmask, _, _) = load_flow_encoder(self.b["pool_enc"])
        self.pmask = FEATURE_MASKS.get(pmask)
        self.ph = torch.zeros(1, 1, self.pgru.hidden_size)
        self.hand0 = tuple(obs.initial_hand)
        self.lp_hand = np.log(np.clip(np.array(goal_posterior(self.hand0), np.float32), 1e-6, 1.0))
        self.Phi = {k: np.zeros((4, abh.K_PHI), np.float32) for k in abh.GAMMAS}
        self.th = None
        self.t = 0
        self.hist, self.qs = [], []
        self.wm = None
        if mode == "match":
            st = current_match()
            assert st is not None, "match mode needs set_match(MatchState)"
            self.wm = st.weights()

    @torch.no_grad()
    def _pool_step(self, x85):
        x_in = x85 * self.pmask if self.pmask is not None else x85
        out, self.ph = self.pgru(torch.from_numpy((x_in - self.pmu) / self.psd).float().view(1, 1, -1), self.ph)
        logits = self.phead(out[0, 0]) + torch.from_numpy(self.lp_hand)
        return torch.softmax(logits, -1).numpy()

    @torch.no_grad()
    def __call__(self, obs) -> np.ndarray:
        x85 = super(SlotExogFeaturizer, self).__call__(obs)     # FlowFeaturizer: raw 85-d flow obs
        _, p_dr = self._step_encoder(x85)
        p_pool = self._pool_step(x85)
        cc = x85[45:49] / max(float(x85[45:49].sum()), 1e-9)
        phi = abh.suit_phi(x85)
        fl = []
        for k in ("flow85", "flow98"):
            self.Phi[k] = abh.GAMMAS[k] * self.Phi[k] + phi
            fl.append(abh.filter_logp(self.Phi[k], self.b["betas_np"][k], self.lp_hand))
        logQ = np.stack([self.lp_hand, abh.log_clip(cc), abh.log_clip(p_pool), abh.log_clip(np.array(p_dr, np.float32)),
                         fl[0], fl[1]]).astype(np.float32)
        f = abh.tracker_features(logQ[None], np.array([self.t / 240], np.float32))
        lq, _, self.th = self.b["net"](torch.from_numpy(f)[None], self.th)
        logQ7 = np.concatenate([logQ, lq[0].numpy()], 0)
        self.hist.append(logQ7)
        self.t += 1
        if self.mode == "expert:dr":
            p_t = p_dr                                            # exactly neon_slot's p_t
        elif self.mode.startswith("expert:"):
            p_t = np.exp(logQ7[abh.ALL.index(self.mode[7:])])
        elif self.mode == "trk":
            p_t = np.exp(logQ7[6])
        elif self.mode == "match":
            p_t = self.wm @ np.exp(logQ7)
        else:
            raise ValueError(self.mode)
        p_t = tuple(float(v) for v in np.asarray(p_t) / np.sum(p_t)) if self.mode != "expert:dr" else p_t
        self.qs.append(np.array(p_t, np.float32))
        self._fill_slots(x85, p_t, obs)
        return x85


class BeliefFairValue:
    """No-learner swap (CRO triage): the fixed CS224R FairValue trader with v = 10 * belief, re-read every tick from
    the ABH featurizer, zero policy training. mode "expert:hand" keeps FairValue's own hand prior, so it plays exactly
    like FairValue (pinned); "expert:dr" / "trk" / "match" feed the DR encoder, the ABH tracker or the AdaShare match
    belief. Separates belief-estimation shift from policy overfitting on unseen opponents."""
    name = "BeliefFairValue"

    def __init__(self, spec, edge=2.0, seed=None):
        from ..agents.cs224r import FairValue
        self.fv = FairValue(edge=edge, seed=seed)
        self.spec = spec
        self.mode = spec.split("|")[1]

    def reset(self, obs):
        self.fv.reset(obs)
        self.feat = AbhSlotFeaturizer(obs, spec=self.spec)

    def act(self, obs):
        self.feat(obs)
        if self.mode != "expert:hand":
            self.fv.v = [10.0 * float(x) for x in self.feat.qs[-1]]
        return self.fv.act(obs)

"""Opponent-hand belief policy for the C env + PyTorch self-play runner. The arithmetic lives in figgie/pbs.py.

    obs -> encoder -> GRU -> h -> PBSBeliefHead -> belief b (20-d)
                                  b, obs -> PBSValuationSlots -> 16 slots -> z = h + P slots
                                  logits = actor(z) + PBSHypernetwork(z, b)       value = critic(z)

At play time the policy sees the 85-d observation and its own recurrent state only. The hidden hands enter through
labels(), whose output goes to the loss. P and the hypernetwork start at zero, so a new policy acts exactly like its
GRU actor-critic.
"""
import math

import torch
from torch import nn

from figgie import pbs
from figgie.rl.policy import ActorCritic


class PBSBeliefHead(nn.Module):
    """Recurrent state -> belief vector (goal logits, opponent counts, threat logits); see figgie.pbs.split."""

    def __init__(self, hidden):
        super().__init__()
        self.lin = nn.Linear(hidden, pbs.RAW_DIM)

    def forward(self, h, obs):
        return pbs.head_output(torch, self.lin(h), obs)


class PBSValuationSlots(nn.Module):
    """Valuation slots whose majority bonus follows the predicted opponent hands. tau, the spread in cards of the
    largest opponent holding, is learned from the policy gradient."""

    def __init__(self, tau=1.5):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))

    def forward(self, obs, raw):
        return pbs.valuation_slots(torch, obs, raw, self.log_tau.exp())


class PBSHypernetwork(nn.Module):
    """logits gain z^T W(b) + c(b), linear in the 20-d summary b (the M2 Belief Hypernetwork form), zero at init.
    W is applied to the outer product b z, which avoids M2's [batch, 20, actions] intermediate."""

    def __init__(self, hidden, n_actions):
        super().__init__()
        self.w = nn.Linear(pbs.SUMMARY_DIM * hidden, n_actions, bias=False)
        self.c = nn.Linear(pbs.SUMMARY_DIM, n_actions)
        for p in self.parameters():
            nn.init.zeros_(p)

    def forward(self, z, b):
        return self.w((b[..., :, None] * z[..., None, :]).flatten(-2)) + self.c(b)


class PBSPolicy(nn.Module):
    """Drop-in for c_torch.Policy: forward returns (masked logits, value, belief vector, new state)."""

    belief_dim = pbs.RAW_DIM

    def __init__(self, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.ac = ActorCritic(obs_dim=85, hidden=hidden, arch="gru")
        self.head = PBSBeliefHead(hidden)
        self.slots = PBSValuationSlots()
        self.slot_proj = nn.Linear(pbs.SLOT_DIM, hidden, bias=False)
        self.hyper = PBSHypernetwork(hidden, self.ac.actor.out_features)
        nn.init.zeros_(self.slot_proj.weight)

    def forward(self, obs, h, mask):
        _, h = self.ac.core_step(self.ac.enc(obs), h)
        raw = self.head(h, obs)
        b = raw.detach()                     # the RL loss must not bend the belief; only the PBS loss trains the head
        z = h + self.slot_proj(self.slots(obs, b))
        logits = self.ac.actor(z) + self.hyper(z, pbs.summary(torch, b))
        return logits.masked_fill(~mask, -1e9), self.ac.critic(z).squeeze(-1), raw, h


def labels(hands, seat, goal):
    """Privileged targets for a rollout row; pass as Rollout(..., label=labels)."""
    return pbs.targets(torch, hands.long(), seat.long(), goal)


def unroll(policy, data, h0):
    """Recompute a rollout with gradients. h0 [envs, 4, hidden] is Rollout.start_state from the same collect().
    Returns (logits, value, belief), each [T, envs, ...]."""
    out, hs = [], h0
    for t in range(data["seat"].shape[0]):
        hs = hs * (~data["done"][t])[:, None, None]
        idx = data["seat"][t].long()[:, None, None].expand(-1, 1, policy.hidden)
        logits, value, raw, h = policy(data["obs"][t], hs.gather(1, idx)[:, 0], data["mask"][t])
        hs = hs.scatter(1, idx, h[:, None])
        out.append((logits, value, raw))
    return tuple(torch.stack(x) for x in zip(*out))


def co_training_loss(policy, data, h0, rl_loss=None, cfg=pbs.PBSLossConfig()):
    """rl_loss(logits, value, data) + the PBS loss, over one unroll. Returns (total, parts)."""
    logits, value, raw = unroll(policy, data, h0)
    aux, parts = pbs.losses(torch, raw, data, cfg)
    return aux if rl_loss is None else aux + rl_loss(logits, value, data), parts

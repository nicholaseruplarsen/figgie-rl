"""Self-play rollouts: the C env on the CPU, one batched policy forward per step on the torch device.

Every row of every step is the seat about to act in that game. Envs are split into two halves so that one half steps
in C while the other half's forward runs on the GPU. Returned tensors are [T, num_envs, ...] on the device and are
overwritten by the next collect().
"""
import torch
from torch import nn

from figgie.c_engine import CFiggieVec
from figgie.rl.policy import ActorCritic

N_DECKS = 12


class Policy(nn.Module):
    """The repo's GRU actor-critic plus a deck-belief head, trained jointly against the true deck."""

    def __init__(self, hidden=128):
        super().__init__()
        self.ac = ActorCritic(obs_dim=85, hidden=hidden, arch="gru")
        self.belief = nn.Linear(hidden, N_DECKS)
        self.hidden = hidden

    def forward(self, obs, h, mask):
        logits, value, h = self.ac.step(obs, h, mask)
        return logits, value, self.belief(self.ac.last_z), h


def sample(logits, generator=None):
    """Gumbel-max draw from masked logits: (action, log-probability)."""
    u = torch.rand(logits.shape, device=logits.device, generator=generator).clamp_(1e-20, 1.0)
    a = (logits - (-u.log()).log()).argmax(-1)
    return a, logits.log_softmax(-1).gather(-1, a[:, None])[:, 0]


class _Half:
    def __init__(self, n, seed, device, threads, hidden, hands=False):
        self.env = CFiggieVec(n, seed=seed, threads=threads)
        self.n, self.cuda = n, device.type == "cuda"
        e = self.env
        e.reset()
        self.host = [torch.from_numpy(a) for a in
                     (e.observations, e.action_masks, e.rewards, e.terminals, e.seats, e.decks, e.goals,
                      e.final_rewards)]
        if hands:
            self.host.append(torch.from_numpy(e.hands))
        if self.cuda:
            self.staging = [torch.empty_like(t).pin_memory() for t in self.host]
            self.actions = torch.empty(n, dtype=torch.int64).pin_memory()
            self.event = torch.cuda.Event()
        self.h = torch.zeros(n, 4, hidden, device=device)          # one recurrent state per (game, seat)
        self.rows = torch.arange(n, device=device)

    def upload(self, device):
        if not self.cuda:
            return [t.to(device) for t in self.host]
        for dst, src in zip(self.staging, self.host):
            dst.copy_(src)                      # out of the env's buffers before the next step overwrites them
        return [t.to(device, non_blocking=True) for t in self.staging]


class Rollout:
    """label(hands [n, 4, 4], seat, goal) -> dict of tensors adds privileged training targets to the returned data,
    e.g. pbs_torch.labels. The policy never receives them. start_state is every seat's recurrent state at row 0."""

    def __init__(self, policy, num_envs, steps, device="cuda", seed=0, threads=1, generator=None, label=None):
        assert num_envs % 2 == 0
        self.device = device = torch.device(device)
        self.policy, self.steps, self.generator = policy.to(device).eval(), steps, generator
        self.label = label
        n = num_envs // 2
        self.halves = [_Half(n, seed + i * n, device, threads, policy.hidden, label is not None) for i in range(2)]

        def buf(*shape, dtype=torch.float32):
            return torch.zeros((steps, num_envs, *shape), dtype=dtype, device=device)

        self.data = dict(obs=buf(85), mask=buf(257, dtype=torch.bool), h=buf(policy.hidden),
                         action=buf(dtype=torch.int64), logp=buf(), value=buf(),
                         belief=buf(getattr(policy, "belief_dim", N_DECKS)), reward=buf(),
                         seat=buf(dtype=torch.int32), deck=buf(dtype=torch.int32), goal=buf(dtype=torch.int32),
                         # set on the row where a game just ended: the next row starts a new game
                         done=buf(dtype=torch.bool), final_reward=buf(4))

    @torch.no_grad()
    def _infer(self, half, t, cols):
        obs, mask, reward, terminal, seat, deck, goal, final, *hands = half.upload(self.device)
        d = self.data
        # rewards, terminals and final rewards describe the step that led here
        d["reward"][t, cols], d["done"][t, cols], d["final_reward"][t, cols] = reward, terminal, final
        half.h *= (~terminal)[:, None, None]
        seats = seat.long()
        h = half.h[half.rows, seats]
        logits, value, belief, h_new = self.policy(obs, h, mask)
        half.h[half.rows, seats] = h_new
        action, logp = sample(logits, self.generator)
        for k, v in (("obs", obs), ("mask", mask), ("h", h), ("action", action), ("logp", logp), ("value", value),
                     ("belief", belief), ("seat", seat), ("deck", deck), ("goal", goal)):
            d[k][t, cols] = v
        if hands:
            for k, v in self.label(hands[0], seat, goal).items():
                if k not in d:
                    d[k] = torch.zeros((self.steps, 2 * half.n, *v.shape[1:]), dtype=v.dtype, device=self.device)
                d[k][t, cols] = v
        if half.cuda:
            half.actions.copy_(action, non_blocking=True)
            half.event.record()
        else:
            half.actions = action

    def _step(self, half):
        if half.cuda:
            half.event.synchronize()
        half.env.step(half.actions.numpy())

    def collect(self):
        """T steps of every game. done/reward/final_reward at row t refer to the transition into row t."""
        n = self.halves[0].n
        cols = [slice(0, n), slice(n, 2 * n)]
        self.start_state = torch.cat([half.h for half in self.halves])
        for half, c in zip(self.halves, cols):
            self._infer(half, 0, c)
        for t in range(1, self.steps + 1):
            for half, c in zip(self.halves, cols):
                self._step(half)
                if t < self.steps:
                    self._infer(half, t, c)
        return self.data

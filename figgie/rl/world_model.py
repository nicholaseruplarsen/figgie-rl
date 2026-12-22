"""Latent market-dynamics world model on a GRU policy (T-7768).

From the policy's recurrent state z_t and its action a_t, a small GRU rolls a latent u_1..u_K forward without seeing any
later observation or action, and predicts at each k = 1..K

  obs     x_{t+k} - x_t for the 52 public market inputs: all bids and asks, last prices, trade counts, net buys per opponent
  reward  r_{t+k-1}, the training reward collected on the way
  latent  z_{t+K} - z_t, the policy's own later state (a JEPA-style target: taken from the rollout, no gradient)

Later actions are the policy's own, so the model is the K-step dynamics under the current policy. It is used in two ways:
as an auxiliary loss that shapes z (AuxLoss), and for lookahead at play time (`plan` in the config). The market and latent
targets are things the policy itself sees later in the game. The reward is the one PPO already trains on."""
from __future__ import annotations

import torch
import torch.nn as nn

from .policy import ActorCritic

MARKET_IDX = list(range(12, 44)) + list(range(57, 65)) + list(range(69, 81))
TICK = 44                       # x[44] = tick / 240
K = 8
PLAN = dict(top=5, tau=0.5, gamma=0.995)
CLAMP = 10.0


class WorldModel(nn.Module):
    def __init__(self, z_dim, n_actions, width=256, horizon=K):
        super().__init__()
        self.horizon, self.n_obs = horizon, len(MARKET_IDX)
        self.act = nn.Embedding(n_actions, 32)
        self.inp = nn.Sequential(nn.Linear(z_dim + 32, width), nn.ELU())
        self.step_emb = nn.Parameter(torch.zeros(horizon, 16))
        self.gru = nn.GRUCell(16, width)
        self.obs, self.rew, self.lat = nn.Linear(width, self.n_obs), nn.Linear(width, 1), nn.Linear(width, z_dim)
        for m in (self.obs, self.rew, self.lat):        # starts as "nothing changes, no reward"
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.step_emb, 0, 0.1)
        self.register_buffer("obs_sd", torch.ones(self.n_obs))
        self.register_buffer("rew_sd", torch.ones(1))
        self.register_buffer("lat_sd", torch.ones(1))
        self.register_buffer("n_scale", torch.zeros(1))

    def forward(self, z, a):
        """z [N, H], a [N] -> normalised predictions obs [N, K, n_obs], reward [N, K], latent [N, H]."""
        u, us = self.inp(torch.cat([z, self.act(a)], -1)), []
        for k in range(self.horizon):
            u = self.gru(self.step_emb[k].expand(len(z), -1), u)
            us.append(u)
        us = torch.stack(us, 1)
        return self.obs(us), self.rew(us).squeeze(-1), self.lat(u)

    @torch.no_grad()
    def update_scales(self, tg, decay=0.99):
        """Running standard deviation of each target, so every target enters the loss at unit scale."""
        d = 0.0 if self.n_scale.item() == 0 else decay
        sd = lambda y, m: y[m].std(0).clamp_min(1e-3)      # noqa: E731
        for buf, new in ((self.obs_sd, sd(tg["obs"], tg["ok_obs"])), (self.rew_sd, sd(tg["rew"], tg["ok_rew"])),
                         (self.lat_sd, tg["lat"][tg["ok_lat"]].std().clamp_min(1e-3))):
            buf.mul_(d).add_((1 - d) * new)
        self.n_scale += 1


def make_targets(X, Z, R, D, horizon=K):
    """Targets for every step of a rollout (pure). X [T,B,D], Z [T,B,H], R [T,B], D [T,B] with D[t] = 1 where an episode
    starts at t. A target counts only if it lies in the rollout and in the same episode. The reward r_{t+k-1} is that of the
    step before t+k, so the last reward of an episode stays valid."""
    T, B = R.shape
    M = X[..., MARKET_IDX]
    ep = D.cumsum(0)
    same = torch.zeros(T, B, horizon + 1, dtype=torch.bool, device=X.device)
    obs = torch.zeros(T, B, horizon, M.shape[-1], device=X.device)
    rew, lat = torch.zeros(T, B, horizon, device=X.device), torch.zeros_like(Z)
    same[..., 0] = True
    for k in range(1, min(horizon, T) + 1):
        rew[:T - k + 1, :, k - 1] = R[k - 1:]
        if k < T:
            same[:T - k, :, k] = ep[k:] == ep[:T - k]
            obs[:T - k, :, k - 1] = M[k:] - M[:T - k]
    if horizon < T:
        lat[:T - horizon] = Z[horizon:] - Z[:T - horizon]
    return dict(obs=obs, rew=rew, lat=lat, ok_obs=same[..., 1:], ok_rew=same[..., :-1], ok_lat=same[..., -1])


def shuffle_targets(tg, gen):
    """Dynamics placebo (pure): whole target rows, with their validity flags, are dealt to random (t, env) positions. Every
    marginal, the loss scale and the compute stay the same, but nothing about z_t or a_t predicts them."""
    T, B = tg["rew"].shape[:2]
    perm = torch.randperm(T * B, generator=gen).to(tg["rew"].device)
    return {k: v.flatten(0, 1)[perm].unflatten(0, (T, B)) for k, v in tg.items()}


def wm_loss(wm, z, a, tg):
    """(loss, stats) for flat rows. The three target groups weigh the same. `skill` is 1 - squared error /
    squared error of the batch mean at that horizon: 0 for knowing only the average drift, 1 for a perfect prediction."""
    po, pr, pl = wm(z, a)
    norm = lambda y, s: (y / s).clamp(-CLAMP, CLAMP)        # noqa: E731
    parts, stats = [], {}
    for name, p, y, ok in (("obs", po, norm(tg["obs"], wm.obs_sd), tg["ok_obs"]), ("rew", pr, norm(tg["rew"], wm.rew_sd), tg["ok_rew"]),
                           ("lat", pl, norm(tg["lat"], wm.lat_sd), tg["ok_lat"])):
        w = ok.view(*ok.shape, *[1] * (y.ndim - ok.ndim)).to(y.dtype)
        sse = ((p - y).pow(2) * w).sum()
        parts.append(sse / (w.sum() * y[0].numel() / ok[0].numel()).clamp_min(1))
        with torch.no_grad():
            drift = (y * w).sum(0) / w.sum(0).clamp_min(1)
            stats[f"wm_{name}_skill"] = float(1 - sse / ((y - drift).pow(2) * w).sum().clamp_min(1e-9))
    return sum(parts) / 3, stats


class WorldModelActorCritic(ActorCritic):
    """An ActorCritic whose checkpoint also carries a world model. Without `plan` the policy and value are exactly those of
    the ActorCritic. With `plan`, step() re-ranks the policy's top actions by log pi(a) + Q(a) / tau, where
    Q(a) = sum_k gamma^(k-1) r_k + gamma^K V(z_t + predicted change of z), and leaves the last K ticks of a game alone."""

    def __init__(self, wm_width=256, horizon=K, plan=None, **base):
        super().__init__(**base)
        assert self.arch == "gru", "the latent target is the GRU state"
        with torch.random.fork_rng(devices=[]):         # building it leaves the policy's random stream as it was
            self.wm = WorldModel(self.hidden, self.actor.out_features, wm_width, horizon)
        self.plan = plan
        self.config.update(kind="world_model", wm_width=wm_width, horizon=horizon, plan=plan)

    @classmethod
    def from_base(cls, net, **kw):
        new = cls(**net.config, **kw)
        missing, unexpected = new.load_state_dict(net.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("wm.") for k in missing), (missing, unexpected)
        return new

    def q_values(self, z, a):
        """World-model return of each action a [B, n] from state z [B, H], in reward units."""
        B, n = a.shape
        zz = z.unsqueeze(1).expand(-1, n, -1).reshape(B * n, -1)
        _, r, d = self.wm(zz, a.reshape(-1))
        g = self.plan["gamma"]
        disc = g ** torch.arange(self.wm.horizon, device=z.device, dtype=z.dtype)
        v = self.critic(zz + d * self.wm.lat_sd).squeeze(-1)
        return ((r * self.wm.rew_sd * disc).sum(-1) + g ** self.wm.horizon * v).view(B, n)

    def step(self, x, s, mask):
        logits, v, s = super().step(x, s, mask)
        if self.plan:
            lp = torch.log_softmax(logits, -1)
            top = lp.topk(self.plan["top"], -1)
            ok = torch.gather(mask, -1, top.indices)
            score = (top.values + self.q_values(self.last_z, top.indices) / self.plan["tau"]).masked_fill(~ok, -1e9)
            new = torch.full_like(logits, -1e9).scatter(-1, top.indices, score)
            early = x[..., TICK] <= 1 - (self.wm.horizon + 1) / 240
            logits = torch.where(early.unsqueeze(-1), new, logits)
        return logits, v, s


class AuxLoss:
    """The trainer's hook. prepare() builds one update's targets, loss() scores one chunk of the unrolled policy state."""

    def __init__(self, seed, coef=0.5, shuffled=False):
        self.seed, self.coef, self.shuffled = seed, coef, shuffled

    def prepare(self, net, upd, X, Z, A, R, D):
        tg = make_targets(X, Z, R, D, net.wm.horizon)
        net.wm.update_scales(tg)
        if self.shuffled:               # its own generator, so the policy's random stream matches the other arms'
            tg = shuffle_targets(tg, torch.Generator().manual_seed(self.seed * 1_000_003 + upd))
        self.tg, self.A = tg, A

    def loss(self, net, sl):
        tg = {k: v[sl].flatten(0, 1) for k, v in self.tg.items()}
        return wm_loss(net.wm, net.last_z.flatten(0, 1), self.A[sl].flatten(), tg)

"""Actor-critic policies over the CS224R action space (§6.1).

Every policy is MLP encoder -> memory core -> masked categorical actor over 257
actions + scalar critic. The core is one of

  none         no memory: the actor sees only the current encoding
  mingru       minGRU (Feng et al. 2024): h = (1-z) h + z W x, gates from x only
  gru          GRUCell, the CS224R architecture (default, matches old checkpoints)
  transformer  causal 2-layer transformer, each tick attending to the last `window`
               ticks of its episode at every layer (cached keys and values)

State is a flat [B, S] tensor for every core so the trainer can store and reset
it uniformly. `step` is one tick, `unroll` replays a chunk from a stored state
and gives exactly the same outputs as repeated `step` calls.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..actions import N_ACTIONS, decode, legal_mask
from .features import FLOW_DIM, OBS_DIM, RECALL_DIM, make_featurizer

H = 128
ARCHS = ("none", "mingru", "gru", "transformer")


class Block(nn.Module):
    """Pre-norm transformer block whose queries are the new ticks and whose keys
    and values also cover cached earlier ticks."""

    def __init__(self, h, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.q, self.kv, self.o = nn.Linear(h, h), nn.Linear(h, 2 * h), nn.Linear(h, h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h))

    def forward(self, x, full, mask):
        B, T, H = x.shape
        n, d = self.heads, H // self.heads
        q = self.q(self.ln1(x)).view(B, T, n, d).transpose(1, 2)
        k, v = self.kv(self.ln1(full)).view(B, -1, 2, n, d).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None])
        x = x + self.o(a.transpose(1, 2).reshape(B, T, H))
        return x + self.ff(self.ln2(x))


class ActorCritic(nn.Module):
    def __init__(self, arch="gru", obs_dim=OBS_DIM, hidden=H, n_actions=N_ACTIONS, window=128, layers=2, heads=4,
                 feat=None, hyper=None, bneck=None):
        super().__init__()
        assert arch in ARCHS, arch
        self.arch, self.hidden, self.window = arch, hidden, window
        self.config = dict(arch=arch, obs_dim=obs_dim, hidden=hidden, window=window, layers=layers, heads=heads)
        if feat is not None:            # feature kind (causal test); older nets infer it from obs_dim
            self.config["feat"] = feat
        # M2 (T-5894): obs indices holding the belief b; logits gain z^T W(b) + c(b), linear in b, zero at init
        self.hyper = list(hyper) if hyper else None
        if self.hyper:
            self.config["hyper"] = self.hyper
            k = len(self.hyper)
            self.hyp_w = nn.Linear(hidden, k * n_actions, bias=False)
            self.hyp_c = nn.Linear(k, n_actions)
            for m in (self.hyp_w, self.hyp_c):
                nn.init.zeros_(m.weight)
            nn.init.zeros_(self.hyp_c.bias)
        # learned linear bottleneck (T-5894 control): obs[lo:hi] -> k dims before the encoder, so raw belief dims
        # reach the policy through as few inputs as the 16 structured slots do
        self.bneck = list(bneck) if bneck else None
        d_in = obs_dim
        if self.bneck:
            self.config["bneck"] = self.bneck
            lo, hi, k = self.bneck
            self.bneck_proj = nn.Linear(hi - lo, k, bias=False)
            d_in = obs_dim - (hi - lo) + k
        self.enc = nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        if arch == "gru":
            self.gru = nn.GRUCell(hidden, hidden)
        elif arch == "mingru":
            self.mz = nn.Linear(hidden, hidden)
            self.mh = nn.Linear(hidden, hidden)
        elif arch == "transformer":
            self.blocks = nn.ModuleList(Block(hidden, heads) for _ in range(layers))
            self.tf_norm = nn.LayerNorm(hidden)
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.actor.weight, 0.01)
        nn.init.zeros_(self.actor.bias)

    # ---- state layout
    @property
    def state_dim(self):
        if self.arch == "none":
            return 1
        if self.arch == "transformer":
            # every layer's inputs for the last window-1 ticks (a KV cache), plus their valid flags
            return (len(self.blocks) * self.hidden + 1) * (self.window - 1)
        return self.hidden

    def init_state(self, b, device=None):
        return torch.zeros(b, self.state_dim, device=device)

    def _tf(self, e, s, done):
        """Sliding-window causal attention with cached layer inputs.

        e [B, T, H] new encodings, s [B, S] state, done [B, T] (1 = episode starts at that tick).
        Each query attends to the last `window` ticks of its own episode, at every layer.
        """
        B, T, H = e.shape
        C, K, L = self.window - 1, self.window, len(self.blocks)
        cache = s[:, :L * C * H].view(B, L, C, H)
        valid = torch.cat([s[:, L * C * H:] > 0.5, torch.ones(B, T, dtype=torch.bool, device=e.device)], 1)
        ep_new = done.cumsum(1)
        ep = torch.cat([torch.zeros(B, C, device=e.device), ep_new], 1)
        pos = torch.arange(C + T, device=e.device)
        qpos = C + torch.arange(T, device=e.device)
        band = (pos[None] <= qpos[:, None]) & (pos[None] > qpos[:, None] - K)          # [T, C+T]
        mask = band[None] & valid[:, None] & (ep[:, None] == ep_new[:, :, None])      # [B, T, C+T]
        x, new_cache = e, []
        for l, blk in enumerate(self.blocks):
            full = torch.cat([cache[:, l], x], 1)
            new_cache.append(full[:, -C:])
            x = blk(x, full, mask)
        keep = valid[:, -C:] & (ep[:, -C:] == ep_new[:, -1:])
        ns = torch.cat([torch.stack(new_cache, 1).reshape(B, -1), keep.float()], 1)
        return self.tf_norm(x), ns

    def core_step(self, e, s):
        if self.arch == "none":
            return e, s
        if self.arch == "gru":
            h = self.gru(e, s)
            return h, h
        if self.arch == "mingru":
            z = torch.sigmoid(self.mz(e))
            h = (1 - z) * s + z * self.mh(e)
            return h, h
        z, ns = self._tf(e.unsqueeze(1), s, torch.zeros(len(e), 1, device=e.device))
        return z[:, 0], ns

    def _enc_in(self, x):
        if not self.bneck:
            return x
        lo, hi, _ = self.bneck
        return torch.cat([x[..., :lo], self.bneck_proj(x[..., lo:hi]), x[..., hi:]], -1)

    def _logits(self, z, x):
        out = self.actor(z)
        if self.hyper:
            b = x[..., self.hyper]                                           # [..., k]
            u = self.hyp_w(z).unflatten(-1, (len(self.hyper), -1))          # [..., k, A]: z^T W_k for each k
            out = out + (b.unsqueeze(-1) * u).sum(-2) + self.hyp_c(b)
        return out

    def _value(self, z, x):
        return self.critic(z)

    def step(self, x, s, mask):
        z, s = self.core_step(self.enc(self._enc_in(x)), s)
        self.last_z = z
        logits = self._logits(z, x).masked_fill(~mask, -1e9)
        return logits, self._value(z, x).squeeze(-1), s

    def unroll(self, x, s0, mask, done):
        """x: [T, B, D]; done[t] marks that step t starts a new episode (state reset)."""
        e = self.enc(self._enc_in(x))
        T, B = x.shape[:2]
        if self.arch == "none":
            z = e
        elif self.arch == "gru":
            z = self._gru_unroll(e, s0, done)
        elif self.arch == "mingru":
            zs, h = [], s0
            for t in range(T):
                h = h * (1 - done[t]).unsqueeze(-1)
                g = torch.sigmoid(self.mz(e[t]))
                h = (1 - g) * h + g * self.mh(e[t])
                zs.append(h)
            z = torch.stack(zs)
        else:
            z = self._tf_unroll(e, s0, done)
        self.last_z = z
        logits = self._logits(z, x).masked_fill(~mask, -1e9)
        return logits, self._value(z, x).squeeze(-1), None

    def _gru_unroll(self, e, h0, done):
        # Fused GRU kernel over the spans between episode resets (same weights
        # as the GRUCell, so it matches step() exactly).
        g = self.gru
        cuts = [0] + [t for t in range(1, e.shape[0]) if bool(done[t].any())] + [e.shape[0]]
        hs, h = [], h0
        for a, b in zip(cuts[:-1], cuts[1:]):
            h = h * (1 - done[a]).unsqueeze(-1)
            out, hn = torch._VF.gru(e[a:b], h.unsqueeze(0), [g.weight_ih, g.weight_hh, g.bias_ih, g.bias_hh],
                                     True, 1, 0.0, self.training, False, False)
            hs.append(out)
            h = hn[0]
        return torch.cat(hs)

    def _tf_unroll(self, e, s0, done):
        z, _ = self._tf(e.transpose(0, 1), s0 * (1 - done[0]).unsqueeze(-1), done.transpose(0, 1))
        return z.transpose(0, 1)


def entropy_gate(p):
    """Belief confidence g = 1 - H(p)/log 4 in [0, 1] for a posterior p [..., 4] (pure). Exactly 0 at the uniform belief:
    float32 entropy misses log 4 by about 1e-7, so the last 1e-6 is a dead band."""
    h = -torch.xlogy(p, p).sum(-1) / math.log(4.0)
    return (1.0 - h - 1e-6).clamp(0.0, 1.0)


class FrozenSlotsGatedHypernet(ActorCritic):
    """A trained Valuation Slots policy, frozen, plus a trainable residual belief head (T-7766):

        logits = base(x[:base_dim]) + g(p) * (z^T W(b) + c(b))        value = V_base(z) + v(z, b)

    b = x[head_idx] is the head's own copy of the 16 belief slots, which may be tempered or shuffled. The frozen trunk
    reads only the first base_dim inputs. p = x[gate_idx] is the untempered goal posterior. Every new weight starts at
    zero, so at init the policy and value equal the base's exactly, and wherever g = 0 the policy always does."""

    def __init__(self, head_idx, gate="entropy", gate_idx=(45, 46, 47, 48), base_dim=FLOW_DIM, **base):
        obs_dim = base.pop("obs_dim", base_dim)
        assert gate in ("entropy", "none"), gate
        assert not base.get("hyper") and not base.get("bneck"), "the base must be a plain slots policy"
        super().__init__(obs_dim=base_dim, **base)
        self.head_idx, self.gate, self.gate_idx, self.base_dim = list(head_idx), gate, list(gate_idx), base_dim
        self.config.update(kind="frozen_slots_gated", obs_dim=obs_dim, base_dim=base_dim, head_idx=self.head_idx,
                           gate=gate, gate_idx=self.gate_idx)
        for p in self.parameters():
            p.requires_grad_(False)
        k = len(self.head_idx)
        self.res_w = nn.Linear(self.hidden, k * self.actor.out_features, bias=False)
        self.res_c = nn.Linear(k, self.actor.out_features)
        self.res_v = nn.Linear(self.hidden + k, 1)
        for p in self.head_parameters():
            nn.init.zeros_(p)

    def head_parameters(self):
        return [p for m in (self.res_w, self.res_c, self.res_v) for p in m.parameters()]

    @classmethod
    def from_base(cls, net, head_idx, gate="entropy", feat=None, obs_dim=None):
        """Wrap a trained slots policy. feat and obs_dim change only what the env appends after the base's inputs."""
        cfg = dict(net.config)
        base_dim = cfg.pop("obs_dim")
        cfg["feat"] = feat or cfg.get("feat")
        new = cls(head_idx=head_idx, gate=gate, base_dim=base_dim, obs_dim=obs_dim or base_dim, **cfg)
        missing, unexpected = new.load_state_dict(net.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("res_") for k in missing), (missing, unexpected)
        return new

    def _enc_in(self, x):
        return x[..., :self.base_dim]

    def gate_value(self, x):
        return torch.ones_like(x[..., 0]) if self.gate == "none" else entropy_gate(x[..., self.gate_idx])

    def _logits(self, z, x):
        b = x[..., self.head_idx]
        u = self.res_w(z).unflatten(-1, (len(self.head_idx), -1))
        res = (b.unsqueeze(-1) * u).sum(-2) + self.res_c(b)
        return self.actor(z) + self.gate_value(x).unsqueeze(-1) * res

    def _value(self, z, x):
        return self.critic(z) + self.res_v(torch.cat([z, x[..., self.head_idx]], -1))


def build_net(config):
    """The network a checkpoint config describes."""
    cfg = dict(config)
    kind = cfg.pop("kind", None)
    if kind is None:
        return ActorCritic(**cfg)
    if kind == "world_model":
        from .world_model import WorldModelActorCritic
        return WorldModelActorCritic(**cfg)
    assert kind == "frozen_slots_gated", kind
    return FrozenSlotsGatedHypernet(**cfg)


def ActorCriticRecurrent(**kw):
    """The CS224R GRU policy (kept for old call sites and checkpoints)."""
    return ActorCritic("gru", **kw)


class PolicyAgent:
    """Plays a trained network on the shared engine."""

    def __init__(self, net, deterministic=True, name="PPO", seed=None):
        self.net, self.det, self.name = net, deterministic, name
        self.gen = torch.Generator().manual_seed(seed or 0)
        d = net.config["obs_dim"]
        self.flow = net.config.get("feat") or ("recall" if d == RECALL_DIM else d == FLOW_DIM)

    def reset(self, obs):
        self.feat = make_featurizer(self.flow)(obs)
        self.h = self.net.init_state(1)

    @torch.no_grad()
    def act(self, obs):
        x = torch.from_numpy(self.feat(obs)).unsqueeze(0)
        m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
        logits, _, self.h = self.net.step(x, self.h, m)
        if self.det:
            a = int(logits.argmax(-1))
        else:
            a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen))
        return decode(a)


def fold_bneck(sd, config):
    """State dict with the bottleneck folded into enc.0 (a full obs_dim-wide linear map), for stacked forwards (pure)."""
    if not config.get("bneck"):
        return sd
    lo, hi, k = config["bneck"]
    w, p = sd["enc.0.weight"], sd["bneck_proj.weight"]
    out = {n: v for n, v in sd.items() if n != "bneck_proj.weight"}
    out["enc.0.weight"] = torch.cat([w[:, :lo], w[:, lo:lo + k] @ p, w[:, lo + k:]], 1)
    return out


def save(net, path, **extra):
    torch.save(dict(config=net.config, state_dict=net.state_dict(), **extra), path)


def load_net(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "config" in sd:
        net = build_net(sd["config"])
        net.load_state_dict(sd["state_dict"])
    else:                                   # old CS224R checkpoints: a bare GRU state_dict
        net = ActorCriticRecurrent()
        net.load_state_dict(sd)
    return net.eval()


def load(path, **kw):
    return PolicyAgent(load_net(path), **kw)

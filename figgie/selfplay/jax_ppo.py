"""PPO on 4-seat Figgie self-play, all in JAX, with a co-trained deck-belief head (T-7833).

One update is one whole game in every env (960 turns: 240 per seat), so every seat's trajectory is a full episode
starting from a zero recurrent state and ending in its final reward: no bootstrapping and no stale hidden states.
With league_frac > 0, that share of games has one learner seat and three seats played by a past snapshot (FSP).
The belief head reads the policy's recurrent state and predicts the deck, so it trains on self-play data.
"""
import time
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from figgie import jax_env as fj
from figgie.selfplay import jax_run

GAME_STEPS, SEAT_STEPS = fj.TICKS * fj.NP, fj.TICKS
GP = slice(45, 49)                                   # obs: the card-counting goal posterior


class Config(NamedTuple):
    envs: int = 4096
    hidden: int = 512
    lr: float = 2.5e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    ent: float = 0.01
    vf: float = 0.5
    aux: float = 0.5                                 # weight of the deck cross-entropy
    epochs: int = 4
    minibatches: int = 8
    max_grad_norm: float = 0.5
    lift_alpha: float = 0.1
    league_frac: float = 0.0
    snap_every: int = 10
    pool_size: int = 16


def optimizer(cfg):
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))


def by_seat(x, order):
    """[T, envs, ...] rows -> [T/4, envs*4, ...]: column env*4+seat is that seat's turns in time order."""
    n = order.shape[1]
    y = x[order, jnp.arange(n)]                      # [T, envs, ...], sorted by seat inside each env
    y = y.reshape((fj.NP, SEAT_STEPS, n) + x.shape[2:])
    y = jnp.moveaxis(y, (0, 1, 2), (2, 0, 1))        # [seat_steps, envs, seat, ...]
    return y.reshape((SEAT_STEPS, n * fj.NP) + x.shape[2:])


def seat_sequences(data, final_reward):
    """Rollout rows -> per-seat episodes. reward[k] is what the seat's k-th action earned."""
    order = jnp.argsort(data["seat"], axis=0, stable=True)
    seq = {k: by_seat(data[k], order) for k in ("obs", "mask", "action", "logp", "value", "deck", "goal", "reward")}
    seq["reward"] = jnp.concatenate([seq["reward"][1:], final_reward.reshape(1, -1)])
    return seq


def gae(reward, value, gamma, lam):
    def back(carry, x):
        last, v_next = carry
        r, v = x
        last = r + gamma * v_next - v + gamma * lam * last
        return (last, v), last

    zero = jnp.zeros_like(value[0])
    _, adv = jax.lax.scan(back, (zero, zero), (reward, value), reverse=True)
    return adv


def unroll(w, obs, mask, hidden):
    """Recurrent forward over [T, B] from the zero state: (masked logits, value, deck logits)."""
    def one(h, x):
        logits, value, belief, h = jax_run.forward(w, x[0], h, x[1])
        return h, (logits, value, belief)

    # checkpoint: the backward pass recomputes each step instead of holding every activation of 240 x B steps
    _, out = jax.lax.scan(jax.checkpoint(one, prevent_cse=False), jnp.zeros((obs.shape[1], hidden), jnp.float32),
                          (obs, mask))
    return out


def goal_probs(deck_logits):
    return jax.nn.softmax(deck_logits) @ jnp.asarray(fj.IS_GOAL)


def loss_fn(w, batch, cfg):
    logits, value, belief = unroll(w, batch["obs"], batch["mask"], cfg.hidden)
    weight = batch["weight"]                                     # [B]: 0 for snapshot seats

    def mean(x):
        return (x * weight).sum() / (x.shape[0] * weight.sum() + 1e-8)

    logp_all = jax.nn.log_softmax(logits)
    logp = jnp.take_along_axis(logp_all, batch["action"][..., None], -1)[..., 0]
    ratio = jnp.exp(logp - batch["logp"])
    adv = batch["adv"]
    adv = (adv - mean(adv)) / (jnp.sqrt(mean((adv - mean(adv)) ** 2)) + 1e-8)
    pg = -mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv))
    vf = 0.5 * mean((value - batch["ret"]) ** 2)
    entropy = -mean(jnp.where(batch["mask"], jnp.exp(logp_all) * logp_all, 0.0).sum(-1))
    deck_ce = -mean(jnp.take_along_axis(jax.nn.log_softmax(belief), batch["deck"][..., None], -1)[..., 0])
    total = pg + cfg.vf * vf - cfg.ent * entropy + cfg.aux * deck_ce
    goal = batch["goal"][..., None]
    nll = -mean(jnp.log(jnp.take_along_axis(goal_probs(belief), goal, -1)[..., 0] + 1e-9))
    count_nll = -mean(jnp.log(jnp.take_along_axis(batch["obs"][..., GP], goal, -1)[..., 0] + 1e-9))
    ratio_max = jnp.where(weight > 0, ratio, 0.0).max()
    stats = dict(ratio_max=ratio_max, policy_loss=pg, value_loss=vf, entropy=entropy, deck_ce=deck_ce, goal_nll=nll,
                 counting_goal_nll=count_nll, approx_kl=mean(ratio - 1 - jnp.log(ratio)),
                 clip_frac=mean((jnp.abs(ratio - 1) > cfg.clip).astype(jnp.float32)))
    return total, stats


@partial(jax.jit, static_argnames="cfg")
def ppo_update(w, opt_state, key, seq, cfg):
    """seq: per-seat fields [T, B] plus weight [B]."""
    adv = gae(seq["reward"], seq["value"], cfg.gamma, cfg.lam)
    seq = dict(seq, adv=adv, ret=adv + seq["value"])
    weight = seq.pop("weight")
    size = weight.shape[0] // cfg.minibatches
    tx = optimizer(cfg)

    def minibatch(carry, idx):
        w, opt_state = carry
        batch = dict({k: v[:, idx] for k, v in seq.items()}, weight=weight[idx])
        (_, stats), grad = jax.value_and_grad(loss_fn, has_aux=True)(w, batch, cfg)
        stats["grad_norm"] = optax.global_norm(grad)
        updates, opt_state = tx.update(grad, opt_state, w)
        return (optax.apply_updates(w, updates), opt_state), stats

    idx = jnp.stack([jax.random.permutation(k, weight.shape[0])[:size * cfg.minibatches]
                     for k in jax.random.split(key, cfg.epochs)]).reshape(cfg.epochs * cfg.minibatches, size)
    (w, opt_state), stats = jax.lax.scan(minibatch, (w, opt_state), idx)
    var = lambda x: ((x - (x * weight).sum() / (x.shape[0] * weight.sum())) ** 2 * weight).sum()   # noqa: E731
    out = {k: v.max() if k == "ratio_max" else v.mean() for k, v in stats.items()}
    out["explained_variance"] = 1 - var(seq["ret"] - seq["value"]) / (var(seq["ret"]) + 1e-8)
    return w, opt_state, out


def league_seats(key, envs, frac):
    """[envs, 4] bool: in the first frac of games, every seat but one random learner seat is a snapshot."""
    learner = jax.random.randint(key, (envs,), 0, fj.NP)
    in_league = jnp.arange(envs) < round(frac * envs)
    return in_league[:, None] & (jnp.arange(fj.NP)[None] != learner[:, None])


def update(w, opt_state, carry, key, cfg, snapshot=None):
    """One game per env, then PPO. snapshot = opponent parameters for the league games."""
    key, k_seats, k_perm = jax.random.split(key, 3)
    frozen = league_seats(k_seats, cfg.envs, cfg.league_frac if snapshot is not None else 0.0)
    opp = None if cfg.league_frac == 0 else (snapshot if snapshot is not None else w, frozen)
    t0 = time.time()
    carry, data = jax.block_until_ready(
        jax_run.collect(w, carry, GAME_STEPS, opp=opp, lift_alpha=cfg.lift_alpha, slim=True))
    t1 = time.time()
    traded = data.pop("traded")                                       # [T, envs, suit]
    market = dict(trades_per_game=traded.sum() / cfg.envs, pass_rate=(data["action"] == 0).mean(),
                  goal_suit_share=(traded * jax.nn.one_hot(data["goal"], fj.NP)).sum() / jnp.maximum(traded.sum(), 1))
    seq = seat_sequences(data, carry["final_reward"])
    seq["weight"] = (~frozen).reshape(-1).astype(jnp.float32)
    reward = seq["reward"].mean()
    w, opt_state, stats = ppo_update(w, opt_state, k_perm, seq, cfg)
    jax.block_until_ready(w)
    stats.update(market, reward_per_step=reward, collect_s=t1 - t0, learn_s=time.time() - t1)
    return w, opt_state, carry, key, stats


def init_params(seed, hidden):
    import torch

    from figgie.selfplay.c_torch import Policy

    torch.manual_seed(seed)
    return jax_run.from_torch(Policy(hidden).state_dict())


def to_checkpoint(w, hidden):
    """{config, state_dict, belief} in the format figgie.rl.policy.load_net reads."""
    import torch

    from figgie.rl.policy import ActorCritic

    sd = {k: torch.from_numpy(np.array(v)) for k, v in w.items()}
    return dict(config=ActorCritic(obs_dim=85, hidden=hidden).config,
                state_dict={k[3:]: v for k, v in sd.items() if k.startswith("ac.")},
                belief={k: v for k, v in sd.items() if k.startswith("belief.")})

"""Opponent-hand belief policy for the JAX self-play runner: the same network, parameters and loss as pbs_torch.

    w = jax_run.from_torch(PBSPolicy(hidden).state_dict())
    start = carry["h"]
    carry, data = jax_run.collect(w, carry, steps, forward=pbs_jax.forward, label=pbs_jax.labels)
    w, opt_state, stats = pbs_jax.make_update(tx, rl_loss, cfg)(w, opt_state, data, start)

tx is any optax-style transformation. rl_loss(logits, value, data) is the learner's own objective (PPO, say).
"""
import jax
import jax.numpy as jnp

from figgie import pbs
from figgie.selfplay import jax_run


def pbs_belief_head(w, h, obs):
    return pbs.head_output(jnp, jax_run.linear(w, "head.lin", h), obs)


def pbs_valuation_slots(w, obs, raw):
    return pbs.valuation_slots(jnp, obs, raw, jnp.exp(w["slots.log_tau"]))


def pbs_hypernetwork(w, z, b):
    outer = (b[..., :, None] * z[..., None, :]).reshape(z.shape[:-1] + (-1,))
    return outer @ w["hyper.w.weight"].T + jax_run.linear(w, "hyper.c", b)


def forward(w, obs, h, mask):
    """PBSPolicy.forward: (masked logits, value, belief vector, new recurrent state)."""
    h = jax_run.recurrent(w, obs, h)
    raw = pbs_belief_head(w, h, obs)
    b = jax.lax.stop_gradient(raw)           # the RL loss must not bend the belief; only the PBS loss trains the head
    z = h + pbs_valuation_slots(w, obs, b) @ w["slot_proj.weight"].T
    logits = jax_run.linear(w, "ac.actor", z) + pbs_hypernetwork(w, z, pbs.summary(jnp, b))
    return jnp.where(mask, logits, -1e9), jax_run.linear(w, "ac.critic", z)[:, 0], raw, h


def labels(states, seat):
    """Privileged targets for a rollout row, from the simulator state the seat is looking at."""
    return pbs.targets(jnp, states.hands, seat, states.goal)


def unroll(w, data, h0):
    """Recompute a rollout with gradients. h0 is carry["h"] from before the collect() that made data.
    Returns (logits, value, belief), each [T, envs, ...]."""
    rows = jnp.arange(h0.shape[0])

    def one(hs, x):
        obs, mask, seat, done = x
        hs = jnp.where(done[:, None, None], 0.0, hs)
        logits, value, raw, h = forward(w, obs, hs[rows, seat], mask)
        return hs.at[rows, seat].set(h), (logits, value, raw)

    # checkpoint: the backward pass recomputes each step instead of keeping its activations
    return jax.lax.scan(jax.checkpoint(one, prevent_cse=False), h0,
                        (data["obs"], data["mask"], data["seat"], data["done"]))[1]


def co_training_loss(w, data, h0, rl_loss=None, cfg=pbs.PBSLossConfig()):
    """rl_loss(logits, value, data) + the PBS loss, over one unroll. Returns (total, parts)."""
    logits, value, raw = unroll(w, data, h0)
    aux, parts = pbs.losses(jnp, raw, data, cfg)
    return aux if rl_loss is None else aux + rl_loss(logits, value, data), parts


def make_update(tx, rl_loss=None, cfg=pbs.PBSLossConfig()):
    """Jitted (w, opt_state, data, h0) -> (w, opt_state, stats)."""
    @jax.jit
    def update(w, opt_state, data, h0):
        (loss, parts), grad = jax.value_and_grad(co_training_loss, has_aux=True)(w, data, h0, rl_loss, cfg)
        delta, opt_state = tx.update(grad, opt_state, w)
        return jax.tree.map(jnp.add, w, delta), opt_state, dict(parts, loss=loss)
    return update

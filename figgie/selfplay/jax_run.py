"""Self-play rollouts with env and policy both jitted on the JAX device; the counterpart of c_torch for the bakeoff.

Same network, same per-step work and the same returned fields as c_torch.Rollout.
"""
from functools import partial

import jax
import jax.numpy as jnp

from figgie import jax_env as fj

N_DECKS = 12


def from_torch(state_dict):
    """c_torch.Policy.state_dict() -> the parameter dict used here."""
    return {k: jnp.asarray(v.detach().cpu().numpy()) for k, v in state_dict.items()}


def linear(w, name, x):
    return x @ w[name + ".weight"].T + w[name + ".bias"]


def recurrent(w, obs, h):
    """Encoder and GRU cell: the new recurrent state."""
    e = jnp.tanh(linear(w, "ac.enc.2", jnp.tanh(linear(w, "ac.enc.0", obs))))
    ir, iz, in_ = jnp.split(e @ w["ac.gru.weight_ih"].T + w["ac.gru.bias_ih"], 3, -1)
    hr, hz, hn = jnp.split(h @ w["ac.gru.weight_hh"].T + w["ac.gru.bias_hh"], 3, -1)
    r, z = jax.nn.sigmoid(ir + hr), jax.nn.sigmoid(iz + hz)
    n = jnp.tanh(in_ + r * hn)
    return (1 - z) * n + z * h


def forward(w, obs, h, mask):
    """c_torch.Policy.forward in JAX: (masked logits, value, deck logits, new recurrent state)."""
    h = recurrent(w, obs, h)
    logits = jnp.where(mask, linear(w, "ac.actor", h), -1e9)
    return logits, linear(w, "ac.critic", h)[:, 0], linear(w, "belief", h), h


def _first_look(states):
    """Each game's first actor observes."""
    seat = states.order[:, 0]
    states, obs, mask, _ = jax.vmap(fj.observe)(states, seat)
    return states, obs, mask, seat


def init(key, num_envs, hidden=128):
    key, sub = jax.random.split(key)
    states, obs, mask, seat = _first_look(jax.vmap(fj.reset)(jax.random.split(sub, num_envs)))
    n = num_envs
    return dict(key=key, states=states, obs=obs, mask=mask, seat=seat, reward=jnp.zeros(n, jnp.float32),
                done=jnp.zeros(n, bool), final_reward=jnp.zeros((n, 4), jnp.float32),
                h=jnp.zeros((n, 4, hidden), jnp.float32))


def step(w, c, _, opp=None, lift_alpha=0.0, slim=False, *, forward=forward, label=None):
    """opp = (opponent parameters, [num_envs, 4] bool): the flagged seats play those parameters instead of w."""
    n = c["seat"].shape[0]
    rows, seat = jnp.arange(n), c["seat"]
    key, k_act, k_order, k_reset = jax.random.split(c["key"], 4)

    h = c["h"][rows, seat]
    logits, value, belief, h_new = forward(w, c["obs"], h, c["mask"])
    if opp is not None:
        frozen = opp[1][rows, seat][:, None]
        o_logits, _, _, o_h = forward(opp[0], c["obs"], h, c["mask"])
        logits, h_new = jnp.where(frozen, o_logits, logits), jnp.where(frozen, o_h, h_new)
    action = jax.random.categorical(k_act, logits)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[:, None], 1)[:, 0]
    s = c["states"]
    out = dict(obs=c["obs"], mask=c["mask"], h=h, action=action, logp=logp, value=value, belief=belief, seat=seat,
               deck=s.deck, goal=s.goal, reward=c["reward"], done=c["done"], final_reward=c["final_reward"])
    if slim:                                          # PPO recomputes both, and h alone is GBs per game batch
        del out["h"], out["belief"]
    if label is not None:                            # training targets only: the forward above never sees them
        out.update(label(s, seat))
    hs = c["h"].at[rows, seat].set(h_new)

    before = s.trades_per_suit
    s = jax.vmap(fj.turn, in_axes=(0, 0, 0, None))(s, seat, action, lift_alpha)
    if slim:
        out["traded"] = s.trades_per_suit - before                                     # [envs, suit]
    fresh = jax.vmap(fj.random_order)(jax.random.split(k_order, n))
    s = s._replace(order=jnp.where((s.pos == 0)[:, None], fresh, s.order))

    def carry_on(s):
        seat = s.order[rows, s.pos]
        s, obs, mask, reward = jax.vmap(fj.observe)(s, seat)
        return s, obs, mask, seat, reward, jnp.zeros((n, 4), jnp.float32), hs

    def restart(s):
        final = jax.vmap(fj.final_reward)(s, jax.vmap(fj.settle)(s)).astype(jnp.float32)
        s, obs, mask, seat = _first_look(jax.vmap(fj.reset)(jax.random.split(k_reset, n)))
        return s, obs, mask, seat, jnp.zeros(n, jnp.float32), final, jnp.zeros_like(hs)

    # games have a fixed length, so they all end on the same step
    done = s.done
    s, obs, mask, seat, reward, final, hs = jax.lax.cond(done[0], restart, carry_on, s)
    c = dict(key=key, states=s, obs=obs, mask=mask, seat=seat, reward=reward.astype(jnp.float32), done=done,
             final_reward=final, h=hs)
    return c, out


@partial(jax.jit, static_argnames=("steps", "slim", "forward", "label"))
def collect(w, carry, steps, opp=None, lift_alpha=0.0, slim=False, *, forward=forward, label=None):
    """(carry, data): data fields are [T, num_envs, ...].

    forward swaps the network (same signature as forward above). label(states, seat) -> dict adds privileged training
    targets to data, e.g. pbs_jax.labels."""
    return jax.lax.scan(partial(step, w, opp=opp, lift_alpha=lift_alpha, slim=slim,
                                forward=forward, label=label), carry, None, length=steps)

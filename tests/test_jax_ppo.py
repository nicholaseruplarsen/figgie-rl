import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from figgie.selfplay import jax_ppo as J, jax_run  # noqa: E402

CFG = J.Config(envs=4, hidden=32, minibatches=2, epochs=1, league_frac=0.5)


def test_seat_sequences_hold_each_seats_own_turns():
    w = J.init_params(0, CFG.hidden)
    carry, data = jax_run.collect(w, jax_run.init(jax.random.PRNGKey(0), CFG.envs, CFG.hidden), J.GAME_STEPS)
    seq = J.seat_sequences(data, carry["final_reward"])
    seat, reward = np.asarray(data["seat"]), np.asarray(data["reward"])
    for env in range(CFG.envs):
        for s in range(4):
            rows = np.flatnonzero(seat[:, env] == s)
            col = env * 4 + s
            assert len(rows) == J.SEAT_STEPS
            np.testing.assert_array_equal(seq["obs"][:, col], np.asarray(data["obs"])[rows, env])
            np.testing.assert_array_equal(seq["reward"][:-1, col], reward[rows[1:], env])
            assert seq["reward"][-1, col] == carry["final_reward"][env, s]
    # the recomputed forward pass reproduces what the rollout saw
    logits, value, _ = J.unroll(w, seq["obs"], seq["mask"], CFG.hidden)
    logp = jnp.take_along_axis(jax.nn.log_softmax(logits), seq["action"][..., None], -1)[..., 0]
    np.testing.assert_allclose(logp, seq["logp"], atol=1e-4)
    np.testing.assert_allclose(value, seq["value"], atol=1e-4)


def test_league_seats_leave_one_learner():
    f = np.asarray(J.league_seats(jax.random.PRNGKey(1), 8, 0.5))
    assert (f[:4].sum(1) == 3).all() and not f[4:].any()


def test_one_update_changes_every_part_and_round_trips(tmp_path):
    import torch

    from figgie.rl.policy import load_net

    w0 = J.init_params(0, CFG.hidden)
    key = jax.random.PRNGKey(0)
    w, _, carry, _, stats = J.update(w0, J.optimizer(CFG).init(w0), jax_run.init(key, CFG.envs, CFG.hidden),
                                     key, CFG, snapshot=w0)
    assert all(np.isfinite(float(v)) for v in stats.values())
    for k in ("ac.actor.weight", "ac.critic.weight", "ac.gru.weight_ih", "belief.weight"):
        assert not np.array_equal(w[k], w0[k]), k
    f = tmp_path / "c.pt"
    torch.save(J.to_checkpoint(w, CFG.hidden), f)
    net = load_net(f)
    np.testing.assert_array_equal(net.actor.weight.detach().numpy(), np.asarray(w["ac.actor.weight"]))

"""T-7768: world model targets, placebo, policy wrapper, trainer hook and scorer. No Figgie game is played."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7768_core as C  # noqa: E402
import t7768_score as S  # noqa: E402
import t7768_synth as Y  # noqa: E402
from figgie.rl.policy import ActorCritic, load_net, save  # noqa: E402
from figgie.rl.world_model import (MARKET_IDX, PLAN, AuxLoss, WorldModelActorCritic, make_targets, shuffle_targets,  # noqa: E402
                                   wm_loss)

A, M2 = 257, list(range(45, 57)) + list(range(65, 69))


def nets(hyper=None, plan=None, seed=0):
    torch.manual_seed(seed)
    base = ActorCritic(obs_dim=85, hidden=32, hyper=hyper).eval()
    torch.nn.init.normal_(base.actor.weight)
    return base, WorldModelActorCritic.from_base(base, plan=plan).eval()


def batch(T=24, B=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, B, 85, generator=g)
    x[..., 44] = torch.arange(T).view(T, 1) / 240
    mask = torch.rand(T, B, A, generator=g) > 0.3
    mask[..., 0] = True
    done = torch.zeros(T, B)
    done[0] = 1
    done[min(10, T - 1), 1] = 1
    return x, mask, done, torch.randn(T, B, 32, generator=g), torch.randn(T, B, generator=g)


@pytest.mark.parametrize("T,K", [(24, 8), (6, 8), (9, 3)])
def test_targets_match_a_plain_loop(T, K):
    x, _, d, z, r = batch(T)
    tg = make_targets(x, z, r, d, K)
    for t in range(T):
        for b in range(3):
            for k in range(1, K + 1):
                ok = t + k < T and not any(d[u, b] for u in range(t + 1, min(t + k, T - 1) + 1))
                assert bool(tg["ok_obs"][t, b, k - 1]) == ok
                if ok:
                    assert torch.equal(tg["obs"][t, b, k - 1], x[t + k, b, MARKET_IDX] - x[t, b, MARKET_IDX])
                ok_r = t + k - 1 < T and not any(d[u, b] for u in range(t + 1, min(t + k, T)))
                assert bool(tg["ok_rew"][t, b, k - 1]) == ok_r
                if ok_r:
                    assert tg["rew"][t, b, k - 1] == r[t + k - 1, b]
            ok = t + K < T and not any(d[u, b] for u in range(t + 1, min(t + K, T - 1) + 1))
            assert bool(tg["ok_lat"][t, b]) == ok
            if ok:
                assert torch.equal(tg["lat"][t, b], z[t + K, b] - z[t, b])


def test_last_reward_of_an_episode_is_kept():
    x, _, d, z, r = batch()
    tg = make_targets(x, z, r, d)
    assert tg["ok_rew"][9, 1, 0] and tg["rew"][9, 1, 0] == r[9, 1] and not tg["ok_rew"][9, 1, 1] and not tg["ok_obs"][9, 1, 0]


def test_shuffle_keeps_rows_whole_and_spares_the_global_stream():
    x, _, d, z, r = batch()
    tg = make_targets(x, z, r, d)
    state = torch.get_rng_state()
    out = [shuffle_targets(tg, torch.Generator().manual_seed(5)) for _ in range(2)]
    assert torch.equal(state, torch.get_rng_state())
    perm = torch.randperm(72, generator=torch.Generator().manual_seed(5))
    assert (perm != torch.arange(72)).any()
    for k, v in tg.items():
        assert torch.equal(out[0][k], out[1][k]) and torch.equal(out[0][k].flatten(0, 1), v.flatten(0, 1)[perm])


@pytest.mark.parametrize("hyper", [None, M2])
def test_without_plan_policy_and_value_are_the_base(hyper, tmp_path):
    base, net = nets(hyper)
    x, m, d, _, _ = batch()
    save(net, str(tmp_path / "n.pt"))
    s = torch.randn(3, 32)
    for n in (net, load_net(tmp_path / "n.pt")):
        for f, args in (("step", (x[0], s, m[0])), ("unroll", (x, s, m, d))):
            a, b = getattr(base, f)(*args), getattr(n, f)(*args)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_plan_only_reorders_legal_top_actions_and_spares_the_last_ticks(tmp_path):
    base, net = nets(plan=PLAN)
    save(net, str(tmp_path / "n.pt"))
    net = load_net(tmp_path / "n.pt")
    assert net.config["plan"] == PLAN
    x, m, _, _, _ = batch()
    s = torch.randn(3, 32)
    want, got = base.step(x[0], s, m[0])[0], net.step(x[0], s, m[0])[0]
    top = want.topk(PLAN["top"], -1).indices
    assert torch.equal(got > -1e8, torch.zeros_like(m[0]).scatter(-1, top, True))
    q = net.q_values(net.last_z, top)
    assert torch.allclose(torch.gather(got, -1, top), torch.gather(torch.log_softmax(want, -1), -1, top) + q / PLAN["tau"])
    late = x[0].clone()
    late[..., 44] = 235 / 240
    assert torch.equal(base.step(late, s, m[0])[0], net.step(late, s, m[0])[0])
    one = torch.zeros_like(m[0])
    one[:, 3] = True
    assert (net.step(x[0], s, one)[0].argmax(-1) == 3).all()


def test_q_is_the_discounted_reward_plus_bootstrap():
    _, net = nets(plan=PLAN)
    with torch.no_grad():
        net.wm.rew.bias.fill_(2.0)
        net.wm.rew_sd.fill_(0.5)
    z, a = torch.randn(3, 32), torch.randint(0, A, (3, 4))
    g = PLAN["gamma"]
    want = sum(g ** k for k in range(8)) + g ** 8 * net.critic(z)
    assert torch.allclose(net.q_values(z, a), want.expand(3, 4), atol=1e-5)


def train_wm(shuffled, steps=60):
    """A toy world whose market moves are a fixed linear function of z and a."""
    _, net = nets()
    g = torch.Generator().manual_seed(2)
    T, B = 64, 16
    aux, opt, W = AuxLoss(7, shuffled=shuffled), torch.optim.Adam(net.wm.parameters(), 3e-3), torch.randn(32, 85, generator=g)
    skills = []
    for upd in range(steps):
        Z, A_ = torch.randn(T, B, 32, generator=g), torch.randint(0, 4, (T, B), generator=g)
        X = torch.zeros(T, B, 85)
        X[1:] = ((Z @ W + 3 * A_.unsqueeze(-1))[:-1]).cumsum(0)
        aux.prepare(net, upd, X, Z, A_, X[..., 12], torch.zeros(T, B))
        net.last_z = Z
        loss, st = aux.loss(net, slice(None))
        opt.zero_grad()
        loss.backward()
        opt.step()
        skills.append(st["wm_obs_skill"])
    return np.mean(skills[-10:])


def test_world_model_learns_real_dynamics_and_not_shuffled_ones():
    assert train_wm(False) > 0.08 and train_wm(True) < 0.03


def test_aux_gradient_reaches_the_trunk_and_not_the_actor():
    _, net = nets()
    x, m, d, z, r = batch()
    with torch.no_grad():
        net.wm.obs.weight.normal_(0, 0.1)
    aux = AuxLoss(1)
    aux.prepare(net, 1, x, z, torch.zeros(24, 3, dtype=torch.long), r, d)
    net.unroll(x, torch.zeros(3, 32), m, d)
    aux.loss(net, slice(None))[0].backward()
    assert net.enc[0].weight.grad.abs().sum() > 0 and net.actor.weight.grad is None and net.critic.weight.grad is None


def test_loss_is_the_plain_mean_over_valid_targets():
    _, net = nets()
    x, _, d, z, r = batch()
    tg = {k: v.flatten(0, 1) for k, v in make_targets(x, z, r, d).items()}
    a = torch.zeros(72, dtype=torch.long)
    preds_ = net.wm(z.flatten(0, 1), a)
    want = sum((p[ok] - tg[k][ok]).clamp(-10, 10).pow(2).mean() for k, p, ok in zip(("obs", "rew", "lat"), preds_, (tg["ok_obs"], tg["ok_rew"], tg["ok_lat"]))) / 3
    assert torch.allclose(want, wm_loss(net.wm, z.flatten(0, 1), a, tg)[0])


def test_loss_ignores_invalid_targets():
    _, net = nets()
    x, _, d, z, r = batch()
    tg = {k: v.flatten(0, 1) for k, v in make_targets(x, z, r, d).items()}
    a = torch.zeros(72, dtype=torch.long)
    want = wm_loss(net.wm, z.flatten(0, 1), a, tg)[0]
    for k in ("obs", "rew", "lat"):
        tg[k][~tg[f"ok_{k}"]] = 5.0
    assert torch.equal(want, wm_loss(net.wm, z.flatten(0, 1), a, tg)[0])


class FakeVec:
    """Random observations behind the VecEnv interface, so the PPO loop runs without a game."""

    def __init__(self, envs, *_, **__):
        self.n, self.g, self.t = envs, np.random.default_rng(3), 0

    def _obs(self):
        m = self.g.random((self.n, A)) > 0.3
        m[:, 0] = True
        return self.g.standard_normal((self.n, 85)).astype(np.float32), m

    def reset(self):
        return self._obs()

    def step(self, a):
        self.t += 1
        x, m = self._obs()
        done = np.full(self.n, float(self.t % 9 == 0), np.float32)
        return x, m, self.g.standard_normal(self.n).astype(np.float32), done, []

    def sync(self, pool):
        pass

    def close(self):
        pass


def fake_train(monkeypatch, tmp_path, name, net, **kw):
    import neon_e2b_train_eval as N
    monkeypatch.setattr(N, "VecEnv", FakeVec)
    save(net, str(tmp_path / f"{name}.pt"))
    N.train_arm_seed(name, 1, True, str(tmp_path / f"{name}.pt"), tmp_path / name, updates=3, envs=4, steps=32, chunk=16, accum=2, **kw)
    return load_net(tmp_path / name / "final.pt").state_dict(), [json.loads(x) for x in open(tmp_path / name / "train_log.jsonl")]


def test_trainer_hook(monkeypatch, tmp_path):
    base, net = nets(seed=4)
    plain, log0 = fake_train(monkeypatch, tmp_path, "plain", copy.deepcopy(base))
    zero, _ = fake_train(monkeypatch, tmp_path, "zero", copy.deepcopy(net), aux=AuxLoss(1, coef=0.0))
    real, log = fake_train(monkeypatch, tmp_path, "real", copy.deepcopy(net), aux=AuxLoss(1))
    for k, v in plain.items():                      # coefficient 0 is model-free PPO, bit for bit
        assert torch.equal(v, zero[k]), k
    assert any(not torch.equal(v, real[k]) for k, v in plain.items() if k.startswith("enc"))
    assert {"wm", "wm_obs_skill", "wm_rew_skill", "wm_lat_skill", "gnorm"} == set(log[-1]) - set(log0[-1])


# ---------------------------------------------------------------- scorer
def preds():
    return {k: dict(lo=-3, median=0, hi=3, ref_half=2) for k in C.PRIMARY | C.SECONDARY}


@pytest.mark.parametrize("blocks,slots,hyper", [("A", 4, 0), ("AB", 4, 4), ("ABC", 8, 4), ("AC", 8, 0)])
def test_scorer_takes_whole_blocks(blocks, slots, hyper):
    got = S.pick(*Y.synth(blocks))
    assert (len(got[0]["slots"]), len(got[0]["hyper"])) == (slots, hyper) and S.problems(*got) == []
    s = S.summarise(*got, preds())
    assert s["manipulation"]["ok"] and s["primary"]["P1"]["n_seeds"] == slots
    assert s["forecasts"]["n"] == (21 if hyper else 12) and len(s["unscored_forecasts"]) == (0 if hyper else 9)


def test_an_incomplete_block_is_dropped_whole():
    ev, tr, ck = Y.synth("ABC")
    ev = [e for e in ev if (e["model"], e["seed"]) != ("slots_wm", 307)]
    got = S.pick(ev, tr, ck)
    assert got[0]["slots"] == (301, 302, 303, 304) and S.problems(*got) == []


@pytest.mark.parametrize("breakage,word", [
    (lambda e, t, c: e[0].update(base=1), "sealed block"), (lambda e, t, c: t[0]["provenance"].update(commit="unknown"), "commit"),
    (lambda e, t, c: e[0].update(parity=[19, 20]), "reproduce"), (lambda e, t, c: t[0].update(final_sha256="x"), "final checkpoint"),
    (lambda e, t, c: c.pop(), "wmcheck"), (lambda e, t, c: t[0]["train"].pop(), "short"), (lambda e, t, c: t[0].update(smoke=True), "smoke"),
    (lambda e, t, c: e.pop(0), "block A")])
def test_scorer_refuses(breakage, word):
    ev, tr, ck = Y.synth("A")
    breakage(ev, tr, ck)
    assert any(word in p for p in S.problems(*S.pick(ev, tr, ck)))


def test_primary_verdict_is_against_the_margin():
    prof = {(m, s): {"T_heldout": [v + s % 2] * 4000} for m, v in (("slots_wm", 9), ("slot_pool", 1)) for s in range(301, 305)}
    row = lambda margin: C.contrast_row({k: {t: [x + 0.1 * (k[1] % 3) * (k[0] == "slots_wm") for x in v] for t, v in d.items()} for k, d in prof.items()},  # noqa: E731
                                        "slots_wm", "slot_pool", "T_heldout", range(301, 305), margin)["verdict"]
    assert (row(0.0), row(5.0), row(8.1), row(20.0)) == ("yes", "yes", "unresolved", "no")


def test_joint_answer():
    assert C.joint((1, 3), (0.5, 4), True) == "helps" and C.joint((1, 3), (0.5, 4), False).startswith("not a test")
    assert C.joint((-3, -1), (0.5, 4), True) == "does not help" and C.joint((-3, -1), (-4, -1), True) == "hurts"
    assert C.joint((-1, 3), (-1, 9), True).endswith("excluded") and C.joint((-1, 7), (-1, 9), True) == "unresolved"


def test_blocks_are_reserved_and_unopened():
    from deal_blocks import REGISTER, confirm_problem, parse
    rows = parse(REGISTER.read_text())
    for s in C.SEEDS:
        for t in C.TABLES:
            d = C.eval_deals(s, t)
            assert confirm_problem(rows, "T-7768", d[0], d[-1]) is None

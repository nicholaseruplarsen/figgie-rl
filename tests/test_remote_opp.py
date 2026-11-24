"""T-5894 parity: pool opponents run batched in the learner (OppServer) must play exactly as the per-agent path.

With argmax opponents and the same learner actions, the two paths must give identical observations, masks,
rewards, dones and episode results, and the opponents' logits must match at every turn.
Run on the course server, not on wsl2: python -m pytest -q tests/test_remote_opp.py
"""
import numpy as np
import pytest
import torch

from figgie.actions import legal_mask
from figgie.rl.env import FiggieEnv
from figgie.rl.features import obs_dim
from figgie.rl.policy import ActorCritic, PolicyAgent
from figgie.rl.train import Pool
from figgie.rl.vec import OppServer, VecEnv

ENC = "encoders/neon_e2a/teval_quotes_trades.pt"
M2_IDX = list(range(45, 57)) + list(range(65, 69))


def make_pool(flow, hidden, hyper=None, n=4, p_sp=0.9, seed=0):
    torch.manual_seed(seed)
    cfg_net = ActorCritic("gru", obs_dim=obs_dim(flow), hidden=hidden, feat=flow if isinstance(flow, str) else None,
                          hyper=hyper)
    pool = Pool(p_sp=p_sp, net_config=cfg_net.config, opp_det=True)
    for _ in range(n):
        for p in cfg_net.parameters():
            p.data.normal_(0, 0.3)
        pool.add(cfg_net)
    return pool, cfg_net.config


def learner_action(mask, rng):
    return int(rng.choice(np.flatnonzero(mask)))


class LoggingAgent(PolicyAgent):
    log = []

    def act(self, obs):
        x = torch.from_numpy(self.feat(obs)).unsqueeze(0)
        m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
        with torch.no_grad():
            logits, _, self.h = self.net.step(x, self.h, m)
        LoggingAgent.log.append(logits[0])
        from figgie.actions import decode
        return decode(int(logits.argmax(-1)))


def run_local(flow, pool, steps, seed):
    """Legacy path in-process, logging the opponents' logits."""
    LoggingAgent.log = []
    base = pool.sampler()

    def sampler(rng):
        ids, opps = base(rng)
        return ids, [LoggingAgent(o.net, deterministic=True) if isinstance(o, PolicyAgent) else o for o in opps]

    env = FiggieEnv(sampler, seed=seed, beta=0.5, gamma=0.995, lift_alpha=0.1, flow=flow)
    rng = np.random.default_rng(seed)
    f, m = env.reset()
    traj = [(f, m)]
    for _ in range(steps):
        f, m, r, d, info = env.step(learner_action(m, rng))
        traj.append((r, d, info and info["profit"]))
        if d:
            f, m = env.reset()
        traj.append((f, m))
    return traj, LoggingAgent.log


def run_remote(flow, pool, cfg, steps, seed):
    """New path in-process: drive RemoteOpp requests through an OppServer on CPU."""
    rpool = Pool(p_sp=pool.p_sp, net_config=cfg, remote=True)
    rpool.members = pool.members
    srv = OppServer(cfg, torch.device("cpu"), deterministic=True)
    srv.log = []
    srv.sync(rpool)
    env = FiggieEnv(rpool.sampler(), seed=seed, beta=0.5, gamma=0.995, lift_alpha=0.1, flow=flow)

    def serve(res, reply):
        while res[0] == "opp":
            seat, member, fresh, x, mk = res[1]
            res = reply(srv.act([(0, 0, seat, member, fresh, x, mk)])[0])
        return res[1]

    rng = np.random.default_rng(seed)
    f, m = serve(env.reset_begin(), env.reset_reply)
    traj = [(f, m)]
    for _ in range(steps):
        f, m, r, d, info = serve(env.step_begin(learner_action(m, rng)), env.opp_reply)
        traj.append((r, d, info and info["profit"]))
        if d:
            f, m = serve(env.reset_begin(), env.reset_reply)
        traj.append((f, m))
    return traj, [lg for _, lg in srv.log]


def same(a, b):
    if isinstance(a, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    return a == b


@pytest.mark.parametrize("flow,hidden,hyper", [(True, 64, None), (f"neon_slot:{ENC}", 128, M2_IDX)])
def test_inprocess_parity(flow, hidden, hyper):
    pool, cfg = make_pool(flow, hidden, hyper)
    steps = 600                         # crosses two episode boundaries (240 learner turns each)
    t_loc, lg_loc = run_local(flow, pool, steps, seed=5)
    t_rem, lg_rem = run_remote(flow, pool, cfg, steps, seed=5)
    assert len(lg_loc) > 100 and len(lg_loc) == len(lg_rem)
    assert all(same(a, b) for a, b in zip(t_loc, t_rem))
    assert max(float((a - b).abs().max()) for a, b in zip(lg_loc, lg_rem)) < 1e-5


def test_vecenv_parity():
    flow = True
    pool, cfg = make_pool(flow, 64)
    kw = dict(beta=0.5, gamma=0.995, lift_alpha=0.1, flow=flow)
    out = []
    for srv in (None, OppServer(cfg, torch.device("cpu"), deterministic=True)):
        v = VecEnv(6, 3, 9, kw, dict(p_sp=pool.p_sp, net_config=cfg, opp_det=True), start="fork", opp_server=srv)
        v.sync(pool)
        X, M = v.reset()
        rng = np.random.default_rng(1)
        rows = [(X, M)]
        for _ in range(300):
            a = np.array([learner_action(m, rng) for m in M])
            X, M, R, D, infos = v.step(a)
            rows.append((X, M, R, D, tuple(sorted(i["profit"] for i in infos))))
        v.close()
        out.append(rows)
    assert all(same(a, b) for a, b in zip(*out))

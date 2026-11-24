"""Run FiggieEnvs in worker processes. The policy forward pass stays in the
learner; workers step their envs and sample opponents from a local copy of
the PFSP pool, which the learner re-syncs once per update."""
from __future__ import annotations

import multiprocessing as mp

import numpy as np


def _worker(conn, env_kwargs, seeds, pool_kwargs):
    import torch
    torch.set_num_threads(1)
    from .env import FiggieEnv
    from .train import Pool
    pool = Pool(**pool_kwargs)
    states = {}
    envs = [FiggieEnv(pool.sampler(), seed=s, **env_kwargs) for s in seeds]
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs = [e.reset() for e in envs]
            conn.send((np.stack([o[0] for o in obs]), np.stack([o[1] for o in obs])))
        elif cmd == "step":
            X, M, R, D, infos = [], [], [], [], []
            for e, a in zip(envs, data):
                f, m, r, d, info = e.step(int(a))
                if d:
                    infos.append(info)
                    f, m = e.reset()
                X.append(f); M.append(m); R.append(r); D.append(d)
            conn.send((np.stack(X), np.stack(M), np.array(R, np.float32), np.array(D), infos))
        elif cmd == "reset_r":           # remote opponents: drive every env to its learner turn
            out = _drive(conn, envs, [("reset", e.reset_begin()) for e in envs])
            conn.send(("out", (np.stack([o[0] for o in out]), np.stack([o[1] for o in out]))))
        elif cmd == "step_r":
            res = []
            for e, a in zip(envs, data):
                res.append(("step", e.step_begin(int(a))))
            out = _drive(conn, envs, res)
            conn.send(("out", tuple(zip(*out))))
        elif cmd == "sync":
            meta, new = data            # meta: [(id, winrate)], new: {id: state_dict}
            states.update(new)
            states = {i: states[i] for i, _ in meta}
            pool.members = [[i, states[i], w] for i, w in meta]
        elif cmd == "close":
            return


def _drive(conn, envs, res):
    """Advance each env until the learner must act, sending every pool-opponent turn to the learner in one
    batch per round. res[i] is (phase, (kind, payload)). Returns per env (f, m) after a reset, or
    (f, m, r, d, info) after a step (with f, m from the next episode's reset when d)."""
    done_out = [None] * len(envs)
    while True:
        reqs = []
        for i, (phase, (kind, pay)) in enumerate(res):
            if kind == "opp":
                reqs.append((i, pay))
            elif phase == "step" and pay[3]:          # episode over: keep r, d, info and reset
                done_out[i] = pay
                res[i] = ("reset", envs[i].reset_begin())
                if res[i][1][0] == "opp":
                    reqs.append((i, res[i][1][1]))
        if not reqs:
            break
        conn.send(("opp", [(i, seat, member, fresh, x, m) for i, (seat, member, fresh, x, m) in reqs]))
        acts = conn.recv()
        for (i, _), a in zip(reqs, acts):
            phase = res[i][0]
            res[i] = (phase, envs[i].reset_reply(int(a)) if phase == "reset" else envs[i].opp_reply(int(a)))
    out = []
    for i, (phase, (_, pay)) in enumerate(res):
        if done_out[i] is not None:                 # pay is the new episode's (f, m)
            _, _, r, d, info = done_out[i]
            out.append((pay[0], pay[1], r, d, info))
        else:                                       # (f, m) after a reset command, (f, m, r, False, None) after a step
            out.append(pay)
    return out


class OppServer:
    """Runs the pool opponents' nets for all envs in the learner (T-5894).

    On sync it stacks every pool member's weights once (the net cache). Each opponent round is then one padded
    batched-matmul forward over all members present, instead of a batch-1 CPU forward per opponent per tick.
    hidden: (worker, env, seat) -> GRU state on the device."""

    def __init__(self, net_config, device, seed=0, deterministic=False):
        import torch
        assert net_config.get("arch", "gru") == "gru", "stacked opponent forward is written for the GRU core"
        self.torch, self.cfg, self.dev, self.det = torch, net_config, device, deterministic
        self.sds, self.hidden, self.gone = {}, {}, {}
        self.hyper = net_config.get("hyper")
        self.hdim = net_config.get("hidden", 128)
        self.log = None                 # parity tests set a list here to record (key, logits)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def sync(self, pool):
        from .policy import fold_bneck
        torch = self.torch
        live = {m[0] for m in pool.members}
        for m in pool.members:
            if m[0] not in self.sds:
                self.sds[m[0]] = {k: v.to(self.dev) for k, v in fold_bneck(m[1], self.cfg).items()}
        # an evicted member may still be seated in running episodes, so it stays until it has been out of the
        # pool for two syncs (an episode is far shorter than two updates)
        self.gone = {k: self.gone.get(k, 0) + 1 for k in self.sds if k not in live}
        for k, n in list(self.gone.items()):
            if n >= 2:
                del self.sds[k], self.gone[k]
        self.ids = sorted(self.sds)
        self.row = {k: i for i, k in enumerate(self.ids)}
        self.W = {name: torch.stack([self.sds[k][name] for k in self.ids]) for name in self.sds[self.ids[0]]} \
            if self.ids else {}

    def forward(self, g, X, H, M):
        """g [G] member rows, X [G, B, D], H [G, B, Hd], M [G, B, A] -> logits, new H (pure tensor math)."""
        torch, W = self.torch, self.W

        def lin(name, x):
            return torch.baddbmm(W[name + ".bias"][g].unsqueeze(1), x, W[name + ".weight"][g].transpose(1, 2))

        e = torch.tanh(lin("enc.2", torch.tanh(lin("enc.0", X))))
        gi = torch.baddbmm(W["gru.bias_ih"][g].unsqueeze(1), e, W["gru.weight_ih"][g].transpose(1, 2))
        gh = torch.baddbmm(W["gru.bias_hh"][g].unsqueeze(1), H, W["gru.weight_hh"][g].transpose(1, 2))
        ir, iz, inn = gi.chunk(3, -1)
        hr, hz, hn = gh.chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        h = (1 - z) * torch.tanh(inn + r * hn) + z * H
        logits = lin("actor", h)
        if self.hyper:
            b = X[..., self.hyper]
            u = torch.bmm(h, W["hyp_w.weight"][g].transpose(1, 2)).unflatten(-1, (len(self.hyper), -1))
            logits = logits + (b.unsqueeze(-1) * u).sum(-2) + lin("hyp_c", b)
        return logits.masked_fill(~M, -1e9), h

    def act(self, reqs):
        """reqs: [(w, i, seat, member, fresh, x, mask)] -> actions in the same order."""
        torch = self.torch
        groups = {}
        for j, r in enumerate(reqs):
            groups.setdefault(r[3], []).append(j)
        members = list(groups)
        G, Bm = len(members), max(len(v) for v in groups.values())
        D, A = len(reqs[0][5]), len(reqs[0][6])
        X = np.zeros((G, Bm, D), np.float32)
        M = np.ones((G, Bm, A), bool)
        H = torch.zeros(G, Bm, self.hdim, device=self.dev)
        for gi, mb in enumerate(members):
            for k, j in enumerate(groups[mb]):
                X[gi, k], M[gi, k] = reqs[j][5], reqs[j][6]
                if not reqs[j][4]:
                    H[gi, k] = self.hidden[reqs[j][:3]]
        g = torch.tensor([self.row[mb] for mb in members], device=self.dev)
        with torch.no_grad():
            logits, Hn = self.forward(g, torch.from_numpy(X).to(self.dev), H, torch.from_numpy(M).to(self.dev))
            if self.det:
                a = logits.argmax(-1)
            else:
                a = torch.multinomial(torch.softmax(logits.flatten(0, 1), -1), 1, generator=self.gen).view(G, Bm)
            a = a.cpu().numpy()
        out = [0] * len(reqs)
        for gi, mb in enumerate(members):
            for k, j in enumerate(groups[mb]):
                self.hidden[reqs[j][:3]] = Hn[gi, k]
                out[j] = int(a[gi, k])
                if self.log is not None:
                    self.log.append((reqs[j][:3], logits[gi, k].cpu()))
        return out


class VecEnv:
    def __init__(self, n_envs, n_procs, seed, env_kwargs, pool_kwargs, start="fork", opp_server=None):
        # opp_server (T-5894): pool opponents run batched in the learner; workers sample RemoteOpp stubs
        self.opp = opp_server
        if opp_server is not None:
            pool_kwargs = dict(pool_kwargs, remote=True)
        # "spawn" workers start from a fresh interpreter and so do not inherit the
        # learner's memory (e.g. a CUDA context) the way forked workers do.
        ctx = mp.get_context(start)
        per = np.array_split(np.arange(n_envs), n_procs)
        self.split = [len(p) for p in per]
        self.conns, self.procs = [], []
        for p in per:
            a, b = ctx.Pipe()
            pr = ctx.Process(target=_worker, args=(b, env_kwargs, [seed * 1000 + int(i) for i in p], pool_kwargs),
                             daemon=True)
            pr.start()
            self.conns.append(a)
            self.procs.append(pr)
        self.sent = set()

    def _serve(self):
        """Answer workers' opponent rounds until each sends its output."""
        outs = [None] * len(self.conns)
        live = list(range(len(self.conns)))
        while live:
            msgs = {w: self.conns[w].recv() for w in live}
            reqs = [(w,) + r for w, (kind, data) in msgs.items() if kind == "opp" for r in data]
            for w, (kind, data) in msgs.items():
                if kind == "out":
                    outs[w] = data
            live = [w for w, (kind, _) in msgs.items() if kind == "opp"]
            if reqs:
                acts = self.opp.act(reqs)
                k = 0
                for w in live:
                    n = len(msgs[w][1])
                    self.conns[w].send(acts[k:k + n])
                    k += n
        return outs

    def reset(self):
        if self.opp is not None:
            for c in self.conns:
                c.send(("reset_r", None))
            out = self._serve()
            return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        for c in self.conns:
            c.send(("reset", None))
        out = [c.recv() for c in self.conns]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def step(self, actions):
        if self.opp is not None:
            i = 0
            for c, k in zip(self.conns, self.split):
                c.send(("step_r", actions[i:i + k]))
                i += k
            out = self._serve()
            X = np.concatenate([np.stack(o[0]) for o in out])
            M = np.concatenate([np.stack(o[1]) for o in out])
            R = np.concatenate([np.array(o[2], np.float32) for o in out])
            D = np.concatenate([np.array(o[3]) for o in out])
            infos = [x for o in out for x in o[4] if x is not None]
            return X, M, R, D, infos
        i = 0
        for c, k in zip(self.conns, self.split):
            c.send(("step", actions[i:i + k]))
            i += k
        out = [c.recv() for c in self.conns]
        infos = [x for o in out for x in o[4]]
        return (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]),
                np.concatenate([o[2] for o in out]), np.concatenate([o[3] for o in out]), infos)

    def sync(self, pool):
        if self.opp is not None:
            self.opp.sync(pool)
        meta = [(m[0], m[2]) for m in pool.members]
        new = {m[0]: m[1] for m in pool.members if m[0] not in self.sent}
        self.sent |= set(new)
        for c in self.conns:
            c.send(("sync", (meta, new)))

    def close(self):
        for c in self.conns:
            c.send(("close", None))

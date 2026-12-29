"""VecEnv (figgie/rl/vec.py) over the C engine: one learner per game, heuristic seats drawn per episode from a pool.

Scripted bots run in C. PPO_REF seats are external: their turns are answered here by one batched forward. Env i is
seeded like VecEnv's env i (seed * 1000 + i). Opponent draws come from their own stream, so a run is not the same
game sequence as the Python env's; given the same opponents it is bit-identical (tests/test_c_env.py).
No PFSP self-play (p_sp must be 0).
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from .actions import N_ACTIONS
from .c_engine import BOT_KINDS, EXTERNAL, CEnv
from .rl.policy import load_net
from .rl.train import heur_name

PPO_REF = Path(__file__).resolve().parents[1] / "checkpoints/ppo_v2.pt"
LIFT_ACTIONS = (BID_FIRST, BID_LAST), (LIFT_FIRST, LIFT_LAST) = (1, 120), (249, 252)


def buys(action):
    """True for a bid or a lift, the two learner actions that count as a lift when they trade."""
    return any(lo <= action <= hi for lo, hi in LIFT_ACTIONS)


class RefNet:
    """The frozen PPO snapshot, batched, with one recurrent row per (env, seat)."""

    def __init__(self, path, n_envs, device, seed, deterministic):
        self.net = load_net(str(path)).to(device).eval()
        self.d, self.dev, self.det = self.net.config["obs_dim"], device, deterministic
        self.h = torch.zeros(n_envs, 4, self.net.state_dim, device=device)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(self, env_ids, seats, X, M):
        h = self.h[env_ids, seats]
        x = torch.from_numpy(X[:, :self.d]).to(self.dev)
        logits, _, h = self.net.step(x, h, torch.from_numpy(M).to(self.dev))
        self.h[env_ids, seats] = h
        if self.det:
            return logits.argmax(-1).tolist()
        return torch.multinomial(torch.softmax(logits, -1), 1, generator=self.gen)[:, 0].tolist()


class CVecEnv:
    def __init__(self, n_envs, seed, shaping, heur="tclean", opps=None, ref_path=PPO_REF, device="cpu",
                 ref_deterministic=False):
        """shaping = (beta, gamma, lift_alpha, reward_scale). opps fixes the three opponent names (parity tests)."""
        self.n, self.heur, self.opps = n_envs, heur, opps
        seeds = [seed * 1000 + i for i in range(n_envs)]
        self.envs = [CEnv(shaping=shaping) for _ in seeds]
        for e, s in zip(self.envs, seeds):
            e.seed(s)
        self.opp_rng = [random.Random(f"opp:{s}") for s in seeds]
        self.ref = RefNet(ref_path, n_envs, torch.device(device), seed, ref_deterministic)
        self.seat, self.names, self.lifts = [0] * n_envs, [None] * n_envs, [0] * n_envs

    def _start(self, i):
        rng = self.opp_rng[i]
        names = list(self.opps) if self.opps else [heur_name(rng, self.heur) for _ in range(3)]
        e = self.envs[i]
        e.start_episode([EXTERNAL if n == "PPO_REF" else BOT_KINDS[n] for n in names],
                        [rng.getrandbits(32) for _ in names])
        self.names[i], self.seat[i], self.lifts[i] = names, e.learner(), 0
        self.ref.h[i] = 0

    def _drive(self, todo):
        """Advance every env in todo to the learner's next turn (or its game's end)."""
        while todo:
            ids, seats, X, M, left = [], [], [], [], []
            for i in todo:
                e = self.envs[i]
                p = e.advance()
                if p < 0 or p == self.seat[i]:
                    continue
                x, m, _ = e.observe(p)
                ids.append(i), seats.append(p), X.append(x.copy()), M.append(m.copy()), left.append(i)
            if ids:
                for i, a in zip(ids, self.ref.act(ids, seats, np.stack(X), np.stack(M))):
                    self.envs[i].turn(a)
            todo = left

    def _info(self, i):
        e, me = self.envs[i], self.seat[i]
        profits = [float(p) for p in e.settle()]
        return dict(profit=profits[me], win=profits[me] == max(profits), lifts=self.lifts[i],
                    opp_ids=[("heur", n) for n in self.names[i]],
                    opp_profits=[profits[p] for p in range(4) if p != me], trades=int(e.state()["n_trades"]))

    def reset(self):
        for i in range(self.n):
            self._start(i)
        self._drive(list(range(self.n)))
        out = [e.observe(s) for e, s in zip(self.envs, self.seat)]
        return np.stack([o[0].copy() for o in out]), np.stack([o[1].copy() for o in out])

    def step(self, actions):
        X = np.zeros((self.n, self.envs[0].obs.size), np.float32)
        M = np.zeros((self.n, N_ACTIONS), np.bool_)
        R, D, infos = np.zeros(self.n, np.float32), np.zeros(self.n, np.bool_), []
        for i, a in enumerate(actions):
            e, a = self.envs[i], int(a)
            e.turn(a)
            if buys(a) and any(t[3] == self.seat[i] for t in e.trades()):
                self.lifts[i] += 1
        self._drive(list(range(self.n)))
        ended = [i for i, e in enumerate(self.envs) if e.peek() < 0]
        for i in ended:
            R[i], D[i] = self.envs[i].final_reward(self.seat[i]), True
            infos.append(self._info(i))
            self._start(i)
        self._drive(ended)
        for i, e in enumerate(self.envs):
            x, m, r = e.observe(self.seat[i])
            X[i], M[i] = x, m
            if not D[i]:
                R[i] = r
        return X, M, R, D, infos

    def sync(self, pool):
        assert pool.p_sp == 0, "CVecEnv has no self-play seats"

    def close(self):
        self.envs = []

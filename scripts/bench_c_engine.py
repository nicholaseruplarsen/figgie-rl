"""C vs Python throughput on identical deals: python -m scripts.bench_c_engine

scripted  all four seats are scripted bots (engine.play); one unit is one player turn.
env       FiggieEnv against three scripted bots, 85-d obs, 257 mask, shaped reward; one unit is one learner step.
          Python picks random legal actions and records them; C replays the same actions on the same seeds, and the
          last observations are compared, so both sides did exactly the same work.
"""
from __future__ import annotations

import argparse
import os
import random
from time import perf_counter

import numpy as np

from figgie import engine
from figgie.agents import registry
from figgie.c_engine import BOT_KINDS, CEnv, CFiggieVec
from figgie.rl.env import FiggieEnv
from figgie.rl.neon_belief import TABLES

TABLE_NAMES = ("T_eval", "T_heldout")          # Legacy and Unseen: all seats scripted


def scripted(deals):
    for table in TABLE_NAMES:
        names = ["Bayesian"] + TABLES[table]
        t = perf_counter()
        py = [engine.play([registry.make(n, seed=d * 10 + i) for i, n in enumerate(names)], seed=d).profits
              for d in range(deals)]
        t_py = perf_counter() - t
        env, kinds = CEnv(), [BOT_KINDS[n] for n in names]
        t = perf_counter()
        cc = []
        for d in range(deals):
            env.start_play(d, kinds, [d * 10 + i for i in range(4)])
            env.advance()
            cc.append(env.settle())
        t_c = perf_counter() - t
        assert np.array_equal(np.array(py), np.array(cc))
        turns = deals * 960
        print(f"scripted {table:10s} {turns:>9,} turns  python {turns / t_py:>10,.0f}/s  "
              f"C {turns / t_c:>12,.0f}/s  x{t_py / t_c:.0f}", flush=True)


def python_env(table, n, episodes, seed):
    names = TABLES[table]
    envs = []
    for i in range(n):
        env = FiggieEnv(None, seed=seed + i, flow=True)

        def opponents(_rng, env=env):
            twin = env.game_seed
            return names, [registry.make(a, seed=twin * 10 + k) for k, a in enumerate(names)]

        env.sample_opps = opponents
        envs.append(env)

    def reset(env):
        twin = random.Random()
        twin.setstate(env.rng.getstate())
        env.game_seed = twin.getrandbits(48)
        return env.reset()

    rng = np.random.default_rng(0)
    actions = np.zeros((240 * episodes, n), np.int32)
    elapsed = 0.0
    t0 = perf_counter()
    current = [reset(e) for e in envs]
    elapsed += perf_counter() - t0
    for step in range(240 * episodes):
        for i, env in enumerate(envs):
            actions[step, i] = rng.choice(np.flatnonzero(current[i][1]))
            t0 = perf_counter()                               # action choice is not part of the environment
            f, m, _, done, _ = env.step(int(actions[step, i]))
            current[i] = reset(env) if done else (f, m)
            elapsed += perf_counter() - t0
    return actions, np.stack([c[0] for c in current]), elapsed


def env(episodes, n=16, repeats=5):
    for table in TABLE_NAMES:
        actions, last, t_py = python_env(table, n, episodes, seed=5)
        best = float("inf")
        for _ in range(repeats):
            vec = CFiggieVec(n, opponents=TABLES[table], seed=5)
            t = perf_counter()
            vec.reset()
            for a in actions:
                vec.step(a)
            best = min(best, perf_counter() - t)
            assert vec.observations.tobytes() == last.tobytes()
            vec.close()
        steps = actions.size
        print(f"env      {table:10s} {steps:>9,} steps  python {steps / t_py:>10,.0f}/s  "
              f"C {steps / best:>12,.0f}/s  x{t_py / best:.0f}  (1 thread, {n} envs)", flush=True)


def scaling(n=1024, steps=300):
    """Random legal actions picked outside the timer: C step throughput by thread count."""
    for table in (None, "T_eval", "T_heldout"):
        for threads in sorted({1, 2, 4, os.cpu_count()}):
            vec = CFiggieVec(n, opponents=None if table is None else TABLES[table], seed=0, threads=threads)
            vec.reset()
            rng = np.random.default_rng(0)
            elapsed = 0.0
            for _ in range(steps):
                m = vec.action_masks
                actions = (rng.random(m.shape, np.float32) * m).argmax(1)
                t = perf_counter()
                vec.step(actions)
                elapsed += perf_counter() - t
            print(f"vec      {table or 'self-play':10s} {threads:>2} threads  {n * steps / elapsed:>12,.0f} steps/s",
                  flush=True)
            vec.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--only", choices=("scripted", "env", "scaling"))
    a = ap.parse_args()
    print(f"cpus {os.cpu_count()}, load {os.getloadavg()[0]:.1f}")
    if a.only in (None, "scripted"):
        scripted(a.deals)
    if a.only in (None, "env"):
        env(a.episodes)
    if a.only in (None, "scaling"):
        scaling()

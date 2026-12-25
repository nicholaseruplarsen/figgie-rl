"""CVecEnv against the Python FiggieEnv: same observations, masks, rewards, terminals and profits, bit for bit."""
import numpy as np
import pytest

from figgie.c_env import CVecEnv
from figgie.rl import neon_belief as nb
from figgie.rl.env import FiggieEnv

SHAPING = (0.5, 0.995, 0.1, 0.1)


@pytest.mark.parametrize("table", ["T_eval", "T_heldout"])
def test_parity_with_FiggieEnv_for_fixed_scripted_opponents(table):
    names, n, seed, episodes = nb.TABLES[table], 4, 7, 5
    vec = CVecEnv(n, seed, SHAPING, opps=names)
    refs = [FiggieEnv(None, seed=seed * 1000 + i, beta=SHAPING[0], gamma=SHAPING[1], lift_alpha=SHAPING[2],
                      reward_scale=SHAPING[3], flow=True) for i in range(n)]

    def reset(i):
        env, rng = refs[i], vec.opp_rng[i]

        def sample(_env_rng):           # replays the opponent stream the C env has already drawn for this episode
            state = rng.getstate()
            rng.setstate(before[i])
            seeds = [rng.getrandbits(32) for _ in names]
            rng.setstate(state)
            return names, [nb.make_opp(a, seed=s) for a, s in zip(names, seeds)]

        env.sample_opps = sample
        return env.reset()

    before = [r.getstate() for r in vec.opp_rng]
    X, M = vec.reset()
    cur = [reset(i) for i in range(n)]
    act, finished, lifts = np.random.default_rng(0), 0, 0
    R, D = np.zeros(n, np.float32), np.zeros(n, bool)
    while finished < n * episodes:
        for i in range(n):
            assert np.array_equal(X[i], cur[i][0]) and np.array_equal(M[i], cur[i][1])
        a = [int(act.choice(np.flatnonzero(M[i]))) for i in range(n)]
        before = [r.getstate() for r in vec.opp_rng]
        X, M, R, D, infos = vec.step(a)
        infos = iter(infos)
        for i in range(n):
            f, m, r, d, info = refs[i].step(a[i])
            assert R[i] == np.float32(r) and D[i] == d
            if d:
                got = next(infos)
                assert (got["profit"], got["lifts"], got["opp_profits"]) == (info["profit"], info["lifts"],
                                                                            info["opp_profits"])
                finished, lifts = finished + 1, lifts + info["lifts"]
                cur[i] = reset(i)
            else:
                cur[i] = (f, m)
    assert lifts > 0

"""T-5894: split one env worker's step time into engine, heuristic opponents, pool-net opponents, featurizer
and the exogenous belief encoder, with cProfile on CPU (one process, like a VecEnv worker).

usage: python scripts/t5894_envprof.py --arm base_cc --hidden 1024 --steps 3000 --out results/profile/envprof_base_1024.json
"""
from __future__ import annotations

import argparse
import cProfile
import json
import os
import pstats
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.actions import legal_mask  # noqa: E402,F401
from figgie.rl.env import FiggieEnv  # noqa: E402
from figgie.rl.features import obs_dim  # noqa: E402
from figgie.rl.policy import ActorCritic  # noqa: E402
from figgie.rl.train import Pool  # noqa: E402
from t5894_profile import ARMS  # noqa: E402

BUCKETS = {   # cumulative time of these functions (they nest, so buckets overlap and are reported separately)
    "policy_agent_act": ("policy.py", "act"),
    "exog_encoder_step": ("neon_e2b_feats.py", "_step_encoder"),
    "flow_featurizer_call": ("features.py", "__call__"),
    "gru_forward": ("rnn.py", "forward"),
    "legal_mask": ("actions.py", "legal_mask"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base_cc")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--p-sp", type=float, default=0.3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--remote", action="store_true",
                    help="pool opponents as RemoteOpp requests answered by a random legal action (the worker's CPU share "
                         "under the batched path, without any net)")
    a = ap.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(1)
    spec = ARMS[a.arm]
    flow = spec["flow"]
    net = ActorCritic("gru", obs_dim=obs_dim(flow), hidden=a.hidden, feat=flow if isinstance(flow, str) else None,
                      hyper=spec.get("hyper")).eval()
    pool = Pool(p_sp=a.p_sp, net_config=net.config, remote=a.remote)
    for _ in range(8):
        pool.add(net)
    env = FiggieEnv(pool.sampler(), seed=11, beta=0.5, gamma=0.995, lift_alpha=0.1, flow=flow)
    rng = np.random.default_rng(0)
    rr = np.random.default_rng(1)

    def serve(res, reply):
        while res[0] == "opp":
            res = reply(int(rr.choice(np.flatnonzero(res[1][4]))))
        return res[1]

    def reset():
        return serve(env.reset_begin(), env.reset_reply) if a.remote else env.reset()

    def step(act):
        return serve(env.step_begin(act), env.opp_reply) if a.remote else env.step(act)

    f, m = reset()
    pr = cProfile.Profile()
    t0 = time.time()
    pr.enable()
    eps = 0
    for _ in range(a.steps):
        legal = np.flatnonzero(m)
        f, m, r, d, info = step(int(rng.choice(legal)))
        if d:
            eps += 1
            f, m = reset()
    pr.disable()
    wall = time.time() - t0
    st = pstats.Stats(pr)
    buckets = {k: 0.0 for k in BUCKETS}
    for (fn, _, name), (_, _, _, ct, _) in st.stats.items():
        for k, (file_end, fname) in BUCKETS.items():
            if fn.endswith(file_end) and name == fname:
                buckets[k] += ct
    top = sorted(((v[3], f"{Path(k[0]).name}:{k[1]}:{k[2]}") for k, v in st.stats.items()), reverse=True)[:25]
    res = dict(arm=a.arm, hidden=a.hidden, remote=a.remote, steps=a.steps, episodes=eps, wall_s=wall, ms_per_step=1000 * wall / a.steps,
               buckets_s=buckets, top_cumulative=[(round(t, 3), n) for t, n in top])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("arm", "hidden", "ms_per_step", "wall_s")} | {"buckets": {k: round(v, 2) for k, v in buckets.items()}}))


if __name__ == "__main__":
    main()

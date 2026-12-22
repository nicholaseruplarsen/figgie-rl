"""Record M2's decision-tick states on T_clean_rs with slot_pool, oracle and base_cc shadow-run on the same stream.

M2 (intact, deterministic) plays every deal; the shadow nets of the same seed and width read the same observations
through their own featurizers and keep their own GRU state, so at every tick we have each net's z (= GRU state) on
an identical history. Deals come from the fit block (wb_core.fit_deals), disjoint from the sealed eval block.

  python scripts/whitebox/record.py --deals 240 --procs 6 --out ~/scratch/2026-12-05/wb_states
Writes <out>/states_h{H}_s{S}.npz.
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_core as W  # noqa: E402

SHADOWS = ("slot_pool", "oracle", "base_cc")


def _rec_worker(job):
    from figgie.actions import decode, encode, legal_mask
    from figgie.agents.registry import make as make_agent
    from figgie.engine import play
    from figgie.rl.features import make_featurizer
    from figgie.rl.neon_belief import load_ppo_cached
    from neon_e2b_train_eval import seat_table
    hidden, seed, deals = job
    torch.set_num_threads(1)
    os.chdir(W.ROOT)
    m2 = W.build_net("m2_pool", hidden, seed)
    sh = {a: W.build_net(a, hidden, seed) for a in SHADOWS}
    ref = load_ppo_cached(W.PPO_REF)
    from figgie.rl.policy import PolicyAgent
    rows = {k: [] for k in ("deal", "tick", "goal", "x", "xo", "mask", "z_m2", "z_slot_pool", "z_oracle", "z_base_cc",
                            "act")}
    profits = []

    class Rec:
        name = "M2rec"

        def reset(self, obs):
            self.f_m2 = make_featurizer(m2.config["feat"])(obs)
            self.f_or = make_featurizer("oracle")(obs)
            self.h = m2.init_state(1)
            self.hs = {a: sh[a].init_state(1) for a in SHADOWS}

        @torch.no_grad()
        def act(self, obs):
            x = torch.from_numpy(self.f_m2(obs)).unsqueeze(0)
            xo = torch.from_numpy(self.f_or(obs)).unsqueeze(0)
            m = torch.from_numpy(legal_mask(obs)).unsqueeze(0)
            logits, _, self.h = m2.step(x, self.h, m)
            zs = {}
            for a in SHADOWS:
                xi = x if a == "slot_pool" else (xo if a == "oracle" else xo[:, :85])
                _, _, self.hs[a] = sh[a].step(xi, self.hs[a], m)
                zs[a] = self.hs[a][0].numpy().copy()
            a_i = int(logits.argmax(-1))
            rows["deal"].append(self.g)
            rows["tick"].append(obs.tick)
            rows["goal"].append(obs.game.goal)
            rows["x"].append(x[0].numpy().copy())
            rows["xo"].append(xo[0].numpy().copy())
            rows["mask"].append(m[0].numpy().copy())
            rows["z_m2"].append(self.h[0].numpy().copy())
            for a in SHADOWS:
                rows[f"z_{a}"].append(zs[a])
            rows["act"].append(a_i)
            return decode(a_i)

    for g in deals:
        seated = seat_table("T_clean_rs", g)
        ego = seated.index("EGO")
        agents = []
        for i, n in enumerate(seated):
            if n == "EGO":
                r = Rec()
                r.g = g
                agents.append(r)
            elif n == "PPO_REF":
                agents.append(PolicyAgent(ref, deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        res = play(agents, seed=1_000_000 + g)
        profits.append((g, float(res.profits[ego])))
    out = {k: np.array(v) for k, v in rows.items()}
    out["profit_deal"] = np.array(profits)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=240)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", default="512:301,512:303,512:305,512:307,128:307")
    a = ap.parse_args()
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    runs = [tuple(map(int, r.split(":"))) for r in a.runs.split(",")]
    jobs = []
    for h, s in runs:
        d = W.fit_deals(s, a.deals)
        jobs += [(h, s, d[i:i + 10]) for i in range(0, len(d), 10)]
    got: dict = {}
    with Pool(a.procs) as pool:
        for (h, s, _), r in zip(jobs, pool.imap(_rec_worker, jobs)):
            got.setdefault((h, s), []).append(r)
            print(f"h{h} s{s} +{len(r['profit_deal'])} deals", flush=True)
    for (h, s), parts in got.items():
        cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        for k in ("x", "xo", "z_m2", "z_slot_pool", "z_oracle", "z_base_cc"):
            cat[k] = cat[k].astype(np.float32)
        np.savez(out / f"states_h{h}_s{s}.npz", **cat)
        print(f"saved h{h} s{s}: {len(cat['tick'])} ticks", flush=True)


if __name__ == "__main__":
    main()

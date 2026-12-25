"""neon_e2b_train_eval.eval_ckpt_on_table on the C engine: the same deals, seating, bots and seeds, all games in step.

The evaluated net plays argmax. PPO_REF samples from its own per-seat generator, as PolicyAgent does; its forward is
batched here, so a draw can differ from the Python evaluator's when two probabilities round differently.
"""
from __future__ import annotations

from multiprocessing import get_context

import numpy as np
import torch

from .c_engine import BOT_KINDS, EXTERNAL, CEnv


@torch.no_grad()
def play_deals(net, ref, tables, deals):
    """tables[g] = the four seat names of deals[g] ("EGO", "PPO_REF" or a bot). Returns EGO's $ profit per deal."""
    envs, h, gens, ego = [], {}, {}, []
    for k, (g, seated) in enumerate(zip(deals, tables)):
        e = CEnv()
        kinds = [EXTERNAL if n in ("EGO", "PPO_REF") else BOT_KINDS[n] for n in seated]
        e.start_play(1_000_000 + g, kinds, [g * 10 + i for i in range(4)])
        envs.append(e)
        ego.append(seated.index("EGO"))
        for i, n in enumerate(seated):
            if n == "PPO_REF":
                gens[k, i] = torch.Generator().manual_seed(g * 10 + i)
    live = list(range(len(deals)))
    while live:
        asks = {"EGO": [], "PPO_REF": []}
        for k in live:
            p = envs[k].advance()
            if p >= 0:
                x, m, _ = envs[k].observe(p)
                asks[tables[k][p]].append((k, p, x.copy(), m.copy()))
        live = [r[0] for rows in asks.values() for r in rows]
        for name, rows in asks.items():
            if not rows:
                continue
            who = net if name == "EGO" else ref
            x = torch.from_numpy(np.stack([r[2] for r in rows])[:, :who.config["obs_dim"]])
            state = torch.cat([h.get((r[0], r[1]), who.init_state(1)) for r in rows])
            logits, _, state = who.step(x, state, torch.from_numpy(np.stack([r[3] for r in rows])))
            if name == "EGO":
                acts = logits.argmax(-1).tolist()
            else:
                probs = torch.softmax(logits, -1)
                acts = [int(torch.multinomial(probs[j:j + 1], 1, generator=gens[r[0], r[1]]))
                        for j, r in enumerate(rows)]
            for j, (r, a) in enumerate(zip(rows, acts)):
                h[r[0], r[1]] = state[j:j + 1]
                envs[r[0]].turn(a)
    return [float(e.settle()[s]) for e, s in zip(envs, ego)]


def _worker(job):
    ckpt, ref_path, tables, deals = job
    from .rl.policy import load_net

    torch.set_num_threads(1)
    return play_deals(load_net(ckpt), load_net(ref_path), tables, deals)


def eval_table(ckpt, ref_path, table_kind, deals, workers=4, chunk=250):
    """Profit per deal, in deal order."""
    from neon_e2b_train_eval import seat_table          # scripts/ is on sys.path for every runner

    jobs = [(str(ckpt), str(ref_path), [seat_table(table_kind, g) for g in deals[i:i + chunk]], deals[i:i + chunk])
            for i in range(0, len(deals), chunk)]
    with get_context("spawn").Pool(workers) as pool:
        return np.array([p for part in pool.map(_worker, jobs) for p in part], dtype=np.float64)

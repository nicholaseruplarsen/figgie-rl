"""neon_e2b_train_eval.eval_ckpt_on_table on the C engine: the same deals, seating, bots and seeds, all games in step.

The evaluated net plays argmax. PPO_REF samples from its own per-seat generator, as PolicyAgent does; its forward is
batched here, so a draw can differ from the Python evaluator's when two probabilities round differently.
"""
from __future__ import annotations

import time
from multiprocessing import get_context

import numpy as np
import torch

from .c_engine import BOT_KINDS, EXTERNAL, CEnv
from .engine import DECK_GOAL


IS_GOAL = np.eye(4, dtype=np.float32)[list(DECK_GOAL)]          # [deck, suit]


@torch.no_grad()
def play_deals(net, ref, tables, deals, belief=None, extra=None):
    """tables[g] = the four seat names of deals[g] ("EGO", "PPO_REF" or a bot). Returns EGO's $ profit per deal.

    extra, a dict, collects win (EGO's profit is the table's best) and trades per deal, and with belief = (weight,
    bias) of a deck head, EGO's per-turn goal NLL under that head and under card counting, and that head's top-suit
    probability, whether that suit is the goal, and the tick. Play is unaffected."""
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
            if extra is not None and belief is not None and name == "EGO":
                goal = torch.tensor([int(envs[r[0]].state()["goal"]) for r in rows])[:, None]
                deck = torch.softmax(state @ belief[0].T + belief[1], -1)
                for key, p in (("belief_nll", deck @ torch.from_numpy(IS_GOAL)), ("count_nll", x[:, 45:49])):
                    extra.setdefault(key, []).extend((-torch.log(p.gather(1, goal)[:, 0] + 1e-9)).tolist())
                conf, top = (deck @ torch.from_numpy(IS_GOAL)).max(-1)
                extra.setdefault("belief_conf", []).extend(conf.tolist())
                extra.setdefault("belief_hit", []).extend((top == goal[:, 0]).tolist())
                extra.setdefault("belief_tick", []).extend(int(envs[r[0]].state()["tick"]) for r in rows)
            for j, (r, a) in enumerate(zip(rows, acts)):
                h[r[0], r[1]] = state[j:j + 1]
                envs[r[0]].turn(a)
    out = []
    for e, s in zip(envs, ego):
        profits = e.settle()
        out.append(float(profits[s]))
        if extra is not None:
            extra.setdefault("win", []).append(bool(profits[s] == profits.max()))
            extra.setdefault("trades", []).append(int(e.state()["n_trades"]))
    return out


DEV_NAMES = {"T_clean_rs": "matched", "T_eval": "legacy", "T_heldout": "unseen"}


def dev_eval(net, ref, deals, belief=None):
    """In-process eval of a live net on the dev deals: eval/*, belief/info_gain_unseen_bits, market/dev_*.
    Leaves torch's global CPU generator where it was."""
    from neon_e2b_train_eval import seat_table

    row, t0 = {}, time.time()
    with torch.random.fork_rng(devices=[]):
        for kind, name in DEV_NAMES.items():
            extra = {}
            profit = play_deals(net, ref, [seat_table(kind, g) for g in deals], deals, belief, extra)
            row[f"eval/{name}_profit"] = float(np.mean(profit))
            row[f"eval/{name}_win"] = float(np.mean(extra["win"]))
            row[f"market/dev_{name}_trades_per_game"] = float(np.mean(extra["trades"]))
            if belief is not None and name == "unseen":
                row["belief/info_gain_unseen_bits"] = float(
                    (np.mean(extra["count_nll"]) - np.mean(extra["belief_nll"])) / np.log(2))
    row["perf/eval_s"] = time.time() - t0
    return row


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

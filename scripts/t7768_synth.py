"""Made-up run files with the shape of the real ones, to test the scorer, the figure and the result binding.

  python scripts/t7768_synth.py OUT [BLOCKS]     every number is random. Nothing here is a Figgie result."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7768_core as C  # noqa: E402

LEVEL = dict(slot_pool=(21, 10, 5), slots_wm=(21, 10, 6), slots_wm_shuf=(20, 10, 5), slots_wm_plan=(18, 9, 5), slots_wm_shuf_plan=(17, 8, 4),
             m2_pool=(32, 6, 4), hyper_wm=(31, 6, 4), hyper_wm_shuf=(31, 6, 4), hyper_wm_plan=(28, 5, 4))


def synth(blocks="ABC", seed=0):
    r = random.Random(seed)
    evals, trains, checks = [], [], []
    prov = lambda: dict(commit="synthetic")     # noqa: E731
    deal = {(s, t): [r.gauss(0, 60) for _ in range(n)] for s in C.SEEDS for t, n in C.DEALS.items()}
    for b in blocks:
        arms, seeds = C.BLOCKS[b]
        for s in seeds:
            for m in C.FAMILY["hyper" if b == "B" else "slots"]:
                net = r.gauss(0, 2)
                e = dict(model=m, seed=s, smoke=False, provenance=prov(), ckpt_sha256=f"{C.PLANS.get(m, m)}{s}", base=C.EVAL_BASE,
                         profit={t: [round(x + r.gauss(LEVEL[m][i] + net, 30)) for x in deal[(s, t)]] for i, t in enumerate(C.TABLES)})
                evals.append(e | (dict(parity=[20, 20]) if m.endswith("_pool") else {}))
            for a in arms:
                k = 0.0 if a.endswith("_shuf") else 0.3
                trains.append(dict(arm=a, seed=s, smoke=False, provenance=prov(), updates=C.UPDATES, final_sha256=f"{a}{s}",
                                   train=[dict(update=u, profit=20 - 15 * 0.99 ** (u / 3) + r.gauss(0, 5), ent=2 - u / 1000, vf=1.0, ev=0.3, wm=1 - k,
                                               wm_obs_skill=k, wm_rew_skill=k / 3, wm_lat_skill=k, **(dict(bank_kl50=1 / u) if u % 50 == 0 else {}))
                                          for u in range(1, C.UPDATES + 1)],
                                   evals=[dict(update=u, kl=None if not u else 5 / u, ent=1.5, vf=1.0, ev=0.3,
                                               deals=[r.gauss(20 + u / 200, 60) for _ in range(200)]) for u in range(0, C.UPDATES + 1, 250)]))
                checks.append(dict(arm=a, seed=s, smoke=False, provenance=prov(), tables={
                    t: dict(quotes=[k] * 8, prints=[k] * 8, flow=[k] * 8, latent=k) for t in C.TABLES}))
    return evals, trains, checks


def dump(out, evals, trains, checks):
    for rows, name in ((evals, lambda e: f"eval/{e['model']}_s{e['seed']}.json"), (trains, lambda t: f"train/{t['arm']}_s{t['seed']}/result.json"),
                       (checks, lambda c: f"wmcheck/{c['arm']}_s{c['seed']}.json")):
        for x in rows:
            f = Path(out) / name(x)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(x))


if __name__ == "__main__":
    dump(sys.argv[1], *synth(*sys.argv[2:3]))

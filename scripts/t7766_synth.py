"""Made-up run files with the shape of the real ones, to test the scorer, the figure and the result binding.

  python scripts/t7766_synth.py OUT      every number is random. Nothing here is a Figgie result."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7766_core as C  # noqa: E402

LEVEL = dict(slot_pool=(20, 10, 5), m2_pool=(30, 6, 4), ungated=(26, 8, 4), gated=(26, 10, 5), gated_temper=(26, 10, 5), gated_placebo=(21, 10, 5))


def synth(seed=0):
    r = random.Random(seed)
    prov = dict(commit="synthetic")
    evals, trains, blind = [], [], []
    for s in C.SEEDS:
        deal = {t: [r.gauss(0, 60) for _ in range(n)] for t, n in C.DEALS.items()}
        for m in C.MODELS:
            e = dict(model=m, seed=s, smoke=False, provenance=prov, ckpt_sha256=f"{m}{s}", base=C.EVAL_BASE,
                     profit={t: [round(x + r.gauss(LEVEL[m][i], 30)) for x in deal[t]] for i, t in enumerate(C.DEALS)})
            evals.append(e | (dict(parity=[20, 20]) if m in C.COMPARATORS else {}))
        for a in C.ARMS:
            trains.append(dict(arm=a, seed=s, smoke=False, provenance=prov, updates=1000, base_frozen=True, final_sha256=f"{a}{s}",
                               train=[dict(update=u, profit=20 + r.gauss(0, 5), ent=2 - u / 1000, vf=1.0, ev=0.3) for u in range(1, 1001)],
                               evals=[dict(update=u, kl=None if not u else 5 / u, ent=1.5, vf=1.0, ev=0.3,
                                           deals=[r.gauss(20 + u / 200, 60) for _ in range(200)]) for u in range(0, 1001, C.EVERY)]))
        blind.append(dict(seed=s, smoke=False, provenance=prov, tables={t: {k: [r.gauss(c, 0.2) for _ in range(C.GOALBLIND_DEALS[1])] for k, c in dict(
            gate=.4, p_enc=.5, p_hand=.4, p_placebo=.25, p_temper=.5, bits_enc=-1.2, bits_hand=-1.4, bits_placebo=-3, bits_temper=-1.2).items()} for t in C.DEALS}))
    return evals, trains, blind


if __name__ == "__main__":
    out = Path(sys.argv[1])
    ev, tr, bl = synth()
    for rows, name in ((ev, lambda e: f"eval/{e['model']}_s{e['seed']}.json"), (tr, lambda t: f"train/{t['arm']}_s{t['seed']}/result.json"),
                       (bl, lambda b: f"goalblind/s{b['seed']}.json")):
        for x in rows:
            f = out / name(x)
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(x))

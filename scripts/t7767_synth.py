"""Made-up run files with the shape of the real ones, to test the scorer, the figure and the result binding.

  python scripts/t7767_synth.py OUT [HORIZON]      every number is random. Nothing here is a Figgie result."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7767_core as C  # noqa: E402

TOP = dict(base_cc=12, slot_pool=26, m2_pool=36, oracle=120)


def write_all(out, H=3000, seed=0):
    r, prov = random.Random(seed), dict(commit="synthetic", host="none")
    level = lambda m, u: TOP[m] * (1 - (1 + u / 250) ** -0.7)       # noqa: E731

    def put(name, obj):
        f = Path(out) / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(obj if isinstance(obj, str) else json.dumps(obj))
    put("horizon.json", dict(horizon=min(H, C.INTERIM_MAX), progress=[H] * 8, provenance=prov))
    ups = [u for u in (C.START, C.INTERIM_MAX, H) if u <= H]
    for m in C.ARMS:
        for upto in {min(H, C.INTERIM_MAX), H}:
            us = C.points_to_curve(upto)
            put(f"probe/{m}_u{upto}.json", dict(arm=m, upto=upto, smoke=False, provenance=prov, cross_seed_kl=[[u, 0.5] for u in us], runs={str(s): dict(
                kl=[[a, b, 40 / (a + 250) * ((a - b) / 250) * r.uniform(.8, 1.2)] for a in us for b in us if a > b], late_kl=[], self_kl=0.0,
                bank_entropy=[], sha={str(u): f"{m}{s}{u}" for u in us}) for s in C.SEEDS}))
        for s in C.SEEDS:
            n = f"{m}_s{s}"
            put(f"train/{n}/provenance.json", dict(prov, smoke=False, hosts=["none"]))
            put(f"train/{n}/train_log.jsonl", "".join(json.dumps(dict(update=u, sec=9.0, profit=level(m, u) + r.gauss(0, 8), ent=3.4 + math.exp(-u / 800),
                                                                      vf=0.4 + math.exp(-u / 500), ev=0.5)) + "\n" for u in range(1, H + 1)))

            def ev(u, kind, t, lo, k, mu):
                put(f"eval/{n}_u{u}_{kind}_{t}.json", dict(run=n, arm=m, seed=s, update=u, kind=kind, table=t, deals=[lo, k], smoke=False, provenance=prov,
                                                           ckpt_sha256=f"{m}{s}{u}", repeat=[8, 8], profit=[round(r.gauss(mu, 60)) for _ in range(k)]))
            for u in C.points_to_curve(H):
                ev(u, "curve", "T_clean_rs", *C.CURVE_DEALS, level(m, u))
            for u in ups:
                for i, t in enumerate(C.TABLES):
                    ev(u, "primary", t, C.eval_deals(s)[0], C.N_DEALS, level(m, u) / (1 + i))
                if m == "oracle":
                    ev(u, "placebo", "T_clean_rs", C.eval_deals(s)[0], C.N_DEALS, -40)


if __name__ == "__main__":
    write_all(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)

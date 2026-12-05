"""Analysis 2: live paired-deal causal ablations of M2 on the sealed confirm deals.

Every condition plays the same deals, seats and opponent seeds as the sealed evaluation (wb_core._worker), so the
intact M2, slot_pool, base_cc and oracle profits are the sealed result.json arrays (bit-exact under torch 2.6.0, which
`check` re-verifies on a sample) and every ablation is paired with them deal by deal.

  python scripts/whitebox/ablate.py run --phase core --procs 6
  python scripts/whitebox/ablate.py check
  python scripts/whitebox/ablate.py summary
Raw per-deal profits: results/t5894/whitebox/ablations/<h>_<seed>_<table>_<spec>.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_core as W  # noqa: E402

ADIR = W.OUT / "ablations"
CORE = ["mean_hyp_w", "no_hyp_w", "mean_hyper", "mean_hyp_c"]          # lean scope (Geoff/Jarvis Option 1)
DEFERRED = ["no_hyp_c", "no_hyper"]
N_LEAN = 200
ZERO = ["no_hyp_w", "no_hyp_c", "no_hyper"]
SHIFT = ["mean_hyp_w", "no_hyp_w"]
LADDER = ([f"m:rank:{r}" for r in (1, 4, 32)] + [f"m:slot:{g}" for g in W.SLOT_GROUPS]
          + ["m:neur_top:64", "m:neur_rand:64"])
PHASES = {
    # (hidden, seeds, tables, specs, n_deals); 200 paired deals (lean single-process run on wsl2,
    # Option 1); ladder and h128 deferred to compute-01.
    "core": [(512, W.SEEDS, ["T_clean_rs"], CORE, 200)],
    "shift": [(512, W.SEEDS, ["T_eval", "T_heldout"], SHIFT, 200)],
    "h128": [(128, (307,), ["T_clean_rs", "T_eval", "T_heldout"], SHIFT, 200)],
    "ladder": [(512, W.SEEDS, ["T_clean_rs"], LADDER, 150)],
    "graft": [(512, W.SEEDS, ["T_clean_rs"], ["mgraft:plain", "mgraft:sym"], 200)],
    "graft_shift": [(512, W.SEEDS, ["T_eval"], ["mgraft:sym"], 200)],
}


def aux_path(hidden, seed, spec):
    if spec.startswith("mgraft:"):
        return str(W.OUT / "grafts" / f"graft_{spec.split(':')[1]}_h{hidden}_s{seed}.pt")
    if spec.startswith("mean_") or spec.startswith("m:"):
        return str(W.OUT / f"ablation_aux_h{hidden}_s{seed}.pt")
    return None


def fname(hidden, seed, table, spec):
    return ADIR / f"h{hidden}_s{seed}_{table}_{spec.replace(':', '-')}.json"


def cmd_run(a):
    ADIR.mkdir(parents=True, exist_ok=True)
    conds = []
    for ph in a.phase.split(","):
        for hidden, seeds, tables, specs, n in PHASES[ph]:
            for spec in specs:
                if a.only and not any(spec.startswith(o) for o in a.only.split(",")):
                    continue
                for seed in seeds:
                    if a.seeds and seed not in [int(v) for v in a.seeds.split(",")]:
                        continue
                    for t in tables:
                        if not fname(hidden, seed, t, spec).exists():
                            conds.append((("m2_pool", hidden, seed, spec, aux_path(hidden, seed, spec)), t,
                                          W.eval_deals(seed, n)))
    print(f"{len(conds)} conditions", flush=True)
    for i in range(0, len(conds), a.batch):          # write as we go so a restart resumes
        got = W.run_jobs(conds[i:i + a.batch], a.procs, chunk=25)
        for (key, t), v in got.items():
            _, hidden, seed, spec, _ = key
            deals = W.eval_deals(seed, len(v))
            fname(hidden, seed, t, spec).write_text(json.dumps(dict(hidden=hidden, seed=seed, table=t, spec=spec,
                                                                    deals=[deals[0], deals[-1]], profit=v.tolist())))
            print(f"h{hidden} s{seed} {t} {spec}: {v.mean():+.2f}", flush=True)


def cmd_check(a):
    """Re-run intact M2 on a sample of sealed deals per seed and table; every profit must match result.json."""
    conds = [(("m2_pool", h, s, "intact", None), t, W.eval_deals(s, 1000)[::50]) for h, s in
             [(512, s) for s in W.SEEDS] + [(128, 307)] for t in ("T_clean_rs", "T_eval", "T_heldout")]
    got = W.run_jobs(conds, a.procs, chunk=10)
    rep = {}
    for (key, t), v in got.items():
        sealed = np.array(W.sealed("m2_pool", key[1], key[2])["profit"][t])[::50]
        rep[f"h{key[1]}_s{key[2]}_{t}"] = dict(n=len(v), match=int((v == sealed).sum()))
    (W.OUT / "repro_check.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


def load(hidden, seed, table, spec, n=None):
    if spec == "intact":
        p = np.array(W.sealed("m2_pool", hidden, seed)["profit"][table])
    elif spec in ("slot_pool", "base_cc", "oracle", "raw_exog_pool", "raw_bneck16_pool", "oracle_placebo"):
        p = np.array(W.sealed(spec, hidden, seed)["profit"][table])
    else:
        f = fname(hidden, seed, table, spec)
        if not f.exists():
            return None
        p = np.array(json.loads(f.read_text())["profit"])
    return p if n is None else p[:n]


def contrast(hidden, seeds, table, a_spec, b_spec, n_cap=None):
    """Paired a - b per seed (deals both have) and across seeds: mean of seed means +- 95% t (df = seeds - 1)."""
    per = {}
    for s in seeds:
        a, b = load(hidden, s, table, a_spec, n_cap), load(hidden, s, table, b_spec, n_cap)
        if a is None or b is None:
            continue
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        m, hw = W.t_ci(d)
        per[s] = dict(n=n, mean=round(m, 3), ci95=round(hw, 3), a=round(float(a[:n].mean()), 3),
                      b=round(float(b[:n].mean()), 3))
    if not per:
        return None
    means = np.array([v["mean"] for v in per.values()])
    m, hw = W.t_ci(means) if len(means) > 1 else (float(means[0]), float("nan"))
    return dict(mean=round(m, 3), ci95=round(hw, 3), n_seeds=len(per), per_seed=per)


def cmd_summary(a):
    out = {}
    tables = ("T_clean_rs", "T_eval", "T_heldout")
    specs = CORE + LADDER + ["mgraft:plain", "mgraft:sym"]
    for h, seeds in ((512, W.SEEDS), (128, (307,))):
        for t in tables:
            for s in specs + ["slot_pool", "base_cc", "oracle"]:
                for ref in ("intact", "slot_pool"):
                    if s == ref:
                        continue
                    c = contrast(h, seeds, t, s, ref, N_LEAN)   # every contrast on the same first 200 deals
                    if c:
                        out[f"h{h}|{t}|{s}-{ref}"] = c
            # sealed arms on every sealed deal (reference for the 200-deal subset above)
            for s in ["slot_pool", "base_cc", "oracle"]:
                c = contrast(h, seeds, t, s, "intact")
                if c:
                    out[f"h{h}|{t}|{s}-intact@sealed_all"] = c
            # absolute means per spec (pooled over seeds, same deals)
            for s in ["intact"] + specs + ["slot_pool", "base_cc", "oracle"]:
                vals = [load(h, sd, t, s, N_LEAN) for sd in seeds]
                if all(v is not None for v in vals):
                    sm = [float(v.mean()) for v in vals]
                    out[f"h{h}|{t}|{s}|abs"] = dict(mean=round(float(np.mean(sm)), 3), per_seed=[round(x, 3) for x in sm],
                                                    n_deals=[len(v) for v in vals])
    (W.OUT / "metrics_ablate.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if "|abs" not in k:
            print(f"{k:55s} {v['mean']:+8.2f} ± {v['ci95']:.2f}  ({v['n_seeds']} seeds)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--phase", default="core")
    r.add_argument("--procs", type=int, default=1)
    r.add_argument("--batch", type=int, default=6)
    r.add_argument("--seeds", default="", help="comma list of seeds to run")
    r.add_argument("--only", default="", help="comma list of spec prefixes to run (e.g. no_)")
    c = sub.add_parser("check")
    c.add_argument("--procs", type=int, default=1)
    sub.add_parser("summary")
    a = ap.parse_args()
    {"run": cmd_run, "check": cmd_check, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()

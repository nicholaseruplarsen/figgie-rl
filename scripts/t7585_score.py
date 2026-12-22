"""Score the T-7585 runs against results/t7585/PREREG.md (seal f0e2f5e, amendment 1 of 2026-12-18).

Every file is checked against its sealed recipe before any profit is used. One mismatch stops the scorer and no number
is printed. A field missing from result.json is read from the run's recorded config (rsrun_*/run.json), then, for the
saved comparators only, from results/t7585/comparator_recipe.json. A field found nowhere is refused.

Each contrast is a per-seed paired difference of mean profit on the same deals, with 90% and 95% t intervals over
seeds. A hit is the observed seed mean inside the sealed interval. Winkler interval score at alpha 0.1.

  python scripts/t7585_score.py --new RUNS [--fresh results/t7585/fresh] [--only fresh|development]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "results/t5894/confirm_optA"
STAGEB = ROOT / "results/unseen_adapt/stageB"
MANIFEST = ROOT / "results/t7585/comparator_recipe.json"
TQ = {0.90: {3: 2.3534, 7: 1.8946}, 0.95: {3: 3.1824, 7: 2.3646}}      # two-sided t quantiles by df = n - 1
SEAL = {"A1": (1.0, -2.5, 4.5), "A2": (1.0, -2.5, 4.5), "A3": (2.0, -1.5, 5.5), "A4": (-1.5, -6.0, 3.0),
        "B1": (3.0, -2.0, 8.0), "B2": (2.0, -4.0, 8.0), "B3": (4.0, -5.0, 13.0), "B4": (18.0, 6.0, 30.0),
        "B5": (-1.0, -8.0, 6.0), "B6": (1.0, -9.0, 11.0)}
EXPLORATORY = ("A3",)
MARGIN = {"B5": 2.50, "B6": 4.50}       # a third of the 1000-update gap over base_cc (T_clean_rs, h128, 8 seeds)
SEEDS_A, SEEDS_B = tuple(range(301, 309)), tuple(range(301, 305))
SAME_HOST = (302, 304, 306, 308)        # base_cc h512 comparators trained on the A800 server with torch 2.5.1
ARMS_B = ("base_cc", "slot_pool", "m2_pool", "oracle")
COMMIT = {"new": "91d1a92", "conf": "8f4acea906c30c7c6f9fb8e6f7f66399649680c7",
          "stageB": "e705ff899b08dca3e98bf0551caab3368505ae55"}
FRESH_BASE, FRESH_DEALS = 1_100_000, 4000
FIELDS = ("arm", "hidden", "seed", "updates", "envs", "steps", "p_sp", "heur_pool", "init_pool", "deals", "block",
          "commit")


class Refused(Exception):
    """A file that does not match its sealed recipe."""


# ------------------------------------------------------------------ pure core
def recipe(src, arm, hidden, seed):
    """The sealed recipe of one run. src: new, conf (T-5894 confirm) or stageB (unseen_adapt)."""
    lo = 600_000 + 10_000 * (seed % 100)
    return dict(arm=arm, hidden=hidden, seed=seed, updates=2000 if src == "new" and hidden == 128 else 1000, envs=64,
                steps=256, p_sp=0.0, heur_pool="dr" if src == "new" and hidden == 512 else "tclean",
                init_pool="tclean", deals=[lo, lo + 999], block="confirm", commit=COMMIT[src])


def fresh_deals(seed):
    lo = FRESH_BASE + 10_000 * (seed % 100)
    return [lo, lo + FRESH_DEALS - 1]


def observed(res, config=None, manifest=None):
    """{field: value} from result.json, else the run's recorded config, else the comparator manifest. Absent fields
    stay absent. Two records that disagree are refused."""
    out, config, manifest = {}, config or {}, manifest or {}
    for f in FIELDS:
        top = res.get("provenance", {}) if f == "commit" else res
        if f in top:
            out[f] = top[f]
            if f != "commit" and f in config and config[f] != top[f]:
                raise Refused(f"{f}: result.json has {top[f]!r}, the run config has {config[f]!r}")
        elif f in config:
            out[f] = config[f]
        elif f in manifest:
            out[f] = manifest[f]
    return out


def same(field, got, want):
    if field == "commit":
        return isinstance(got, str) and len(got) >= 7 and (got.startswith(want) or want.startswith(got))
    return type(got) is not bool and got == want


def problems(obs, want):
    """Every field of obs that is missing or differs from the sealed recipe."""
    return [f"{f}: not recorded anywhere" if f not in obs else f"{f}: {obs[f]!r}, sealed {want[f]!r}"
            for f in want if f not in obs or not same(f, obs[f], want[f])]


def check_profit(res, deals, tables):
    """Each table needs one finite profit per deal."""
    n = deals[1] - deals[0] + 1
    return [f"profit[{t}]: need {n} finite values" for t in tables
            if len(res.get("profit", {}).get(t, [])) != n or not all(map(math.isfinite, res["profit"][t]))]


def fresh_problems(ev, want, ckpt):
    """Check one fresh-block evaluation file: its training recipe, block, deals and checkpoint."""
    bad = problems(ev.get("train", {}), want)
    expect = dict(block="fresh7585", deals=fresh_deals(want["seed"]), ckpt=ckpt,
                  ckpt_update=1000 if ckpt == "mid" else want["updates"])
    return bad + [f"eval {k}: {ev.get(k)!r}, sealed {v!r}" for k, v in expect.items() if ev.get(k) != v]


def needed(run_length):
    """{(src, arm, hidden, seed, ckpt): tables} an analysis reads. run_length: within (mid vs final) or old."""
    need = {}
    for s in SEEDS_A:
        need[("new", "base_cc", 512, s, "final")] = ("T_heldout", "T_clean_rs")
        need[("conf", "base_cc", 512, s, "final")] = ("T_heldout", "T_clean_rs")
        need[("new", "slot_dr", 512, s, "final")] = ("T_heldout",)
        need[("stageB", "slot_dr", 512, s, "final")] = ("T_heldout",)
    for a in ARMS_B:
        for s in SEEDS_B:
            need[("new", a, 128, s, "final")] = ("T_clean_rs",)
            need[("new", a, 128, s, "mid") if run_length == "within" else ("conf", a, 128, s, "final")] = ("T_clean_rs",)
    return need


def contrasts(get, run_length, seeds_a=SEEDS_A):
    """get(src, arm, hidden, seed, ckpt, table) -> mean profit. Returns {id: per-seed values}."""
    def a(x, y, t):
        return [get(*x, 512, s, "final", t) - get(*y, 512, s, "final", t) for s in seeds_a]
    c = {"A1": a(("new", "base_cc"), ("conf", "base_cc"), "T_heldout"),
         "A2": a(("new", "slot_dr"), ("stageB", "slot_dr"), "T_heldout"),
         "A3": a(("new", "slot_dr"), ("new", "base_cc"), "T_heldout"),
         "A4": a(("new", "base_cc"), ("conf", "base_cc"), "T_clean_rs")}
    src, ck = ("new", "mid") if run_length == "within" else ("conf", "final")
    d = {arm: [get("new", arm, 128, s, "final", "T_clean_rs") - get(src, arm, 128, s, ck, "T_clean_rs")
               for s in SEEDS_B] for arm in ARMS_B}
    return dict(c, B1=d["base_cc"], B2=d["slot_pool"], B3=d["m2_pool"], B4=d["oracle"],
                B5=[x - y for x, y in zip(d["slot_pool"], d["base_cc"])],
                B6=[x - y for x, y in zip(d["m2_pool"], d["base_cc"])])


def interval(xs, level):
    m, h = mean(xs), TQ[level][len(xs) - 1] * stdev(xs) / math.sqrt(len(xs))
    return [m - h, m + h]


def winkler(lo, hi, y, alpha=0.1):
    """Interval score: width plus 2/alpha times the miss distance."""
    return (hi - lo) + (2 / alpha) * (max(lo - y, 0) + max(y - hi, 0))


def verdict(ci, margin):
    """holds: the interval lies inside +-margin. changed: wholly outside. Anything else is unresolved."""
    lo, hi = ci
    if -margin < lo and hi < margin:
        return "holds"
    return "changed" if lo > margin or hi < -margin else "UNRESOLVED"


def score(c):
    rows = []
    for k, xs in c.items():
        med, lo, hi = SEAL[k]
        m, ci = mean(xs), interval(xs, 0.90)
        rows.append(dict(id=k, obs=m, n_seeds=len(xs), ci90=ci, ci95=interval(xs, 0.95), per_seed=xs, seal=[lo, hi],
                         median=med, hit=lo <= m <= hi, winkler=winkler(lo, hi, m), abs_err=abs(m - med),
                         status="exploratory" if k in EXPLORATORY else "sealed",
                         **({"margin": MARGIN[k], "verdict": verdict(ci, MARGIN[k])} if k in MARGIN else {})))
    return rows


# ------------------------------------------------------------------ shell
def load_run(run_dir, src, manifest):
    """(result, observed recipe) of a run dir. Raises Refused when the file is missing or its records disagree."""
    f = Path(run_dir) / "result.json"
    if not f.exists():
        raise Refused("no result.json")
    res = json.loads(f.read_text())
    cfgs = sorted(Path(run_dir).glob("rsrun_*_s*/run.json"))
    config = json.loads(cfgs[0].read_text()).get("config", {}) if cfgs else {}
    return res, observed(res, config, manifest.get(src, {}).get("fields") if src != "new" else None)


def run_path(dirs, src, arm, hidden, seed):
    return Path(dirs[src]) / f"{arm}_h{hidden}_s{seed}"


def load_all(need, dirs, fresh=None):
    """{key: result} after every file passes its check. Collects all refusals before raising."""
    manifest, got, bad = json.loads(MANIFEST.read_text()), {}, []
    for key, tables in need.items():
        src, arm, hidden, seed, ckpt = key
        want = recipe(src, arm, hidden, seed)
        try:
            if fresh:
                f = Path(fresh) / f"{src}_{arm}_h{hidden}_s{seed}_{ckpt}.json"
                if not f.exists():
                    raise Refused("no fresh-block evaluation file")
                res, deals = json.loads(f.read_text()), fresh_deals(seed)
                probs = fresh_problems(res, want, ckpt)
            else:
                (res, obs), deals = load_run(run_path(dirs, src, arm, hidden, seed), src, manifest), want["deals"]
                probs = problems(obs, want)
            probs += check_profit(res, deals, tables)
        except Refused as e:
            probs = [str(e)]
        if probs:
            bad.append(f"{src}/{arm}_h{hidden}_s{seed}_{ckpt}: " + "; ".join(probs))
        else:
            got[key] = res
    if bad:
        raise Refused(f"{len(bad)} file(s) refused, nothing scored:\n  " + "\n  ".join(bad))
    return got


def analyse(dirs, run_length, fresh=None):
    got = load_all(needed(run_length), dirs, fresh)

    def get(src, arm, hidden, seed, ckpt, table):
        return mean(got[(src, arm, hidden, seed, ckpt)]["profit"][table])

    same_host = {k: v for k, v in contrasts(get, run_length, SAME_HOST).items() if k in ("A1", "A4")}
    return dict(rows=score(contrasts(get, run_length)), same_host=score(same_host))


def show(name, out):
    print(f"\n{name}")
    for tag, rows in (("", out["rows"]), (" same-host", out["same_host"])):
        for r in rows:
            print(f"{r['id']}{tag}: {r['obs']:+.2f}  90% [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}]  "
                  f"95% [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  seal {r['seal']} {'hit' if r['hit'] else 'miss'}  "
                  f"winkler {r['winkler']:.1f}  n={r['n_seeds']} {r['status']} {r.get('verdict', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(ROOT / "results/t7585/runs"))
    ap.add_argument("--fresh", default=str(ROOT / "results/t7585/fresh"))
    ap.add_argument("--only", choices=["fresh", "development"])
    a = ap.parse_args()
    dirs, out = {"new": a.new, "conf": CONF, "stageB": STAGEB}, {}
    try:
        if a.only != "development":
            out["primary: fresh block, B within run"] = analyse(dirs, "within", a.fresh)
            out["secondary: fresh block, B against old 1000-update runs"] = analyse(dirs, "old", a.fresh)
        if a.only != "fresh":
            out["development evidence: originally sealed 600k analysis"] = analyse(dirs, "old")
    except Refused as e:
        raise SystemExit(f"REFUSED: {e}")
    for name, o in out.items():
        show(name, o)
    (ROOT / "results/t7585/score.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

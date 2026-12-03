"""T-5894 ladder analysis: per arm and width profit, paired contrasts on shared CRN deals, and the seed counts a
confirmatory run needs for a target 95% CI half-width.

The 1-seed deal bootstrap understates the error (iig-belief section 7): seeds differ far more than deals do. So
every interval here is over seeds (t interval on per-seed paired means). The deal bootstrap is reported beside it
only to show how much narrower it is.

usage: python scripts/t5894_analyze.py results/t5894/ladder [--out results/t5894/pilot_summary.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ARMS = ["oracle_placebo", "base_cc", "raw_exog", "raw_bneck16", "slot_exog", "m2", "oracle"]
CONTRASTS = [("m2", "base_cc"), ("m2", "slot_exog"), ("slot_exog", "raw_exog"), ("slot_exog", "base_cc"),
             ("raw_exog", "base_cc"), ("oracle", "base_cc"), ("base_cc", "oracle_placebo"),
             ("oracle", "oracle_placebo"), ("slot_exog", "raw_bneck16"), ("raw_bneck16", "base_cc")]
TABLES = ["T_clean_rs", "T_clean", "T_eval", "T_heldout"]   # T_clean_rs: primary for the Option A pilot
CANON = {"slot_pool": "slot_exog", "slot_tclean": "slot_exog", "m2_pool": "m2", "m2_tclean": "m2"}


def canon(arm):
    """Pure: the ladder arm an encoder-suffixed arm stands for (raw_exog_pool -> raw_exog)."""
    return CANON.get(arm, arm.removesuffix("_pool").removesuffix("_tclean"))


def load(root):
    out = {}
    for f in Path(root).glob("*/result.json"):
        r = json.loads(f.read_text())
        out[(canon(r["arm"]), r["hidden"], r["seed"])] = r
    return out


def t_ci(xs):
    """Mean and 95% t half-width over per-seed values (pure)."""
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return float(xs.mean()), float("nan"), float("nan")
    sd = float(xs.std(ddof=1))
    return float(xs.mean()), float(stats.t.ppf(0.975, len(xs) - 1) * sd / math.sqrt(len(xs))), sd


def deal_boot(diff, n=2000, seed=0):
    """95% half-width of the mean of one seed's per-deal paired differences (pure)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    ms = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float((np.percentile(ms, 97.5) - np.percentile(ms, 2.5)) / 2)


def seeds_needed(sd, half_width):
    """Smallest n with t_{.975,n-1} sd / sqrt(n) <= half_width (pure)."""
    if not (sd > 0):
        return 2
    for n in range(2, 200):
        if stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n) <= half_width:
            return n
    return 200


def summarize(res):
    widths = sorted({k[1] for k in res})
    seeds = sorted({k[2] for k in res})
    arms = {}
    for arm in ARMS:
        for w in widths:
            for t in TABLES:
                xs = [res[(arm, w, s)]["mean"][t] for s in seeds if (arm, w, s) in res and t in res[(arm, w, s)]["mean"]]
                if xs:
                    m, h, sd = t_ci(xs)
                    arms[f"{arm}|{w}|{t}"] = dict(mean=m, ci95=h, sd_seed=sd, per_seed=xs)
    con = {}
    for a, b in CONTRASTS:
        for w in widths:
            for t in TABLES:
                per, boots, used = [], [], []
                for s in seeds:
                    if (a, w, s) in res and (b, w, s) in res and t in res[(a, w, s)]["profit"] \
                            and t in res[(b, w, s)]["profit"]:
                        ra, rb = res[(a, w, s)], res[(b, w, s)]
                        assert ra["deals"] == rb["deals"], "contrast needs shared deals"
                        d = np.array(ra["profit"][t]) - np.array(rb["profit"][t])
                        per.append(float(d.mean()))
                        boots.append(deal_boot(d))
                        used.append(s)
                if per:
                    m, h, sd = t_ci(per)
                    con[f"{a}-{b}|{w}|{t}"] = dict(mean=m, ci95=h, sd_seed=sd, per_seed=per, seeds=used,
                                                   deal_boot_ci95=boots)
    for a, b in CONTRASTS:                     # the confirm's estimand: per seed, average the widths, then t over seeds
        for t in TABLES:
            per = []
            for s in seeds:
                ws = [c["per_seed"][c["seeds"].index(s)] for w in widths
                      if (c := con.get(f"{a}-{b}|{w}|{t}")) and s in c["seeds"]]
                if len(ws) == len(widths):
                    per.append(float(np.mean(ws)))
            if per:
                m, h, sd = t_ci(per)
                con[f"{a}-{b}|pooled|{t}"] = dict(mean=m, ci95=h, sd_seed=sd, per_seed=per, deal_boot_ci95=[])
    if len(widths) == 2:                       # width contrast per arm, paired on the same deals (deals depend on seed only)
        lo, hi = widths
        for arm in ARMS:
            for t in TABLES:
                per, boots = [], []
                for s in seeds:
                    ra, rb = res.get((arm, hi, s)), res.get((arm, lo, s))
                    if ra and rb and t in ra["profit"] and t in rb["profit"]:
                        assert ra["deals"] == rb["deals"], "width contrast needs shared deals"
                        d = np.array(ra["profit"][t]) - np.array(rb["profit"][t])
                        per.append(float(d.mean()))
                        boots.append(deal_boot(d))
                if per:
                    m, h, sd = t_ci(per)
                    con[f"{arm}(h{hi})-{arm}(h{lo})|{t}"] = dict(mean=m, ci95=h, sd_seed=sd, per_seed=per,
                                                                 deal_boot_ci95=boots)
    return dict(widths=widths, seeds=seeds, arms=arms, contrasts=con)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out")
    ap.add_argument("--half-width", type=float, default=5.0, help="target 95%% CI half-width for the confirm (chips)")
    a = ap.parse_args()
    s = summarize(load(a.root))
    for k, v in s["contrasts"].items():
        v["seeds_for_target"] = seeds_needed(v["sd_seed"], a.half_width)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1))
    print("arm|width|table  mean  per-seed")
    for k, v in s["arms"].items():
        print(f"{k:28s} {v['mean']:+7.2f}  {['%+.1f' % x for x in v['per_seed']]}")
    print("\ncontrast|width|table  mean  ±t95(seeds)  sd_seed  deal-boot±  seeds for ±%g" % a.half_width)
    for k, v in s["contrasts"].items():
        print(f"{k:34s} {v['mean']:+7.2f} ±{v['ci95']:6.2f}  {v['sd_seed']:6.2f}  "
              f"{['%.1f' % x for x in v['deal_boot_ci95']]}  {v['seeds_for_target']}")


if __name__ == "__main__":
    main()

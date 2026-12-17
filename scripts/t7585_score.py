"""Score the T-7585 runs against the sealed PREREG (f0e2f5e). Committed before any result was opened.

Each contrast is a per-seed paired difference of mean profit on the same deals, then a 90% t interval over seeds.
A hit is the observed seed mean inside the sealed 90% interval. Winkler interval score at alpha 0.1.
Usage: python scripts/t7585_score.py [--new results/t7585/runs]
"""
import argparse, json, math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
CONF = ROOT / "results/t5894/confirm_optA"
STAGEB = ROOT / "results/unseen_adapt/stageB"
T90 = {3: 2.353, 7: 1.895}       # two-sided 90% t quantiles for df = n - 1
SEAL = {"A1": (1.0, -2.5, 4.5), "A2": (1.0, -2.5, 4.5), "A3": (2.0, -1.5, 5.5), "A4": (-1.5, -6.0, 3.0),
        "B1": (3.0, -2.0, 8.0), "B2": (2.0, -4.0, 8.0), "B3": (4.0, -5.0, 13.0), "B4": (18.0, 6.0, 30.0),
        "B5": (-1.0, -8.0, 6.0), "B6": (1.0, -9.0, 11.0)}


def winkler(lo, hi, y, alpha=0.1):
    """Interval score (pure): width plus 2/alpha times the miss distance."""
    return (hi - lo) + (2 / alpha) * (max(lo - y, 0) + max(y - hi, 0))


def t_interval(xs):
    """Seed mean and 90% t half-width (pure)."""
    m = mean(xs)
    return m, T90[len(xs) - 1] * stdev(xs) / math.sqrt(len(xs))


def contrasts(get):
    """get(source, arm, hidden, seed, table) -> mean profit. Returns {id: per-seed list} (pure given get)."""
    A, B = range(301, 309), range(301, 305)
    new, conf, sb = "new", "conf", "stageB"
    c = {"A1": [get(new, "base_cc", 512, s, "T_heldout") - get(conf, "base_cc", 512, s, "T_heldout") for s in A],
         "A2": [get(new, "slot_dr", 512, s, "T_heldout") - get(sb, "slot_dr", 512, s, "T_heldout") for s in A],
         "A3": [get(new, "slot_dr", 512, s, "T_heldout") - get(new, "base_cc", 512, s, "T_heldout") for s in A],
         "A4": [get(new, "base_cc", 512, s, "T_clean_rs") - get(conf, "base_cc", 512, s, "T_clean_rs") for s in A]}
    d = {arm: [get(new, arm, 128, s, "T_clean_rs") - get(conf, arm, 128, s, "T_clean_rs") for s in B]
         for arm in ("base_cc", "slot_pool", "m2_pool", "oracle")}
    c.update(B1=d["base_cc"], B2=d["slot_pool"], B3=d["m2_pool"], B4=d["oracle"],
             B5=[x - y for x, y in zip(d["slot_pool"], d["base_cc"])],
             B6=[x - y for x, y in zip(d["m2_pool"], d["base_cc"])])
    return c


def score(c):
    rows = []
    for k, (med, lo, hi) in SEAL.items():
        m, h = t_interval(c[k])
        rows.append(dict(id=k, obs=m, ci=[m - h, m + h], seal=[lo, hi], median=med, hit=lo <= m <= hi,
                         winkler=winkler(lo, hi, m), abs_err=abs(m - med)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default=str(ROOT / "results/t7585/runs"))
    a = ap.parse_args()
    dirs = {"new": Path(a.new), "conf": CONF, "stageB": STAGEB}

    def get(src, arm, hidden, seed, table):
        r = json.loads((dirs[src] / f"{arm}_h{hidden}_s{seed}" / "result.json").read_text())
        if src == "new":
            assert r["block"] == "confirm", r["block"]
        return r["mean"][table]

    rows = score(contrasts(get))
    for r in rows:
        print(f"{r['id']}: obs {r['obs']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  seal {r['seal']}  "
              f"{'hit' if r['hit'] else 'miss'}  winkler {r['winkler']:.1f}")
    print(f"hits {sum(r['hit'] for r in rows)}/{len(rows)}, mean winkler {mean(r['winkler'] for r in rows):.2f}")
    (ROOT / "results/t7585/score.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

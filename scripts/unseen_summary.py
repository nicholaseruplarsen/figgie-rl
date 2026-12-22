"""Build results/unseen_adapt/summary.json and per_seed.csv from Stage A, zero-shot and Stage B outputs.

Pure core: paired(), t95(), contrast(). Every contrast pairs a run with base_cc (Yang 2026 PPO) at the same seed on the
same 1,000 confirm deals (600_000 + 10_000 * (seed % 100)), takes the per-seed mean difference, and reports the mean
over seeds with a 95% t-interval (df = seeds - 1). Light I/O only (reads JSON, writes JSON/CSV), no simulation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("T_clean_rs", "T_clean", "T_eval", "T_heldout")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131}


def t95(xs):
    """Mean, half-width of the 95% t-interval and n (pure)."""
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T975.get(n - 1, 1.96) * sd / math.sqrt(n), n


def paired(a, b, deals_a, deals_b):
    """Per-seed mean of the deal-by-deal difference a - b, after checking both runs played the same deals (pure)."""
    assert list(deals_a) == list(deals_b), (deals_a, deals_b)
    assert len(a) == len(b)
    return sum(x - y for x, y in zip(a, b)) / len(a)


def contrast(runs, base):
    """runs, base: {seed: {"deals": [lo, hi], "profit": {table: [..]}}}. Returns per-table seed-level paired CI (pure)."""
    seeds = sorted(set(runs) & set(base))
    out = {}
    for t in TABLES:
        d = [paired(runs[s]["profit"][t], base[s]["profit"][t], runs[s]["deals"], base[s]["deals"])
             for s in seeds if t in runs[s]["profit"]]
        if not d:
            continue
        m, h, n = t95(d)
        lvl = [sum(runs[s]["profit"][t]) / len(runs[s]["profit"][t]) for s in seeds]
        out[t] = dict(diff=round(m, 3), ci95=round(h, 3), lo=round(m - h, 3), hi=round(m + h, 3), n_seeds=n,
                      arm_mean=round(sum(lvl) / len(lvl), 3), per_seed_diff=[round(x, 3) for x in d])
    return dict(seeds=seeds, tables=out)


def _load_confirm(arm):
    runs = {}
    for f in sorted((ROOT / "results/t5894/confirm_optA").glob(f"{arm}_h512_s*/result.json")):
        r = json.loads(f.read_text())
        runs[r["seed"]] = dict(deals=r["deals"], profit=r["profit"])
    return runs


def _load_dir(d, key=None):
    """Zero-shot JSONs ({arm}_h512_s{seed}__{enc}.json) grouped by (arm, enc), or Stage B result.json by arm."""
    groups = {}
    for f in sorted(Path(d).glob("**/*.json")):
        r = json.loads(f.read_text())
        if "profit" not in r or "seed" not in r:
            continue
        k = (r["arm"], r.get("enc", "trained"))
        groups.setdefault(k, {})[r["seed"]] = dict(deals=r["deals"], profit=r["profit"])
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stageA", default=str(ROOT / "results/unseen_adapt/stageA/stageA.json"))
    ap.add_argument("--zeroshot", default=str(ROOT / "results/unseen_adapt/zeroshot"))
    ap.add_argument("--stageB", default=str(ROOT / "results/unseen_adapt/stageB"))
    ap.add_argument("--extra", default="{}", help="JSON merged into summary (compute cost, notes)")
    ap.add_argument("--out", default=str(ROOT / "results/unseen_adapt"))
    a = ap.parse_args()
    base = _load_confirm("base_cc")
    res, rows = {}, []
    groups = {(arm, "pool_trained"): _load_confirm(arm) for arm in ("slot_pool", "m2_pool", "oracle")}
    for d, tag in ((a.zeroshot, "zeroshot"), (a.stageB, "stageB")):
        if Path(d).exists():
            for (arm, enc), runs in _load_dir(d).items():
                groups[(arm, f"{tag}:{enc}")] = runs
    for (arm, enc), runs in sorted(groups.items()):
        c = contrast(runs, base)
        res[f"{arm}|{enc}"] = c
        for s in c["seeds"]:
            row = dict(arm=arm, variant=enc, seed=s)
            for t in TABLES:
                if t in runs[s]["profit"]:
                    p, q = runs[s]["profit"][t], base[s]["profit"][t]
                    row[f"{t}_mean"] = round(sum(p) / len(p), 3)
                    row[f"{t}_minus_base_cc"] = round(sum(x - y for x, y in zip(p, q)) / len(p), 3)
            rows.append(row)
    stA = json.loads(Path(a.stageA).read_text()) if Path(a.stageA).exists() else None
    summ = dict(baseline="base_cc h512 (Yang 2026 PPO), confirm_optA, 1000 CRN deals/seed at 600k+10k*(seed%100)",
                ci="mean over seeds of per-seed paired mean diff, 95% t-interval df=n-1",
                contrasts=res, stageA=stA, **json.loads(a.extra))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("arm", "variant", "seed"), k))
    with open(out / "per_seed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for k, c in res.items():
        print(k, {t: f"{v['diff']:+.2f}±{v['ci95']:.2f} (n={v['n_seeds']})" for t, v in c["tables"].items()})


if __name__ == "__main__":
    main()

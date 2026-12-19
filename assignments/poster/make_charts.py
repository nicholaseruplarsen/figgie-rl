"""Recompute every benchmark number on the poster from saved per-seed files and draw the two charts as TikZ.

  python3 assignments/poster/make_charts.py        (standard library only, no training or evaluation)

Reads results/t5894/confirm_optA and fixed_rule_profits.json on this branch, and out/t7569 at commit f708f3f
(branch saved/douglas/t7569-oracle-plugin-2026-12-16 on the private remote). Writes poster_data.json,
chart_familiar.tex and chart_new.tex beside this file, and fails if a number differs from the one printed.
"""
import json
import subprocess
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "results/t5894/confirm_optA"
OTHER = "f708f3f"
SEEDS, WIDTHS, T7 = range(301, 309), (128, 512), 2.364624  # t quantile 0.975, 7 df
ARMS = {"oracle_placebo": "Wrong-signal control", "base_cc": "Card counting", "raw_bneck16_pool": "Compressed",
        "raw_exog_pool": "Concatenated", "slot_pool": "Valuation Slots", "m2_pool": "Belief Hypernetwork",
        "oracle": "Shown the goal suit"}
TABLES = {"T_clean_rs": "familiar", "T_eval": "new_A", "T_heldout": "new_B"}

# Every benchmark number printed on the poster: (mean, half width) as printed.
PRINTED = {
    ("familiar", "raw_bneck16_pool"): (1.18, 1.60), ("familiar", "raw_exog_pool"): (2.81, 2.75),
    ("familiar", "slot_pool"): (9.93, 2.35), ("familiar", "m2_pool"): (18.19, 2.55),
    ("familiar", "oracle"): (77.46, 5.40),
    ("new_A", "raw_bneck16_pool"): (4.04, 1.79), ("new_B", "raw_bneck16_pool"): (-1.41, 1.29),
    ("new_A", "raw_exog_pool"): (6.62, 4.28), ("new_A", "slot_pool"): (10.20, 4.20), ("new_A", "m2_pool"): (3.36, 4.19),
    ("new_B", "raw_exog_pool"): (0.02, 2.31), ("new_B", "slot_pool"): (0.40, 1.73), ("new_B", "m2_pool"): (0.18, 1.49),
}


# ---------- core ----------
def ci(xs):
    """Mean and half width of the 95% t interval over eight seeds (or blocks)."""
    assert len(xs) == 8
    return mean(xs), T7 * stdev(xs) / sqrt(8)


def pooled(levels, arm, table):
    """Per seed: mean over the two widths of (arm - card counting), paired on the same deals."""
    return [mean(levels[arm, h, s][table] - levels["base_cc", h, s][table] for h in WIDTHS) for s in SEEDS]


def money(m, h):
    return f"{'+' if m >= 0 else '−'}\\${abs(m):.2f} ± {h:.2f}"


X0, SCALE, LO, HI, VAL = 232.0, 15.6, -4, 22, 769.0
ACCENT_ROW = "m2_pool"


def sx(v):
    return X0 + (v - LO) * SCALE


def grid(top, bottom, ticks=True):
    out = []
    for v in range(0, 21, 5):
        style = "axis0" if v == 0 else "axis"
        out.append(f"\\draw[{style}] ({sx(v):.2f},{top:.2f}) -- ({sx(v):.2f},{bottom:.2f});")
        if not ticks:
            continue
        label = "same profit" if v == 0 else f"+\\${v}"
        out.append(f"\\node[tick] at ({sx(v):.2f},{bottom - 3:.2f}) {{{label}}};")
    return out


def row(y, arm, name, stat):
    (m, h), c = stat, "Accent" if arm == ACCENT_ROW else "Ink"
    return [f"\\node[rowlabel, text={c}] at (0,{y:.2f}) {{{name}}};",
            f"\\draw[ci, draw={c}] ({sx(m - h):.2f},{y:.2f}) -- ({sx(m + h):.2f},{y:.2f});",
            f"\\fill[{c}] ({sx(m):.2f},{y:.2f}) circle (6.2);",
            f"\\node[value, text={c}] at ({VAL},{y:.2f}) {{{money(m, h)}}};"]


def chart_familiar(stats):
    rows, step = ["m2_pool", "slot_pool", "raw_exog_pool", "raw_bneck16_pool"], 27
    out = grid(17, -step * 3 - 17)
    for i, a in enumerate(rows):
        out += row(-step * i, a, ARMS[a], stats["familiar", a])
    return "\n".join(out) + "\n"


def chart_new(stats):
    rows, step = ["m2_pool", "slot_pool", "raw_exog_pool", "raw_bneck16_pool"], 21
    groups = [("new_A", "Table A, where Fair Value and Market Maker are new"),
              ("new_B", "Table B, where Pot Market Maker and The Hoarder are new")]
    gap, out = step * 3 + 50, []
    for g, (key, title) in enumerate(groups):
        top = -gap * g
        out += grid(top - 10, top - 24 - step * 3 - 12, ticks=g == 1)
        out.append(f"\\node[group] at (0,{top:.2f}) {{{title}}};")
        for i, a in enumerate(rows):
            out += row(top - 24 - step * i, a, ARMS[a], stats[key, a])
    return "\n".join(out) + "\n"


# ---------- shell ----------
def git_show(path):
    return subprocess.check_output(["git", "show", f"{OTHER}:{path}"], cwd=ROOT, text=True)


def main():
    levels = {}
    for a in ARMS:
        for h in WIDTHS:
            for s in SEEDS:
                r = json.loads((RUNS / f"{a}_h{h}_s{s}/result.json").read_text())
                assert (r["hidden"], r["seed"], r["block"]) == (h, s, "confirm")
                assert r["arm"].removesuffix("_pool") == a.removesuffix("_pool"), r["arm"]
                assert all(len(r["profit"][t]) == 1000 for t in TABLES)
                levels[a, h, s] = {t: mean(r["profit"][t]) for t in TABLES}
    per_seed = {(k, a): pooled(levels, a, t) for t, k in TABLES.items() for a in ARMS if a != "base_cc"}
    stats = {k: ci(v) for k, v in per_seed.items()}
    share = ci([100 * x / o for x, o in zip(per_seed["familiar", "m2_pool"], per_seed["familiar", "oracle"])])

    blocks = [json.loads(git_show(f"out/t7569/k{k}.json"))["profit"]["T_heldout"] for k in range(1, 9)]
    truth = ci([mean(a - b for a, b in zip(b_["oracle"], b_["hand"])) for b_ in blocks])
    raw = {(r["seed"], r["mode"]): r["profit"]
           for r in json.loads((HERE / "fixed_rule_profits.json").read_text())["files"].values()}
    fixed = {m: [mean(a - b for a, b in zip(raw[s, m], raw[s, "expert:hand"])) for s in SEEDS]
             for m in ("expert:dr", "match", "trk")}
    fixed = {a: ci(v) for a, v in fixed.items()}

    for key, want in PRINTED.items():
        got = tuple(round(x, 2) for x in stats[key])
        assert got == want, (key, got, want)
    assert tuple(round(x, 1) for x in share) == (23.5, 3.1), share
    assert tuple(round(x, 2) for x in truth) == (58.05, 1.30), truth
    assert tuple(round(x, 2) for x in max(fixed.values())) == (1.15, 0.40), fixed

    (HERE / "chart_familiar.tex").write_text(chart_familiar(stats))
    (HERE / "chart_new.tex").write_text(chart_new(stats))
    (HERE / "poster_data.json").write_text(json.dumps({
        "gain_over_card_counting": {f"{k}|{a}": {"mean": round(m, 4), "half95": round(h, 4),
                                                 "per_seed": [round(x, 4) for x in per_seed[k, a]]}
                                    for (k, a), (m, h) in stats.items()},
        "share_of_goal_suit_gain_pct": {"mean": round(share[0], 3), "half95": round(share[1], 3)},
        "fixed_trader_new_B_true_suit": truth, "fixed_trader_new_B_learned_beliefs": fixed}, indent=1) + "\n")
    for k, v in stats.items():
        print(k, "%.2f ± %.2f" % v)
    print("share", share, "\ntruth", truth, "\nfixed", fixed)


if __name__ == "__main__":
    main()

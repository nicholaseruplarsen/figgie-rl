"""Pure functional core of the clip x architecture study: the grid, the deal blocks and the paired contrasts."""
from __future__ import annotations

import math

ARCHS = ("base_cc", "slot_pool", "m2_pool")          # Yang (2026) PPO, Valuation Slots, Belief Hypernetwork
CLIPS = (0.2, 0.0125)                                # (standard, low)
SEEDS = (501, 502, 503, 504, 505, 506)
HIDDEN, UPDATES, ENVS, STEPS = 512, 1000, 64, 256
TABLES = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
EVAL_FIRST, EVAL_DEALS = 3_000_000, 4000             # docs/TEST_BLOCKS.md: 3000000..3059999
SMOKE_FIRST = 2_900_000                              # development deals, never reported
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def grid(seeds=SEEDS):
    """Run order: seed by seed, so a box that dies leaves whole paired blocks."""
    return [(a, c, s) for s in seeds for a in ARCHS for c in CLIPS]


def run_name(arch, clip, seed):
    return f"{arch}_c{f'{clip:g}'.replace('.', 'p')}_s{seed}"


def eval_deals(seed, n=EVAL_DEALS, first=EVAL_FIRST):
    lo = first + 10_000 * (seed % 100 - 1)
    return list(range(lo, lo + n))


def mean(v):
    return sum(v) / len(v)


def t_sf2(t, df):
    """Two-sided Student t p-value, the finite series for integer df (Abramowitz and Stegun 26.7.3 and 26.7.4)."""
    th = math.atan(t / math.sqrt(df))
    c, odd = math.cos(th), df % 2
    term, total = c if odd else 1.0, 0.0
    for k in range(odd, df, 2):              # k = 1, 3, .. for odd df and 0, 2, .. for even df
        total += term
        term *= c * c * (k + 1) / (k + 2)
    inside = 2 / math.pi * (th + math.sin(th) * total) if odd else math.sin(th) * total
    return 1 - inside


def t_interval(v):
    """Mean, 95% half-width and two-sided p over seeds (n = 2..6)."""
    n, m = len(v), mean(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)
    p = (0.0 if m else 1.0) if se == 0 else t_sf2(abs(m) / se, n - 1)
    return dict(mean=m, half=T975[n - 1] * se, p=p, seeds=list(v))


def holm(ps):
    """Holm step-down adjusted p-values, in input order."""
    order, out, top = sorted(range(len(ps)), key=lambda i: ps[i]), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out


def verdict(row):
    if row["p_holm"] < 0.05:
        return "low clip better" if row["mean"] > 0 else "low clip worse"
    return "unresolved"


def score(profit, seeds=SEEDS):
    """profit[(arch, clip, seed)][table] = per-deal profits on eval_deals(seed). Every contrast is low - standard."""
    missing = [run_name(*k) for k in grid(seeds) if k not in profit]
    if missing:
        raise ValueError(f"refusing to score: missing {missing}")
    std, low = CLIPS
    cell = {(a, c, t): [mean(profit[a, c, s][t]) for s in seeds] for a in ARCHS for c in CLIPS for t in TABLES}
    delta = {(a, t): [x - y for x, y in zip(cell[a, low, t], cell[a, std, t])] for a in ARCHS for t in TABLES}
    pooled = [dict(table=t, label=TABLES[t], **t_interval([mean([delta[a, t][i] for a in ARCHS])
                                                            for i in range(len(seeds))])) for t in TABLES]
    cells = [dict(arch=a, table=t, label=TABLES[t], **t_interval(delta[a, t])) for t in TABLES for a in ARCHS]
    for rows in (pooled, cells):                         # primary family: 3 tables. secondary family: 9 cells
        for r, p in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = p
            r["verdict"] = verdict(r)
    inter = [dict(table=t, label=TABLES[t], contrast=f"{a} - base_cc",
                  **t_interval([x - y for x, y in zip(delta[a, t], delta["base_cc", t])]))
             for t in TABLES for a in ARCHS[1:]]
    levels = [dict(arch=a, clip=c, table=t, label=TABLES[t], **t_interval(cell[a, c, t]))
              for t in TABLES for a in ARCHS for c in CLIPS]
    return dict(seeds=list(seeds), pooled=pooled, cells=cells, interaction=inter, levels=levels)

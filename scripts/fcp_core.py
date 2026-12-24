"""T-7799 (diverse-opponent PPO), pure parts: the cells, their training recipes, the deals and the contrasts."""
from __future__ import annotations

from statistics import mean, stdev

SEEDS = tuple(range(301, 309))
ARMS = ("slot_dr", "m2_dr")          # Valuation Slots and Belief Hypernet, both on the domain-randomised encoder
CONDS = ("matched", "dr", "fcp")
TABLES = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
DEALS = {"T_clean_rs": 1000, "T_eval": 1000, "T_heldout": 4000}
EVAL_BASE = 2_810_000                # docs/TEST_BLOCKS.md, reserved for T-7799
T95_7 = 2.364624                     # two-sided 95% t quantile, 7 degrees of freedom
POOL = {"matched": dict(heur_pool="tclean", p_sp=0.0), "dr": dict(heur_pool="dr", p_sp=0.0),
        "fcp": dict(heur_pool="dr", p_sp=0.3)}
TRAIN_COMMIT = "91d1a92"             # every dr and fcp run; matched runs are the unseen_adapt Stage B ones


def deals(seed, table):
    lo = EVAL_BASE + 10_000 * (seed - SEEDS[0])
    return range(lo, lo + DEALS[table])


def cells(shard="0/1"):
    """The (cond, arm, seed) checkpoints one evaluator process takes: every n-th, starting at i."""
    i, n = map(int, shard.split("/"))
    return [(c, a, s) for c in CONDS for a in ARMS for s in SEEDS][i::n]


def recipe_problems(res, arm, cond, seed):
    """Why a run's result.json is not the sealed training recipe for this cell (pure)."""
    want = dict(arm=arm, seed=seed, hidden=512, updates=1000, envs=64, steps=256, **POOL[cond])
    out = [f"{k}: {res.get(k)!r}, want {v!r}" for k, v in want.items() if res.get(k) != v]
    commit = str(res.get("provenance", {}).get("commit", ""))
    if cond != "matched" and not commit.startswith(TRAIN_COMMIT):
        out.append(f"commit {commit!r}, want {TRAIN_COMMIT}")
    return out


def interval(diffs):
    """Mean and 95% t interval over the 8 seeds (pure)."""
    assert len(diffs) == len(SEEDS)
    m, h = mean(diffs), T95_7 * stdev(diffs) / len(diffs) ** 0.5
    return dict(mean=m, lo=m - h, hi=m + h, seeds=list(diffs))


# id -> ((arm, cond) minus (arm, cond)); every one is read on all three tables
CONTRASTS = {f"{name}_{arm[:-3]}": ((arm, a), (arm, b)) for arm in ARMS
             for name, a, b in (("fcp_vs_matched", "fcp", "matched"), ("dr_vs_matched", "dr", "matched"),
                                ("fcp_vs_dr", "fcp", "dr"))}
CONTRASTS.update({f"m2_vs_slot_{c}": (("m2_dr", c), ("slot_dr", c)) for c in CONDS})


def score(profit):
    """profit[(arm, cond, seed)][table] -> per-deal list. Levels and paired contrasts, by table (pure)."""
    per_seed = {(a, c, t): [mean(profit[a, c, s][t]) for s in SEEDS] for a in ARMS for c in CONDS for t in TABLES}
    levels = {f"{a}|{c}|{TABLES[t]}": interval(v) for (a, c, t), v in per_seed.items()}
    contrasts = {f"{k}|{TABLES[t]}": interval([x - y for x, y in zip(per_seed[(*a, t)], per_seed[(*b, t)])])
                 for k, (a, b) in CONTRASTS.items() for t in TABLES}
    return dict(levels=levels, contrasts=contrasts)


def forecast_scores(contrasts, forecasts):
    """Winkler score (alpha 0.1) and median error of each sealed forecast (pure)."""
    out = {}
    for key, (median, lo, hi) in forecasts.items():
        x = contrasts[key]["mean"]
        out[key] = dict(obs=x, hit=lo <= x <= hi, winkler=(hi - lo) + 20 * max(lo - x, 0, x - hi), abs_err=abs(x - median))
    return out

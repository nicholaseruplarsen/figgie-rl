"""Pure functions for the T-7612 belief-design and tuner figures (data in, data out, no files)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

SIGN = {"higher": 1.0, "lower": -1.0}


@dataclass(frozen=True)
class Est:
    """A mean over seeds with its two-sided 95% t interval."""
    mean: float
    lo: float
    hi: float
    n: int


def t_interval(values) -> Est:
    v = np.asarray(list(values), float)
    if len(v) < 2:
        raise ValueError("an interval over seeds needs at least 2 seeds")
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))
    return Est(float(v.mean()), float(v.mean() - half), float(v.mean() + half), len(v))


def paired_gain(arm: dict, base: dict, better: str) -> dict:
    """{seed: improvement of arm over base}, positive when arm is better. Seeds must match exactly."""
    if set(arm) != set(base):
        raise ValueError(f"unmatched seeds {sorted(set(arm) ^ set(base))}")
    return {s: SIGN[better] * (arm[s] - base[s]) for s in sorted(arm)}


def oracle_share(arm: dict, base: dict, oracle: dict, better: str) -> dict:
    """{seed: percent of that seed's oracle gain the arm captures}. 0 = the baseline, 100 = the oracle."""
    g, o = paired_gain(arm, base, better), paired_gain(oracle, base, better)
    if any(v <= 0 for v in o.values()):
        raise ValueError("the oracle does not beat the baseline on every seed, so a share is undefined")
    return {s: 100.0 * g[s] / o[s] for s in g}


def mean_by_seed(gains: list[dict]) -> dict:
    """{seed: mean over conditions}, so conditions that share a seed count as one observation."""
    if any(set(g) != set(gains[0]) for g in gains):
        raise ValueError("conditions have different seeds")
    return {s: sum(g[s] for g in gains) / len(gains) for s in gains[0]}


def range_share(gain: dict, oracle: dict, floor: float, better: str) -> dict:
    """{seed: gain as a percent of the distance from random play to the mean oracle score}."""
    span = SIGN[better] * (float(np.mean(list(oracle.values()))) - floor)
    if span <= 0:
        raise ValueError("the oracle does not beat random play")
    return {s: 100.0 * v / span for s, v in gain.items()}


def why_excluded(arm: dict, base: dict | None, min_seeds: int = 3) -> str | None:
    if not base:
        return "no matched no-belief baseline"
    n = len(set(arm) & set(base))
    return None if n >= min_seeds else f"only {n} paired seeds"


def gap_by_game(a: dict, b: dict) -> list[dict]:
    """Per-game difference a - b over the games both have, with each game's share of the total, largest first."""
    diff = {g: a[g] - b[g] for g in a if g in b}
    total = sum(diff.values())
    return [dict(game=g, a=a[g], b=b[g], diff=d, share=d / total)
            for g, d in sorted(diff.items(), key=lambda kv: -kv[1])]


def parse_trials(records: list[dict]) -> list[dict]:
    """Join a tuner's ask and tell records into one row per scored trial. Asked but unscored trials are dropped."""
    asked = {i: p for r in records if r["kind"] == "ask" for i, p in zip(r["ids"], r["params"])}
    told = {}
    for r in records:
        if r["kind"] == "tell" and r.get("score") is not None:
            if r["id"] in told:
                raise ValueError(f"trial {r['id']} was scored twice")
            told[r["id"]] = r
    rows = []
    for i, r in sorted(told.items()):
        p = r.get("params") or asked[i]
        rows.append(dict(trial=i, clip=p["clip_coef"], lr=p["learning_rate"], score=r["score"],
                         ci95=r.get("score_ci95"), steps=r["cost_steps"]))
    return rows


def dodge(n: int, step: float) -> np.ndarray:
    """n symmetric offsets around 0."""
    return (np.arange(n) - (n - 1) / 2) * step


def spread_ties(values, step: float, cap: float) -> np.ndarray:
    """Spread n exactly repeated values evenly on a log axis, step octaves apart and at most +-cap octaves from the
    true value, in input order."""
    v = np.asarray(values, float)
    out, keys = v.copy(), np.round(np.log2(v), 4)
    for k in set(keys.tolist()):
        idx = np.flatnonzero(keys == k)
        half = min(cap, step * (len(idx) - 1) / 2)
        out[idx] = v[idx] * 2.0 ** np.linspace(-half, half, len(idx)) if len(idx) > 1 else v[idx]
    return out

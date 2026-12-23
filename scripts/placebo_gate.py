"""Placebo gates with a harm margin and an error rate (binding_verdict v3, for designs sealed from 2026-12-18).

binding_verdict v2 failed an arm whenever its 90% placebo interval left out zero, so one harmless check failed 10% of
the time and more data made trivial offsets fail. Verdicts already given under v2 stay as written.

A prereg states the harm margin in the metric's own units and the number k of placebo checks. Every check gets the same
two-sided interval at level 1 - 0.05/k.

  pass          every interval lies inside the margin
  fail          at least one interval lies wholly outside it
  inconclusive  anything else, so add data

Error rate: a check whose true offset is within the margin fails with probability at most 0.05/k, so by the union
bound a harmless gate fails with probability at most 5%, whether or not the checks are independent. That holds as far
as the interval's own coverage does. A pass can also be wrong: a check whose true offset is outside the margin
passes with probability at most 0.05/k.

  python scripts/placebo_gate.py --checks checks.json --margin 3 --planned 4 --out gate.json

checks.json maps each check to {"values": [one number per independent unit], "null": 0}. The unit is whatever was
sampled independently: a game, a deal or a training seed, never a tick within one game.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist, mean, stdev

SCORER = "binding_verdict v3 (placebo_gate)"
ALPHA = 0.05


def t_quantile(p, df):
    """Student t quantile by bisection on the incomplete beta integral (pure, no scipy)."""
    if not 0.5 < p < 1 or df < 1:
        raise ValueError("need 0.5 < p < 1 and df >= 1")
    if df > 2000:
        return NormalDist().inv_cdf(p)
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    # P(0 < T < t) = c * integral of cos(u)^(df-1) du over [0, atan(t / sqrt(df))]

    def mass(angle, n=2000):
        h = angle / n
        f = [math.cos(i * h) ** (df - 1) for i in range(n + 1)]
        return c * h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))
    lo, hi = 0.0, math.pi / 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mass(mid) < p - 0.5 else (lo, mid)
    return math.tan((lo + hi) / 2) * math.sqrt(df)


def interval(values, null, k, alpha=ALPHA):
    """Two-sided t interval of mean(values) - null at level 1 - alpha/k."""
    n = len(values)
    if n < 2:
        raise ValueError("a check needs at least 2 independent units")
    m, h = mean(values) - null, t_quantile(1 - alpha / (2 * k), n - 1) * stdev(values) / math.sqrt(n)
    return [m - h, m + h]


def check(ci, margin):
    lo, hi = ci
    if -margin < lo and hi < margin:
        return "pass"
    return "fail" if lo > margin or hi < -margin else "inconclusive"


def gate(checks, margin, planned, alpha=ALPHA):
    """checks: {name: {"values": [...], "null": x}}. planned: the number of checks the prereg named."""
    if not margin > 0:
        raise ValueError("the harm margin must be positive")
    if len(checks) != planned:
        raise ValueError(f"the prereg planned {planned} checks, got {len(checks)}")
    out = {}
    for name, c in checks.items():
        ci = interval(c["values"], c.get("null", 0.0), planned, alpha)
        out[name] = dict(offset=mean(c["values"]) - c.get("null", 0.0), n=len(c["values"]), ci=ci,
                         outcome=check(ci, margin))
    got = {v["outcome"] for v in out.values()}
    outcome = "fail" if "fail" in got else "pass" if got == {"pass"} else "inconclusive"
    return dict(scorer=SCORER, outcome=outcome, margin=margin, planned=planned, level=1 - alpha / planned,
                alpha=alpha, checks=out)


def bind(verdict, outcome):
    """A verdict counts only when its gate passed."""
    return {"pass": verdict, "fail": "invalid", "inconclusive": "inconclusive, add placebo data"}[outcome]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", required=True)
    ap.add_argument("--margin", type=float, required=True)
    ap.add_argument("--planned", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = gate(json.loads(Path(a.checks).read_text()), a.margin, a.planned)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(res["outcome"], {k: v["outcome"] for k, v in res["checks"].items()})


if __name__ == "__main__":
    main()

"""Pure core of T-7767 (train to saturation): design tables, horizon rule, KL and profit triggers, headroom fit, scoring.

No I/O and no torch, so everything here runs on wsl2 without touching a policy."""
from __future__ import annotations

import functools
import math
from statistics import mean

from placebo_gate import t_quantile as _t_quantile
from t7766_core import interval_score, rolling_slope, score_predictions  # noqa: F401  (re-exported for the scorer)

STUDY = "T-7767"
t_quantile = functools.lru_cache(maxsize=None)(_t_quantile)     # the bisection is slow and the arguments repeat
ARMS = ("base_cc", "slot_pool", "m2_pool", "oracle")
NAMES = dict(base_cc="Yang (2026) PPO", slot_pool="Valuation Slots", m2_pool="Belief Hypernetwork", oracle="Goal-Aware Oracle")
SEEDS = (401, 402)
HIDDEN, UPDATES, EVERY, START = 512, 6000, 250, 1000
INTERIM_MAX, INTERIM_MIN = 3000, 1500
LABEL = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
TABLES = tuple(LABEL)
N_DEALS = 1000
EVAL_BASE = 2_600_000                       # + 10,000 * (seed mod 100): 2,610,000 .. 2,620,999
CURVE_DEALS = (2_690_000, 300)              # Matched, the same deals at every checkpoint of every run
SMOKE_DEALS = 2_695_000
BANK_DEALS = (2_700_000, 32)                # states the KL is measured on
KL_TOL, KL_TOLS = 0.01, (0.01, 0.03, 0.1)   # nats per decision per 250 updates, primary and sensitivity
KL_K, KL_H = 0.1, 1.0
GAIN, SIGMA, FLAT_H = 1.0, 1.2, 4.5         # $ per 250 updates, least SD of a 250-update training block, trigger threshold


def eval_deals(seed):
    lo = EVAL_BASE + 10_000 * (seed % 100)
    return list(range(lo, lo + N_DEALS))


def horizon(progress, cap=INTERIM_MAX):
    """Largest multiple of EVERY that every run has reached, at most cap. Uses update counts only, never profit."""
    return min(cap, min(progress) // EVERY * EVERY) if progress else 0


def points_to_curve(upto):
    return list(range(0, upto + 1, EVERY))


# ---------------------------------------------------------------- KL drift
def drift(kl, lag=EVERY):
    """[(t, KL(pi_t || pi_{t-lag}))] from a {(new, old): value} matrix."""
    return sorted((a, v) for (a, b), v in kl.items() if a - b == lag)


def low_kl_cusum(points, tol=KL_TOL, k=KL_K, h=KL_H):
    """Page's CUSUM on log(tol / KL): it climbs only while the drift stays under tol. Path and first update over h."""
    s, path, at = 0.0, [], None
    for t, v in points:
        s = max(0.0, s + math.log(tol / max(v, 1e-12)) - k)
        path.append((t, s))
        if at is None and s > h:
            at = t
    return dict(path=path, at=at)


def lag_exponent(kl, t):
    """log2 of KL at lag 500 over KL at lag 250: 2 is steady directed motion, 1 a random walk, 0 a stationary jitter."""
    a, b = kl.get((t, t - 2 * EVERY)), kl.get((t, t - EVERY))
    return math.log2(a / b) if a and b else None


# ---------------------------------------------------------------- training profit
def blocks(rows, key="profit", size=EVERY):
    """[(end update, mean of key)] over complete blocks of `size` updates."""
    got = {}
    for r in rows:
        if r.get(key) is not None:
            got.setdefault((r["update"] - 1) // size, []).append((r["update"], r[key]))
    done = {r["update"] for r in rows}
    return [((b + 1) * size, mean(v for _, v in g)) for b, g in sorted(got.items()) if (b + 1) * size in done]


def flat_llr(ys, gain=GAIN, sigma=SIGMA):
    """log-likelihood ratio of "level" over "level plus gain per block", the unknown level projected out."""
    n = len(ys)
    mx = (n - 1) / 2
    sxx = n * (n * n - 1) / 12
    return (gain * gain * sxx / 2 - gain * sum((i - mx) * y for i, y in enumerate(ys))) / sigma ** 2


def block_sigma(ys, floor=SIGMA):
    """Noise SD of the blocks from their second differences (a trend cancels, curvature inflates it), at least floor."""
    d2 = [ys[i] - 2 * ys[i - 1] + ys[i - 2] for i in range(2, len(ys))]
    return max(floor, math.sqrt(sum(d * d for d in d2) / len(d2) / 6)) if len(d2) >= 2 else floor


def flat_cusum(points, gain=GAIN, floor=SIGMA, h=FLAT_H, window=12, start=START):
    """Page-type sequential test for "profit has stopped rising by gain per block": max over windows ending now.

    Only blocks that end after `start` count, because the first updates after imitation can stall and then rise. The noise
    SD at each step uses past blocks only."""
    path, at, ys = [], None, []
    for t, y in points:
        if t <= start:
            continue
        ys.append(y)
        sg = block_sigma(ys, floor)
        s = max([0.0] + [flat_llr(ys[-n:], gain, sg) for n in range(2, min(window, len(ys)) + 1)])
        path.append((t, s))
        if at is None and s > h:
            at = t
    return dict(path=path, at=at)


def headroom(points, betas=None):
    """R(t) = Rinf - a t^-beta (a >= 0) by profile least squares, with a 90% profile interval for Rinf - R(last).

    `identified` needs a positive a, an interior beta and a finite upper end inside the beta grid."""
    betas = betas or [0.05 * i for i in range(1, 61)]
    pts = [(t, y) for t, y in points if t > 0]
    n = len(pts)
    if n < 5:
        return None
    ys, my, fits = [y for _, y in pts], mean(y for _, y in pts), []
    for b in betas:
        f = [(t / 1000) ** -b for t, _ in pts]
        mf = mean(f)
        sxx = sum((x - mf) ** 2 for x in f)
        a = max(0.0, -sum((x - mf) * (y - my) for x, y in zip(f, ys)) / sxx)
        rinf = my + a * mf
        fits.append(dict(beta=b, a=a, rinf=rinf, sse=sum((y - rinf + a * x) ** 2 for x, y in zip(f, ys)), headroom=a * f[-1]))
    best = min(fits, key=lambda d: d["sse"])
    f90 = t_quantile(0.95, n - 3) ** 2
    ok = [d for d in fits if d["sse"] <= best["sse"] * (1 + f90 / (n - 3)) + 1e-9]
    edge = ok[0]["beta"] == betas[0]
    return dict(best, lo=min(d["headroom"] for d in ok), hi=None if edge else max(d["headroom"] for d in ok),
                identified=best["a"] > 0 and not edge and betas[0] < best["beta"] < betas[-1])


def run_summary(kl, rows, curve, upto):
    """The four diagnostics of one run up to update `upto`. curve: {update: [profit per fixed deal]}."""
    rows = [r for r in rows if r["update"] <= upto]
    dr = [(t, v) for t, v in drift(kl) if t <= upto]
    prof = blocks(rows)
    sec, tot = {}, 0.0
    for r in rows:
        tot += r["sec"]
        if r["update"] % EVERY == 0:
            sec[r["update"]] = tot / 3600
    kc = {str(tol): low_kl_cusum(dr, tol) for tol in KL_TOLS}
    fc = flat_cusum(prof)
    a, b = kc[str(KL_TOL)]["at"], fc["at"]
    cur = [(u, mean(v)) for u, v in sorted(curve.items()) if u <= upto]
    return dict(kl_drift=dr, kl_cusum=kc, lag_exponent=[(t, lag_exponent(kl, t)) for t, _ in dr if (t, t - 2 * EVERY) in kl],
                train_profit=prof, profit_trigger=fc, saturated_at=max(a, b) if a and b else None,
                slope3_train=[(prof[i][0], rolling_slope(prof[:i + 1])) for i in range(2, len(prof))],
                curve=cur, slope3_curve=[(cur[i][0], rolling_slope(cur[:i + 1])) for i in range(2, len(cur))],
                headroom=headroom(prof), wall_hours=sorted(sec.items()),
                entropy=blocks(rows, "ent"), value_loss=blocks(rows, "vf"), explained_variance=blocks(rows, "ev"))


# ---------------------------------------------------------------- inference
def pooled_intervals(cells, level=0.95):
    """{arm: [one value per seed]} -> {arm: mean, ci, p} with one within-arm variance shared by all arms.

    Two seeds give one degree of freedom per arm, so the variance is pooled. This assumes equal variances."""
    df = sum(len(v) - 1 for v in cells.values())
    s2 = sum((x - mean(v)) ** 2 for v in cells.values() for x in v) / df
    out = {}
    for a, v in cells.items():
        se = math.sqrt(s2 / len(v))
        q = t_quantile(0.5 + level / 2, df)
        out[a] = dict(mean=mean(v), seeds=list(v), ci=[mean(v) - q * se, mean(v) + q * se], p=t_two_sided(mean(v) / se, df) if se else None)
    return out, math.sqrt(s2), df


def t_two_sided(t, df, n=400):
    """Two-sided p value of a t statistic: Simpson's rule on the same integral that t_quantile inverts (pure)."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    h = math.atan(abs(t) / math.sqrt(df)) / n
    f = [math.cos(i * h) ** (df - 1) for i in range(n + 1)]
    return max(0.0, 1 - 2 * c * h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2])))


def holm(ps):
    """{id: p} -> {id: adjusted p}."""
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(ps) - i) * p))
        out[k] = run
    return out


def confirm(fam, arm="oracle"):
    """{endpoint: {p, ci, arm}} -> {endpoint: (adjusted p, verdict)}. Only the oracle's endpoints are tested, Holm
    over them. The other arms cannot be decided with 2 seeds and get no test."""
    adj = holm({k: v["p"] for k, v in fam.items() if v["arm"] == arm})
    return {k: (adj[k], verdict(v["ci"], adj[k])) if k in adj else (None, "descriptive") for k, v in fam.items()}


def verdict(ci, p_adj):
    if p_adj < 0.05:
        return "still improving" if ci[0] > 0 else "getting worse"
    return "unresolved"


def scale_forecast(p, lo, hi):
    """The sealed gain forecast is for 1000 to 3000 updates. For lo to hi its median scales with log training time."""
    m = p["median"] * math.log(hi / lo) / math.log(INTERIM_MAX / START)
    return dict(p, median=m, lo=m + p["lo"] - p["median"], hi=m + p["hi"] - p["median"])

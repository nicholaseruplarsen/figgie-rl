"""Pure core of T-7766 (frozen Valuation Slots + gated residual belief head): design tables, saturation diagnostics and
scoring. No I/O and no torch, so everything here runs on wsl2 without touching a policy."""
from __future__ import annotations

import math
from statistics import NormalDist, mean, stdev

from placebo_gate import t_quantile

STUDY = "T-7766"
SEEDS = tuple(range(301, 309))
INTERIM = SEEDS[:4]                         # the one planned look, no verdict and no stopping
POOL_ENC = "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"
# arm -> (feature kind, gate, where the head reads its belief: "base" = obs slots, "extra" = the 16 appended dims)
ARMS = {
    "ungated": (f"neon_slot:{POOL_ENC}", "none", "base"),
    "gated": (f"neon_slot:{POOL_ENC}", "entropy", "base"),
    "gated_temper": (f"neon_slot_temper:{POOL_ENC}", "entropy", "extra"),
    "gated_placebo": (f"neon_slot_shufbelief:{POOL_ENC}", "entropy", "extra"),
}
COMPARATORS = ("slot_pool", "m2_pool")
MODELS = COMPARATORS + tuple(ARMS)
DEALS = {"T_clean_rs": 1000, "T_eval": 1000, "T_heldout": 4000}       # Matched, Legacy, Unseen
LABEL = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
EVAL_BASE = 2_400_000                       # + 10,000 * (seed mod 100): 2,410,000 .. 2,483,999
CRN_DEALS = (2_500_000, 200)                # periodic greedy eval on T_clean_rs, the same deals at every checkpoint
BANK_DEALS = (2_510_000, 32)                # states the KL drift is measured on
GOALBLIND_DEALS = (2_520_000, 250)         # per seed and table, + 1000 * (seed mod 100 - 1), for the placebo gate
SMOKE_BASE = 2_530_000
EVERY = 250


def eval_deals(seed, table, base=EVAL_BASE):
    lo = base + 10_000 * (seed % 100)
    return list(range(lo, lo + DEALS[table]))


# ---------------------------------------------------------------- saturation diagnostics
def rolling_slope(points, k=3):
    """OLS slope of profit per 1000 updates over the last k (update, profit) points, or None before k points."""
    if len(points) < k:
        return None
    xs, ys = zip(*points[-k:])
    mx, my = mean(xs), mean(ys)
    return 1000.0 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def powerlaw_headroom(points, t0=50.0, alphas=None):
    """Fit R(t) = Rinf - a (t + t0)^-alpha with a >= 0 by grid search on alpha and least squares in (Rinf, a).

    headroom = Rinf - fitted R(last t). `identified` is False when the best alpha sits on the grid's edge or a = 0:
    the points then fix no asymptote and the headroom is only a lower-quality extrapolation."""
    alphas = alphas or [0.1 * i for i in range(1, 31)]
    if len(points) < 4:
        return None
    ts, ys = [p[0] for p in points], [p[1] for p in points]
    best = None
    for al in alphas:
        f = [(t + t0) ** -al for t in ts]
        mf, my = mean(f), mean(ys)
        a = -sum((x - mf) * (y - my) for x, y in zip(f, ys)) / sum((x - mf) ** 2 for x in f)
        a = max(a, 0.0)
        rinf = my + a * mf
        sse = sum((y - rinf + a * x) ** 2 for x, y in zip(f, ys))
        if best is None or sse < best["sse"] - 1e-12:
            best = dict(rinf=rinf, a=a, alpha=al, sse=sse, headroom=a * f[-1])
    best["identified"] = best["a"] > 0 and alphas[0] < best["alpha"] < alphas[-1]
    return best


def cusum(xs, target, k, h):
    """Two one-sided CUSUMs of xs around target with slack k and threshold h. Returns paths and first crossings."""
    up, dn, ups, dns = 0.0, 0.0, [], []
    for x in xs:
        up, dn = max(0.0, up + x - target - k), max(0.0, dn + target - x - k)
        ups.append(up)
        dns.append(dn)
    first = lambda v: next((i for i, s in enumerate(v) if s > h), None)     # noqa: E731
    return dict(up=ups, down=dns, first_up=first(ups), first_down=first(dns))


def sprt(deltas, ses, gain, alpha=0.05, beta=0.05):
    """Wald SPRT on profit deltas: H1 mean = gain per checkpoint against H0 mean = 0, Gaussian with known ses.

    Consecutive deltas share a checkpoint, so they are negatively correlated and the error rates are nominal only."""
    llr, path = 0.0, []
    lo, hi = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
    for d, se in zip(deltas, ses):
        llr += gain * (d - gain / 2) / se ** 2
        path.append(llr)
        if llr <= lo or llr >= hi:
            return dict(llr=path, decision="saturated" if llr <= lo else "still_improving", at=len(path) - 1)
    return dict(llr=path, decision="continue", at=None)


def saturation_summary(evals, train_rows, kl_tol=0.01, gain=1.0):
    """evals: [{update, kl, deals: [profit per CRN deal]}] in order. train_rows: train_log.jsonl rows.

    Reported only: no run stops early. gain is the profit per checkpoint interval that would count as still learning."""
    pts = [(e["update"], mean(e["deals"])) for e in evals]
    d, se = [], []
    for a, b in zip(evals, evals[1:]):
        diff = [y - x for x, y in zip(a["deals"], b["deals"])]
        d.append(mean(diff))
        se.append(max(stdev(diff) / math.sqrt(len(diff)), 1e-9))
    kls = [e["kl"] for e in evals[1:]]
    blocks = {}
    for r in train_rows:
        if r.get("profit") is not None:
            blocks.setdefault((r["update"] - 1) // 50, []).append(r)
    train_pts = [(mean(r["update"] for r in v), mean(r["profit"] for r in v)) for _, v in sorted(blocks.items())]
    traj = [dict(update=v[-1]["update"], **{k: mean(r[k] for r in v) for k in ("ent", "vf", "ev")})
            for _, v in sorted(blocks.items()) if all("ev" in r for r in v)]
    return dict(profit=pts, profit_delta=d, profit_delta_se=se, kl_drift=kls,
                slope3=[rolling_slope(pts[:i + 1]) for i in range(len(pts))],
                headroom_crn=powerlaw_headroom(pts), headroom_train=powerlaw_headroom(train_pts), trajectory=traj,
                cusum_kl=cusum([k / kl_tol for k in kls], 1.0, 0.25, 1.0),
                cusum_profit=cusum([x / s for x, s in zip(d, se)], 0.0, 0.5, 2.0),
                sprt_profit=sprt(d, se, gain))


# ---------------------------------------------------------------- scoring
def t_interval(values, level):
    n = len(values)
    h = t_quantile(0.5 + level / 2, n - 1) * stdev(values) / math.sqrt(n)
    return [mean(values) - h, mean(values) + h]


def interval_score(lo, hi, y, alpha=0.1):
    """Winkler (interval) score, IS90 at alpha = 0.1: width + 2/alpha times the miss distance. Lower is better."""
    return (hi - lo) + 2 / alpha * (max(0.0, lo - y) + max(0.0, y - hi))


def contrast(prof, a, b, table, seeds=SEEDS):
    """Per-seed mean over shared deals of profit[a] - profit[b]. prof[(model, seed)][table] is a per-deal list."""
    out = []
    for s in seeds:
        x, y = prof[(a, s)][table], prof[(b, s)][table]
        if len(x) != DEALS[table] or len(y) != DEALS[table]:
            raise ValueError(f"{a}/{b} s{s} {table}: {len(x)} and {len(y)} deals, want {DEALS[table]}")
        out.append(mean(p - q for p, q in zip(x, y)))
    return out


def verdict(ci, margin=None):
    """Superiority (margin None): the 95% interval against 0. Non-inferiority: its lower end against -margin."""
    lo, hi = ci
    if margin is None:
        return "yes" if lo > 0 else "no" if hi < 0 else "unresolved"
    return "yes" if lo > -margin else "no" if hi < -margin else "unresolved"


def reach(sd, n=8, level=0.95, power=0.8):
    """Smallest true effect a paired t test detects with the given power (normal approximation of the shift)."""
    se = sd / math.sqrt(n)
    return (t_quantile(0.5 + level / 2, n - 1) + NormalDist().inv_cdf(power)) * se


def score_predictions(preds, observed):
    """preds: {id: {lo, hi, median, ref_half}}; the reference forecast is [-ref_half, ref_half] ("no effect")."""
    rows = {}
    for i, p in preds.items():
        y = observed[i]
        rows[i] = dict(observed=y, hit=p["lo"] <= y <= p["hi"], is90=interval_score(p["lo"], p["hi"], y),
                       ref_is90=interval_score(-p["ref_half"], p["ref_half"], y), abs_err=abs(y - p["median"]))
    m, r = mean(v["is90"] for v in rows.values()), mean(v["ref_is90"] for v in rows.values())
    return dict(rows=rows, n=len(rows), hit_rate=mean(v["hit"] for v in rows.values()), mean_is90=m, ref_mean_is90=r,
                relative_winkler=m / r)

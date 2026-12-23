"""Pure core of T-7768 (does a world model help Figgie PPO against unseen opponents?): design tables and scoring rules.
No I/O and no torch. Interval, forecast and saturation maths come from t7766_core."""
from __future__ import annotations

from statistics import mean, stdev

import t7766_core as P

STUDY = "T-7768"
# block -> (arms, seeds), in run order. A alone answers the primaries, A+B is the free-card fallback, A+B+C the full design
BLOCKS = {"A": (("slots_wm", "slots_wm_shuf"), tuple(range(301, 305))),
          "B": (("hyper_wm", "hyper_wm_shuf"), tuple(range(301, 305))),
          "C": (("slots_wm", "slots_wm_shuf"), tuple(range(305, 309)))}
SEEDS = tuple(range(301, 309))
# arm -> (backbone = its model-free comparator, targets shuffled)
ARMS = {"slots_wm": ("slot_pool", False), "slots_wm_shuf": ("slot_pool", True),
        "hyper_wm": ("m2_pool", False), "hyper_wm_shuf": ("m2_pool", True)}
# evaluation-only lookahead with an arm's own final checkpoint
PLANS = {"slots_wm_plan": "slots_wm", "slots_wm_shuf_plan": "slots_wm_shuf", "hyper_wm_plan": "hyper_wm"}
FAMILY = {"slots": ("slot_pool", "slots_wm", "slots_wm_shuf", "slots_wm_plan", "slots_wm_shuf_plan"),
          "hyper": ("m2_pool", "hyper_wm", "hyper_wm_shuf", "hyper_wm_plan")}
MODELS = FAMILY["slots"] + FAMILY["hyper"]
COEF, UPDATES, ENVS, STEPS, HIDDEN = 0.5, 1000, 64, 256, 512
DEALS, LABEL, TABLES = P.DEALS, P.LABEL, tuple(P.DEALS)
EVAL_BASE = 2_600_000                       # + 10,000 * (seed mod 100): 2,610,000 .. 2,683,999
WMCHECK_DEALS = (2_700_000, 100)            # per seed and table, + 1000 * (seed mod 100 - 1)
SMOKE_BASE = 2_730_000
BIG_GAIN = 5.0                              # $ per game, about 8% of the +61.8 an oracle has over base on Unseen
SKILL_REAL, SKILL_SHUF = 0.05, 0.05         # manipulation check on the obs skill over the last 100 updates

PRIMARY = {"P1": ("slots_wm", "slot_pool", "T_heldout"), "P2": ("slots_wm", "slots_wm_shuf", "T_heldout")}
_PAIRS = {"slots_free": ("slots_wm", "slot_pool"), "slots_shuf": ("slots_wm", "slots_wm_shuf"),
          "slots_plan": ("slots_wm_plan", "slots_wm"), "slots_planshuf": ("slots_wm_shuf_plan", "slots_wm_shuf"),
          "hyper_free": ("hyper_wm", "m2_pool"), "hyper_shuf": ("hyper_wm", "hyper_wm_shuf"),
          "hyper_plan": ("hyper_wm_plan", "hyper_wm")}
SECONDARY = {f"{n}_{LABEL[t]}": (a, b, t) for n, (a, b) in _PAIRS.items() for t in TABLES
             if (a, b, t) not in PRIMARY.values()}


def eval_deals(seed, table, base=EVAL_BASE):
    return P.eval_deals(seed, table, base)


def seed_set(done, family):
    """Seeds a family is scored on (pure): whole blocks only, in run order, chosen by completion and never by outcome.
    done is the set of (model, seed) with a final evaluation."""
    out = []
    for b in ("A", "C") if family == "slots" else ("B",):
        seeds = BLOCKS[b][1]
        if not all((m, s) in done for m in FAMILY[family] for s in seeds):
            break
        out += seeds
    return tuple(out)


def manipulation(trains):
    """Per seed and arm: mean world-model skill over the last 100 updates. `ok` needs real dynamics learned on every
    seed and shuffled dynamics on none."""
    rows = {}
    for t in trains:
        last = [r for r in t["train"] if r["update"] > t["updates"] - 100]
        rows[f"{t['arm']}_s{t['seed']}"] = {k: mean(r[f"wm_{k}_skill"] for r in last) for k in ("obs", "rew", "lat")}
    ok = all((v["obs"] < SKILL_SHUF) if "_shuf_" in k else (v["obs"] > SKILL_REAL) for k, v in rows.items())
    return dict(ok=ok, rows=rows)


def joint(p1, p2, manip_ok):
    """The one-line answer from the two primary intervals: against 0 first, then against BIG_GAIN."""
    if not manip_ok:
        return "not a test: the world model was not learned"
    v = P.verdict(p1), P.verdict(p2)
    if v == ("yes", "yes"):
        return "helps"
    if "no" in v:
        return "hurts" if v == ("no", "no") else "does not help"
    return f"unresolved, a gain of ${BIG_GAIN:g} or more is excluded" if min(p1[1], p2[1]) < BIG_GAIN else "unresolved"


def contrast_row(prof, a, b, table, seeds, margin=0.0):
    """verdict: is the effect above the margin (yes), below it (no), or unresolved, by the 95% interval."""
    v = P.contrast(prof, a, b, table, seeds)
    ci = P.t_interval(v, 0.95)
    return dict(a=a, b=b, table=LABEL[table], mean=mean(v), sd=stdev(v), n_seeds=len(v), ci95=ci, ci90=P.t_interval(v, 0.90),
                seeds=v, margin=margin, verdict=P.verdict(ci, -margin), reach80=P.reach(stdev(v), len(v)))

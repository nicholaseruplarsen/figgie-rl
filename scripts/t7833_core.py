"""Pure functional core of T-7833: the run grid and the paired contrasts."""
from __future__ import annotations

from clip_core import eval_deals, holm, mean, t_interval  # noqa: F401  (eval_deals: the runner's deals)

TABLES = {"T_clean_rs": "Matched", "T_eval": "Legacy", "T_heldout": "Unseen"}
BASELINE = "base_cc_c0p2"                     # T-7798 fixed-pool PPO, h 512, seeds 501-506: existing per-deal profits

SP_SEEDS = (601, 602, 603, 604, 605, 606)     # seed 60k plays the deals of baseline seed 50k
SP_UPDATES, SP_ENVS = 500, 4096
SP_ARMS = {                                   # overrides of jax_ppo.Config, plus the initial weights
    "sp": dict(aux=0.5, league_frac=0.0, init="bc"),
    "sp_noaux": dict(aux=0.0, league_frac=0.0, init="bc"),
    "sp_league": dict(aux=0.5, league_frac=0.25, init="bc"),
    "sp_scratch": dict(aux=0.5, league_frac=0.0, init="random"),
}

C_SEEDS = (501, 502, 503, 504, 505, 506)
C_UPDATES, C_ENVS, C_STEPS = 1000, 64, 256    # the T-5894 / T-7798 recipe
C_CLIPS = (0.0015625, 0.003125, 0.00625, 0.0125)
C_REF = (512, 0.0125)                         # (hidden, clip) every other cell is compared with
C_CELLS = [(512, c) for c in C_CLIPS] + [(h, 0.0125) for h in (128, 256, 1024)]


def c_name(hidden, clip):
    return f"c_h{hidden}_c{f'{clip:g}'.replace('.', 'p')}"


C_NAMES = {c_name(h, c): (h, c) for h, c in C_CELLS}


def grid():
    """(name, seed) in run order: seed by seed, so a box that dies leaves whole paired blocks."""
    return ([(a, s) for s in SP_SEEDS for a in SP_ARMS], [(n, s) for s in C_SEEDS for n in C_NAMES])


def contrast(profit, arm, base, seeds, base_seeds):
    """Per table, arm - base over paired seeds. profit[(name, seed)][table] = per-deal profits."""
    return [dict(arm=arm, base=base, table=t, label=TABLES[t],
                 **t_interval([mean(profit[arm, s][t]) - mean(profit[base, b][t])
                               for s, b in zip(seeds, base_seeds)])) for t in TABLES]


def adjust(rows):
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
    return rows


def score(profit):
    """Primary: sp - baseline on Unseen (one test). Secondary families are Holm adjusted, each by itself."""
    sp_runs, c_runs = grid()
    need = sp_runs + c_runs + [(BASELINE, s) for s in C_SEEDS]
    missing = [k for k in need if k not in profit]
    if missing:
        raise ValueError(f"refusing to score: missing {missing}")
    sp = [r for a in SP_ARMS for r in contrast(profit, a, BASELINE, SP_SEEDS, C_SEEDS)]
    primary = next(r for r in sp if r["arm"] == "sp" and r["table"] == "T_heldout")
    ref = c_name(*C_REF)
    clips = [r for c in C_CLIPS[:-1] for r in contrast(profit, c_name(512, c), ref, C_SEEDS, C_SEEDS)]
    widths = [r for h in (128, 256, 1024) for r in contrast(profit, c_name(h, 0.0125), ref, C_SEEDS, C_SEEDS)]
    levels = [dict(arm=n, table=t, label=TABLES[t], **t_interval([mean(profit[n, s][t]) for s in seeds]))
              for n, seeds in [(a, SP_SEEDS) for a in SP_ARMS] + [(n, C_SEEDS) for n in [*C_NAMES, BASELINE]]
              for t in TABLES]
    return dict(primary=primary, self_play=adjust([r for r in sp if r is not primary]), clip=adjust(clips),
                width=adjust(widths), levels=levels)

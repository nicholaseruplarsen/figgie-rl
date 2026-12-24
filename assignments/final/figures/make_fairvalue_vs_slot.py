"""Same frozen belief, fixed trader vs PPO, and how long the recurrent core keeps a cue.

Sources: results/t7585/c1_score.json, results/cue_recall_v2/probe.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "assignments/final/figs_paper"))
import paper_style as ps  # noqa: E402

T7 = 2.364624  # two-sided 95% t quantile, df 7
SEEDS = range(301, 309)
DECISIONS = (60, 120, 239)


def interval(x):
    x = np.asarray(x, float)
    return x.mean(), T7 * x.std(ddof=1) / np.sqrt(len(x))


def gains(score):
    """Per-seed $/game gain from the frozen belief: fixed trader, slot PPO."""
    fixed = [score["level"][str(s)]["pool"] - score["level"][str(s)]["hand"] for s in SEEDS]
    ppo = [score["rl_level"][f"slot_pool_s{s}"] - score["rl_level"][f"base_cc_s{s}"] for s in SEEDS]
    rows = {r["id"]: r for r in score["rows"]}
    assert np.allclose(fixed, rows["C1a"]["per_seed"])
    assert np.allclose(np.subtract(ppo, fixed), rows["C1d"]["per_seed"])
    return np.array(fixed), np.array(ppo)


def main():
    score = json.loads((ROOT / "results/t7585/c1_score.json").read_text())
    cells = json.loads((ROOT / "results/cue_recall_v2/probe.json").read_text())["cells"]
    fixed, ppo = gains(score)

    ps.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.45), width_ratios=[1.05, 1])
    for f, p in zip(fixed, ppo):
        a.plot([0, 1], [f, p], color=ps.GRAY, lw=0.8, alpha=0.6, marker="o", ms=3)
    for x, v, c, dx in ((0, fixed, ps.BLUE, -0.17), (1, ppo, ps.GREEN, 0.17)):
        m, h = interval(v)
        a.errorbar(x + dx, m, h, fmt="D", color=c, ms=5, capsize=3, lw=1.6)
        a.text(x + dx * 1.45, m, f"+${m:.2f}", color=c, ha="right" if dx < 0 else "left",
               va="center", fontweight="bold", parse_math=False)
    a.axhline(0, color=ps.BLACK, lw=0.6)
    a.set_xticks([0, 1], ["FairValue\n(no learning)", "Valuation Slots\n(PPO)"])
    a.set_xlim(-0.75, 1.65)
    a.set_ylabel("Gain from the same belief ($/game)", parse_math=False)
    a.set_title("a  One belief, two traders")

    for name, label, color, marker in (("mingru", "minGRU", ps.BLUE, "o"), ("gru", "GRU", ps.RED, "s")):
        acc = [cells[f"{name}@{d}"]["acc"] for d in DECISIONS]
        mean = [np.mean(v) for v in acc]
        b.plot(DECISIONS, mean, color=color, marker=marker, ms=4, label=label)
        for d, v in zip(DECISIONS, acc):
            b.plot([d] * len(v), v, ".", color=color, ms=3, alpha=0.5)
        print(name, [round(float(m), 2) for m in mean])
    b.axhline(25, color=ps.BLACK, lw=0.8, ls=":")
    b.text(150, 27, "chance 25%", ha="center", va="bottom")
    b.set_xticks(DECISIONS)
    b.set_xlim(45, 254)
    b.set_ylim(15, 100)
    b.set_xlabel("Decisions since the cue")
    b.set_ylabel("Cue recall (%)")
    b.set_title("b  Recurrent memory")
    b.legend(loc="upper right")

    ps.assert_readable(fig, 5.5, min_pt=7.5)
    out = Path(__file__).with_name("fig_fairvalue_vs_slot_ppo")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)
    for name, v in (("fixed", fixed), ("ppo", ppo), ("extra", ppo - fixed)):
        print(name, *(round(float(z), 3) for z in interval(v)))
    print("ratio", round(float(ppo.mean() / fixed.mean()), 2))


if __name__ == "__main__":
    main()

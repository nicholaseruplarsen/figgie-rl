"""Figure for T-7799: diverse-opponent PPO on Matched, Legacy and Unseen, from results/t7799/score.json.

  uv run --with matplotlib python assignments/final/figs_paper/fig_fcp_diverse_opponents.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import paper_style as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TESTS = ("Matched", "Legacy", "Unseen")
ARMS = (("slot", "slot_dr", "Valuation Slots"), ("m2", "m2_dr", "Belief Hypernetwork"))
CONDS = (("matched", "Matched pool", P.GRAY, "o"), ("dr", "Diverse bots", P.GOLD, "s"),
         ("fcp", "Diverse bots + self-history", P.BLUE, "D"))


def bars(ax, rows, offset, color, marker, label):
    x = [i + offset for i in range(len(TESTS))]
    y = [r["mean"] for r in rows]
    err = [[r["mean"] - r["lo"] for r in rows], [r["hi"] - r["mean"] for r in rows]]
    ax.errorbar(x, y, yerr=err, fmt=marker, ms=4, color=color, lw=1.1, capsize=2, label=label)


def main():
    score = json.loads((ROOT / "results/t7799/score.json").read_text())
    P.apply()
    fig, axes = plt.subplots(2, 2, figsize=(P.NEURIPS_WIDTH, 4.1), sharex=True, sharey="row")
    for col, (suffix, arm, title) in enumerate(ARMS):
        top, bottom = axes[0, col], axes[1, col]
        for i, (cond, label, color, marker) in enumerate(CONDS):
            bars(top, [score["levels"][f"{arm}|{cond}|{t}"] for t in TESTS], (i - 1) * 0.2, color, marker, label)
            if cond != "matched":
                bars(bottom, [score["contrasts"][f"{cond}_vs_matched_{suffix}|{t}"] for t in TESTS],
                     (i - 1.5) * 0.2, color, marker, label)
        bottom.axhline(0, color=P.BLACK, lw=0.7)
        top.set_title(title)
        bottom.set_xticks(range(len(TESTS)), TESTS)
        bottom.set_xlim(-0.5, len(TESTS) - 0.5)
    axes[0, 0].set_ylabel("Profit per game")
    axes[1, 0].set_ylabel("Change vs. Matched pool")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    P.assert_readable(fig)
    out = Path(__file__).resolve().parents[1] / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_fcp_diverse_opponents.{ext}", dpi=200)


if __name__ == "__main__":
    main()

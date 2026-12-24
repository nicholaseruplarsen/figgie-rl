"""Forest plot of the clip contrast (0.0125 minus 0.2) from results/clip_x_arch/summary.json.

Usage: python make_clip_x_arch.py [summary.json] [out_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figs_paper"))
import paper_style as ps

ROWS = [("base_cc", "Yang (2026) PPO", ps.BLACK), ("slot_pool", "Valuation Slots", ps.GREEN),
        ("m2_pool", "Belief Hypernetwork", ps.BLUE), (None, "All three, pooled", ps.RED)]
TABLES = ["Matched", "Legacy", "Unseen"]


def rows_for(summary, table):
    cells = {r["arch"]: r for r in summary["cells"] if r["label"] == table}
    pooled = next(r for r in summary["pooled"] if r["label"] == table)
    return [cells[arch] if arch else pooled for arch, _, _ in ROWS]


def figure(summary):
    ps.apply()
    fig, axes = plt.subplots(1, 3, figsize=(ps.NEURIPS_WIDTH, 2.3), sharey=True, sharex=True)
    ys = [3.3, 2.3, 1.3, 0]
    for ax, table in zip(axes, TABLES):
        ax.axvline(0, color=ps.GRAY, lw=0.8)
        ax.axhline(0.65, color=ps.GRAY, lw=0.5, alpha=0.5)
        for y, r, (arch, _, color) in zip(ys, rows_for(summary, table), ROWS):
            ax.errorbar(r["mean"], y, xerr=r["half"], color=color, fmt="D" if arch is None else "o",
                        ms=5 if arch is None else 4.5, lw=1.4, capsize=2.5)
            ax.annotate(f"{r['mean']:+.2f}".replace("-", "\u2212"), (r["mean"], y), xytext=(0, 5), textcoords="offset points",
                        bbox=dict(fc="white", ec="none", pad=0.8),   # keeps the zero line out of the digits
                        ha="center", va="bottom", fontsize=7.5, color=color)
        ax.set_title(f"{table} opponents", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ys, [label for _, label, _ in ROWS])
    axes[0].set_ylim(-0.55, 4.05)
    fig.supxlabel("Profit gain from clip 0.0125 over 0.2 ($ per game, 95% interval over 6 seeds)", fontsize=8.5)
    ps.assert_readable(fig, min_pt=7.5)
    return fig


if __name__ == "__main__":
    src = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parents[2] / "results/clip_x_arch/summary.json")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else HERE)
    fig = figure(json.loads(src.read_text()))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_clip_x_arch.{ext}", dpi=200)

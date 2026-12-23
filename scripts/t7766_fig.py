"""T-7766 figure: greedy profit from Matched to Legacy to Unseen opponents, one line per model.

  python scripts/t7766_fig.py --summary results/t7766/summary.json --out results/t7766/fig_id_ood [--dark]"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LINES = [("slot_pool", "Valuation Slots", "#0072B2", "o", "-"), ("m2_pool", "Belief Hypernet", "#D55E00", "s", "-"),
         ("ungated", "Frozen Slots + ungated head", "#7F7F7F", "^", "--"), ("gated", "Frozen Slots + gated head", "#009E73", "D", "-")]
X = ["Matched", "Legacy", "Unseen"]


def draw(levels, dark=False):
    fg, bg = ("#E6E6E6", "#161616") if dark else ("#222222", "white")
    plt.rcParams.update({"font.size": 8, "text.color": fg, "axes.labelcolor": fg, "axes.edgecolor": fg, "xtick.color": fg,
                         "ytick.color": fg, "pdf.fonttype": 42, "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg})
    fig, ax = plt.subplots(figsize=(5.5, 2.9), constrained_layout=True)
    for i, (m, name, c, mk, ls) in enumerate(LINES):
        y = [levels[m][x]["mean"] for x in X]
        e = [levels[m][x]["ci95"][1] - v for x, v in zip(X, y)]
        ax.errorbar([k + 0.07 * (i - 1.5) for k in range(3)], y, yerr=e, color=c, marker=mk, ls=ls, ms=5, lw=1.8 if m == "gated" else 1.3,
                    elinewidth=1, capsize=2.5, label=name, zorder=3 + (m == "gated"))
    ax.axhline(0, color=fg, lw=0.6, alpha=0.5)
    ax.set_xticks(range(3), ["Matched\n(training pool)", "Legacy\nopponents", "Unseen\nopponents"])
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylabel("Profit per game ($)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dark", action="store_true")
    a = ap.parse_args()
    fig = draw(json.load(open(a.summary))["levels"], a.dark)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}{'_dark' if a.dark else ''}.{ext}", dpi=300)

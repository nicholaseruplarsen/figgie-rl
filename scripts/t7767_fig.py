"""T-7767 figure: training profit, policy KL drift and policy entropy against updates, with saturation markers.

  python scripts/t7767_fig.py results/t7767/interim.json OUTDIR     writes saturation_{light,dark}.{svg,pdf,png}"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7767_core as C  # noqa: E402

COLOR = dict(light=dict(oracle="#7A4FA3", m2_pool="#B35900", slot_pool="#0072B2", base_cc="#6B6B6B"),
             dark=dict(oracle="#C09BE6", m2_pool="#F0A04B", slot_pool="#6CB8EE", base_cc="#B0B0B0"))
INK = dict(light=("#1a1a1a", "#d9d9d9", "#ffffff"), dark=("#ececec", "#444444", "#161616"))
PANELS = (("train_profit", "Training profit\n($ per game)"), ("kl_drift", "Policy KL drift\n(nats per decision)"), ("entropy", "Policy entropy\n(nats)"))


def band(res, arm, key):
    """[(update, low, mean, high)] over the seeds of an arm (pure)."""
    runs = [dict(map(tuple, res["runs"][f"{arm}_s{s}"][key])) for s in C.SEEDS]
    return [(u, min(v), mean(v), max(v)) for u in sorted(runs[0]) for v in [[r[u] for r in runs]]]


def spread(ys, gap, lo=0.03, hi=0.98):
    """Label heights at least `gap` apart and within [lo, hi], moved as little as possible, in the order of ys (pure)."""
    order, out = sorted(range(len(ys)), key=lambda i: ys[i]), list(ys)
    for _ in range(200):
        for a, b in zip(order, order[1:]):
            push = max(0.0, gap - (out[b] - out[a])) / 2
            out[a], out[b] = out[a] - push, out[b] + push
        out = [min(max(y, lo), hi) for y in out]
    return out


def draw(res, theme):
    ink, grid, bg = INK[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": ink, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axs = plt.subplots(len(PANELS), 1, figsize=(5.5, 5.6 if len(PANELS) == 3 else 3.8), sharex=True, facecolor=bg,
                            gridspec_kw=dict(height_ratios=[0.8 if k == "entropy" else 1.25 for k, _ in PANELS]))
    fig.subplots_adjust(left=0.135, right=0.755, top=0.985, bottom=0.075, hspace=0.16)
    for ax, (key, label) in zip(axs, PANELS):
        ax.set_facecolor(bg)
        ax.set_ylabel(label)
        ax.grid(axis="y", color=grid, lw=0.5)
        ax.set_axisbelow(True)
        if key == "kl_drift":
            ax.set_yscale("log")
        ends = []
        for m in C.ARMS:
            b, c = band(res, m, key), COLOR[theme][m]
            u, lo, mid, hi = zip(*b)
            ax.fill_between(u, lo, hi, color=c, alpha=0.22, lw=0)
            ax.plot(u, mid, color=c, lw=1.5, solid_capstyle="round")
            ends.append((m, mid[-1]))
            for s in C.SEEDS:
                r = res["runs"][f"{m}_s{s}"]
                at = dict(kl_drift=r["kl_cusum"][str(C.KL_TOL)]["at"], train_profit=r["profit_trigger"]["at"]).get(key)
                if at:
                    ax.plot(at, dict(map(tuple, r[key]))[at], marker="o" if s == C.SEEDS[0] else "s", ms=5.5, mfc=bg, mec=c, mew=1.4, zorder=5, clip_on=False)
        if key == "kl_drift":
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(lo, C.KL_TOL * 0.7), hi)
            ax.axhline(C.KL_TOL, color=ink, lw=0.8, ls=(0, (4, 3)))
            ax.annotate("tolerance 0.01", (0, C.KL_TOL), xycoords=("axes fraction", "data"), xytext=(3, 3), textcoords="offset points", fontsize=7.5)
        ax.set_xlim(0, res["horizon"] * 1.01)
        pos = ax.transAxes.inverted().transform(ax.transData.transform([(0, y) for _, y in ends]))[:, 1]
        for (m, _), y in zip(ends, spread(list(pos), 0.115 if key != "entropy" else 0.18)):
            ax.annotate(C.NAMES[m], (1.015, y), xycoords="axes fraction", va="center", color=COLOR[theme][m], fontsize=7.5)
    axs[-1].set_xlabel("PPO updates")
    fig.align_ylabels(axs)
    return fig


def main():
    res, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        fig = draw(res, theme)
        for ext in ("svg", "pdf", "png"):
            fig.savefig(out / f"saturation_{theme}.{ext}", dpi=200, facecolor=fig.get_facecolor(), metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)


if __name__ == "__main__":
    main()

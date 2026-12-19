"""Draw the T-7612 figures from results/t7612/data (no training, no evaluation).

    python scripts/t7612_figures.py
"""
import collections
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t7612_core as C  # noqa: E402
from t7612_spec import DESIGNS, GAMES  # noqa: E402

RES = ROOT / "results/t7612"
W = 3.35
# Okabe-Ito colours, each with its own marker so colour is never the only cue
STYLE = {"Belief-Hypernet": ("#0072B2", "o"), "Valuation-Slots": ("#E69F00", "s"),
         "Concat-Belief": ("#009E73", "D"), "Belief-Mixture Heads": ("#CC79A7", "^")}
ORDER = ("Belief-Hypernet", "Valuation-Slots", "Concat-Belief", "Belief-Mixture Heads")
GREY = "#666666"
MINUS = "\u2212"
DEFAULT_CLIP, LO_CLIP, HI_CLIP = 0.2, 0.025, 1.6
SHARED_TRIAL = 3


def load(name):
    with open(RES / "data" / name) as f:
        return list(csv.DictReader(f))


# ---- pure: estimates ----
def scores_by_arm(rows):
    out = collections.defaultdict(dict)
    for r in rows:
        out[r["game"], r["arm"]][int(r["seed"])] = float(r["score"])
    return out


def estimates(S):
    """One record per game and design with raw gain, share of oracle gain and share of the random-to-oracle range."""
    out = []
    for g in GAMES:
        base = S[g.key, g.baseline]
        oracle = {s: 0.0 for s in base} if g.oracle == "0" else S[g.key, g.oracle] if g.oracle else None
        og = C.paired_gain(oracle, base, g.better) if oracle else None
        for d in DESIGNS:
            if d not in g.arms:
                continue
            arm = S[g.key, g.arms[d]]
            why = C.why_excluded(arm, base)
            if why:
                raise SystemExit(f"{g.key} {d}: {why}")
            gain = C.paired_gain(arm, base, g.better)
            rec = dict(game=g, design=d, n=len(gain), raw=C.t_interval(gain.values()))
            if oracle:
                rec.update(oracle_raw=C.t_interval(og.values()),
                           share=C.t_interval(C.oracle_share(arm, base, oracle, g.better).values()),
                           x=C.t_interval(C.range_share(og, oracle, g.floor, g.better).values()),
                           y=C.t_interval(C.range_share(gain, oracle, g.floor, g.better).values()))
            out.append(rec)
    return out


# ---- drawing ----
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "axes.titlesize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{name}.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(RES / name)


def mark(ax, x, y, e, design, horizontal=True):
    c, m = STYLE[design]
    err = [[e.mean - e.lo], [e.hi - e.mean]]
    ax.errorbar(x, y, **{"xerr" if horizontal else "yerr": err}, fmt=m, color=c, ms=3.6, mew=0, elinewidth=0.9,
                zorder=3)


def design_key(fig, designs, y, ncol=2):
    h = [Line2D([], [], color=STYLE[d][0], marker=STYLE[d][1], ms=3.8, mew=0, lw=0.9, label=d) for d in designs]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=6.8,
               handlelength=1.6, columnspacing=1.4, labelspacing=0.35)


def rows_panel(ax, recs, field, label):
    games = list(dict.fromkeys(r["game"].key for r in recs))
    for i, k in enumerate(games):
        rs = sorted((r for r in recs if r["game"].key == k), key=lambda r: ORDER.index(r["design"]))
        for r, dy in zip(rs, C.dodge(len(rs), 0.19)):
            mark(ax, r[field].mean, i + dy, r[field], r["design"])
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f4f4", zorder=0, lw=0)
    ax.set_yticks(range(len(games)), [label(next(r for r in recs if r["game"].key == k)) for k in games])
    ax.set_ylim(len(games) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="black", lw=0.7, zorder=1)
    ax.spines["left"].set_visible(False)


def fig1(est):
    by = {k: sorted((r for r in est if r["game"].group == k), key=lambda r: -r["x"].mean if "x" in r else 0)
          for k in ("trained", "clairvoyant", "none")}
    fig, axs = plt.subplots(3, 1, figsize=(W, 6.8), gridspec_kw={"height_ratios": [7.6, 2.4, 2.6]})
    fig.subplots_adjust(left=0.37, right=0.965, top=0.905, bottom=0.058, hspace=0.6)

    def with_oracle(r):
        g = r["game"]
        return f"{g.label.replace(', familiar', chr(10) + 'familiar')}\noracle {g.unit.format(r['oracle_raw'].mean).replace('-', MINUS)}"

    rows_panel(axs[0], by["trained"], "share", with_oracle)
    rows_panel(axs[1], by["clairvoyant"], "share", with_oracle)
    rows_panel(axs[2], by["none"], "raw", lambda r: r["game"].label)
    for ax in axs[:2]:
        ax.set_xlim(-60, 106)
        ax.set_xticks([-50, -25, 0, 25, 50, 75, 100])
        ax.axvline(100, color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
    axs[0].set_xlabel("gain, % of the trained oracle's gain")
    axs[1].set_xlabel("gain, % of the gap to zero regret")
    axs[2].set_xlabel("gain in points (scores run 0 to 25)")
    axs[2].set_xlim(-0.8, 6.4)
    for ax, t in zip(axs, ("Trained oracle (same network told the truth)", "Exact best response as the oracle",
                           "No oracle: Hanabi with unseen partners, raw points")):
        ax.text(-0.585, 1.02, t, transform=ax.transAxes, fontsize=7.2, va="bottom", weight="bold")
    design_key(fig, ORDER, 0.995)
    save(fig, "fig1_strength_across_games")


SHORT = {"figgie_h512": "1", "figgie_h128": "2", "liars_300": "3", "liars_900": "4", "hanabi_sp": "5", "leduc": "6",
         "adaptive_rps": "7", "leduc_ns": "8", "liars_dice_ns": "9"}
NUDGE = {"liars_900": 1.3, "hanabi_sp": -1.0}  # these two sit at almost the same x
SIDE = {"hanabi_sp": "below", "liars_300": "below", "leduc": "left", "leduc_ns": "below",
        ("Belief-Hypernet", "hanabi_sp"): "above", ("Belief-Mixture Heads", "liars_300"): "above"}


def fig2(est):
    rs = [r for r in est if "x" in r]
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.955, bottom=0.265, hspace=0.2, wspace=0.08)
    for ax, d in zip(axs.flat, ORDER):
        c, m = STYLE[d]
        ax.plot([0, 90], [0, 90], color=GREY, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.axhline(0, color="black", lw=0.6, zorder=1)
        for r in (r for r in rs if r["design"] == d):
            k, x, y = r["game"].key, r["x"], r["y"]
            px = x.mean + NUDGE.get(k, 0)
            ax.errorbar(px, y.mean, xerr=[[x.mean - x.lo], [x.hi - x.mean]], yerr=[[y.mean - y.lo], [y.hi - y.mean]],
                        fmt=m, color=c, mfc=c if r["game"].group == "trained" else "white", ms=3.4, mew=0.8,
                        elinewidth=0.7, zorder=3)
            side = SIDE.get((d, k)) or SIDE.get(k, "above")
            at, off, ha, va = {"above": ((px, y.hi), (0, 1.5), "center", "bottom"),
                               "below": ((px, y.lo), (0, -2), "center", "top"),
                               "left": ((px, y.mean), (-4, 1), "right", "bottom")}[side]
            ax.annotate(SHORT[k], at, xytext=off, textcoords="offset points", ha=ha, va=va, fontsize=6.5)
        ax.set_title(d, color="black", pad=3)
        ax.set_xlim(-3, 88)
        ax.set_ylim(-25, 72)
        ax.set_xticks([0, 25, 50, 75])
        ax.set_yticks([0, 25, 50])
    axs[0, 0].text(37, 47, "oracle's\nfull gain", fontsize=6, color=GREY, ha="right", va="center")
    fig.supxlabel("oracle gain, % of the random-to-oracle range", fontsize=7, y=0.195)
    fig.supylabel("captured gain, same units", fontsize=7, x=0.005)
    names = {g.key: g.label.replace(", width", "") for g in GAMES}
    items = [f"{n} {names[k]}" for k, n in SHORT.items()]
    for j, (x, part) in enumerate(((0.03, items[:5]), (0.55, items[5:] + ["(open marks: oracle is the exact", " best response, not a network)"]))):
        fig.text(x, 0.17, "\n".join(part), fontsize=6.3, va="top", linespacing=1.35)
    save(fig, "fig2_oracle_vs_captured")


PANELS = [(o, t) for o in ("adamw", "muon") for t in ("random", "protein")]
OPT = {"adamw": "AdamW", "muon": "Muon"}
TUNER = {"random": "random", "protein": "PROTEIN"}
SHAPE = {"none": ("o", "feed-forward core"), "mingru": ("^", "minGRU core")}


def clip_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.0172, 2.35)
    ax.set_xticks([0.025, 0.1, 0.2, 0.4, 1.6], ["0.025", "0.1", "0.2", "0.4", "1.6"])
    ax.minorticks_off()
    ax.axvline(DEFAULT_CLIP, color="black", lw=0.8, zorder=1)
    for v in (LO_CLIP, HI_CLIP):
        ax.axvline(v, color=GREY, lw=0.7, ls=":", zorder=1)


def tuner_grid(trials, draw, norm, cmap, cbar_label, ylabel):
    fig, axs = plt.subplots(2, 2, figsize=(W, 4.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.95, bottom=0.275, hspace=0.17, wspace=0.07)
    for ax, (opt, tuner) in zip(axs.flat, PANELS):
        rows = [r for r in trials if r["opt"] == opt and r["tuner"] == tuner]
        clip_axis(ax)
        draw(ax, rows, norm, cmap)
        ax.set_title(f"{OPT[opt]}, {TUNER[tuner]} ({len(rows)})", pad=3)
    fig.supxlabel("clip coefficient (log scale)", fontsize=7, y=0.2)
    fig.supylabel(ylabel, fontsize=7, x=0.005)
    h = [Line2D([], [], color=GREY, marker=m, ms=4, lw=0, label=n) for m, n in SHAPE.values()]
    h += [Line2D([], [], color="black", lw=0.8, label="default clip 0.2"),
          Line2D([], [], color=GREY, lw=0.8, ls=":", label="search limits"),
          Line2D([], [], color="#D55E00", marker="o", mfc="none", ms=6, lw=0, label="one shared proposal")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 0.192), ncol=1, frameon=False, fontsize=6.5,
               labelspacing=0.35, handlelength=1.5)
    cax = fig.add_axes([0.53, 0.115, 0.43, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, orientation="horizontal")
    cb.set_label(cbar_label, fontsize=6.8, labelpad=2)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.5)
    return fig, axs, cb


def points(ax, rows, x, y, colour, norm, cmap):
    for core, (m, _) in SHAPE.items():
        i = [j for j, r in enumerate(rows) if r["core"] == core]
        ax.scatter(x[i], y[i], c=colour[i], norm=norm, cmap=cmap, marker=m, s=12 if m == "o" else 16, lw=0.45,
                   edgecolors="black", zorder=3)
        j = [j for j in i if rows[j]["tuner"] == "protein" and rows[j]["trial"] == SHARED_TRIAL]
        ax.scatter(x[j], y[j], marker="o", s=50, facecolors="none", edgecolors="#D55E00", lw=1.0, zorder=4)


YLIM = (-21, 22)


def draw_score(ax, rows, norm, cmap):
    x = C.spread_ties([r["clip"] for r in rows], 0.12, 0.3)
    y = np.array([r["score"] for r in rows])
    shown = np.maximum(y, YLIM[0] + 2.5)
    points(ax, rows, x, shown, np.array([r["lr"] for r in rows]), norm, cmap)
    for i in np.flatnonzero(y < YLIM[0]):
        ax.annotate(f"{y[i]:.1f}".replace("-", "\u2212"), (x[i], shown[i]), xytext=(5, 0),
                    textcoords="offset points", fontsize=6, va="center")
    ax.axhline(0, color="#bbbbbb", lw=0.6, zorder=0)
    ax.set_ylim(*YLIM)


def draw_plane(ax, rows, norm, cmap):
    x = np.array([r["clip"] for r in rows])
    pairs = [(round(np.log2(r["clip"]), 4), round(np.log2(r["lr"]), 4)) for r in rows]
    for p in set(pairs):
        i = [j for j, q in enumerate(pairs) if q == p]
        x[i] = C.spread_ties(x[i], 0.22, 0.45)
    y = np.array([r["lr"] for r in rows])
    points(ax, rows, x, y, np.array([r["score"] for r in rows]), norm, cmap)
    ax.set_yscale("log")
    ax.set_ylim(2.2e-5, 2.9e-3)
    ax.set_yticks([3e-5, 1e-4, 3e-4, 1e-3], ["3e-5", "1e-4", "3e-4", "1e-3"])
    ax.minorticks_off()


def typed(rows):
    return [dict(r, trial=int(r["trial"]), clip=float(r["clip"]), lr=float(r["lr"]), score=float(r["score"]))
            for r in rows]


def fig3(trials):
    fig, _, cb = tuner_grid(trials, draw_score, LogNorm(3e-5, 2e-3), "viridis", "learning rate (log scale)",
                            "score, $ per game")
    cb.set_ticks([3e-5, 1e-4, 3e-4, 1e-3], labels=["3e-5", "1e-4", "3e-4", "1e-3"])
    save(fig, "fig3_tuner_clip_vs_score")


def fig4(trials):
    fig, _, cb = tuner_grid(trials, draw_plane, Normalize(-10, 18), "cividis", "score, $ per game",
                            "learning rate (log scale)")
    cb.set_ticks([-10, 0, 10, 18], labels=["\u2264 \u221210", "0", "10", "18"])
    save(fig, "fig4_tuner_clip_by_lr")


def main():
    style()
    est = estimates(scores_by_arm(load("per_seed.csv")))
    fig1(est)
    fig2(est)
    trials = typed(load("trials.csv"))
    fig3(trials)
    fig4(trials)


if __name__ == "__main__":
    main()

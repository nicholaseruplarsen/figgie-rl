"""Figures 1-5 of the final paper (main.tex), drawn from primary artifacts only.

Sources (read-only):
  NOTES = ~/.neurath/notes/data                          CSV snapshots of the KB charts
    figgie-t5894-confirm.csv        T-5894 sealed confirm: arm x width x table, per-seed profit s301..s308
    figgie-neon-e1-voi-grid-2d.csv  Neon-E1 2-D value-of-information grid + fitted law per (table, actor)
    figgie-neon-e2a-quotes-trades.csv, figgie-neon-e2a-h4-symmetry.csv   Neon-E2a / H4 (CI90)
    figgie-belief-6607-arms.csv     #6607 belief-value eval (CI90)
  T5894 = ~/worktrees/figgie-rl/t5894/results/t5894/enc_fragility/*.json   frozen-encoder fragility
  IIG   = ../../../../iig-belief/report/tables.tex values (copied below with the table they come from)
  REPO/runs/memory-diag/transformer_s1/common_probe.json  (Full-Figgie probe mirage, accuracy)

Every T-5894 contrast is recomputed here from per-seed values: pooled = mean of the h128 and h512 runs
of a seed, 95% t-interval over the 8 seeds (df = 7); the script asserts the sealed P1-P8 numbers.

usage: ~/.venvs/figgie-cpu/bin/python3 make_final_figs.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NOTES = Path.home() / ".neurath/notes/data"
T5894 = Path.home() / "worktrees/figgie-rl/t5894/results/t5894"

# ---------------------------------------------------------------- style
INK, MUTE, FAINT, HAIR = "#1E293B", "#64748B", "#94A3B8", "#E2E8F0"
GREY = "#A3ADBB"     # no belief / placebo (base_cc, oracle_placebo)
AMBER = "#D08A0E"    # raw belief channels (raw_exog, raw_bneck16)
TEAL = "#0E8C8C"     # structured per-suit slots (slot_exog)
COBALT = "#2D5BD0"   # goal-conditioned hypernetwork (M2) and M1
CORAL = "#E0573F"    # true hidden state (oracle)
TINT = {"#8391A5": "#EEF1F5", TEAL: "#DDF0EF", COBALT: "#E1E8FA", AMBER: "#F8EBD3", CORAL: "#FBE2DC", GREY: "#EEF1F5"}
ARM_C = {"oracle_placebo": GREY, "base_cc": GREY, "raw_exog": AMBER, "raw_bneck16": AMBER,
         "slot_exog": TEAL, "m2": COBALT, "oracle": CORAL}
ARM_L = {"oracle_placebo": "Goal-Blind Placebo", "base_cc": "Yang (2026) PPO", "raw_exog": "Concatenated Belief",
         "raw_bneck16": "Compressed (16-d)", "slot_exog": "Valuation Slots", "m2": "Belief Hypernetwork",
         "oracle": "Goal-Aware Oracle"}
W = 5.5  # NeurIPS \textwidth in inches; figures are drawn at print size

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Aptos", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Aptos", "mathtext.it": "Aptos:italic",
    "mathtext.bf": "Aptos:bold", "mathtext.sf": "Aptos",
    "font.size": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 5, "axes.labelsize": 7.5, "axes.labelcolor": INK, "axes.edgecolor": MUTE,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": HAIR, "grid.linewidth": 0.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "xtick.color": MUTE, "ytick.color": MUTE, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "text.color": INK, "legend.fontsize": 7, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.015, "pdf.fonttype": 42, "figure.facecolor": "white",
})


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def rows(name):
    with open(NOTES / name) as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- T-5894 core (pure)
SEEDS = [f"s{s}" for s in range(301, 309)]
TABLES = ["T_clean_rs", "T_clean", "T_eval", "T_heldout"]


def load_confirm():
    out = {}
    for r in rows("figgie-t5894-confirm.csv"):
        out[(r["arm"], int(r["width"]), r["table"])] = np.array([float(r[s]) for s in SEEDS])
    return out


def tci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def pooled(d, arm, table):
    return (d[(arm, 128, table)] + d[(arm, 512, table)]) / 2


def load_summary():
    """Contrast lines of the primary analysis output (scripts/t5894_analyze.py, per-deal full precision)."""
    out = {}
    for line in (T5894 / "confirm_optA_summary.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 4 and "|" in parts[0] and parts[2] == "±":
            out[parts[0]] = (float(parts[1]), float(parts[3]))
    return out


SUMMARY = load_summary()


def contrast(d, a, b, table="T_clean_rs"):
    m, h = tci(pooled(d, a, table) - pooled(d, b, table))  # recomputed from 3-decimal per-seed values
    pm, ph = SUMMARY[f"{a}-{b}|pooled|{table}"]
    assert abs(m - pm) < 0.01 and abs(h - ph) < 0.01, (a, b, table, m, pm)
    return pm, ph


def width_contrast(d, arm, table="T_clean_rs"):
    m, h = tci(d[(arm, 512, table)] - d[(arm, 128, table)])
    pm, ph = SUMMARY[f"{arm}(h512)-{arm}(h128)|{table}"]
    assert abs(m - pm) < 0.01 and abs(h - ph) < 0.01, (arm, table, m, pm)
    return pm, ph


SEALED = [  # id, a, b, sealed interval, registered mean +- 95% (CONFIRM_RESULT.md)
    ("P1", "slot_exog", "base_cc", (4, 20), (9.93, 2.35)),
    ("P2", "slot_exog", "raw_bneck16", (3, 17), (8.75, 2.83)),
    ("P3", "m2", "slot_exog", (-4, 12), (8.26, 2.09)),
    ("P4", "m2", "base_cc", (8, 26), (18.19, 2.55)),
    ("P5", "raw_exog", "base_cc", (-4, 6), (2.81, 2.75)),
    ("P6", "oracle", "base_cc", (65, 93), (77.46, 5.40)),
    ("P7", "base_cc", "oracle_placebo", (-5, 5), (0.80, 1.29)),
    ("P8", "oracle@512", "oracle@128", (5, 22), (16.52, 6.04)),
]


def sealed_values(d):
    out = []
    for pid, a, b, iv, reg in SEALED:
        m, h = width_contrast(d, "oracle") if pid == "P8" else contrast(d, a, b)
        assert abs(m - reg[0]) < 0.006 and abs(h - reg[1]) < 0.006, (pid, m, h, reg)
        out.append((pid, a, b, iv, m, h))
    return out


# ---------------------------------------------------------------- drawing helpers
def box(ax, x, y, w, h, text, fc="white", ec=INK, lw=0.7, fs=7, color=INK, weight="normal", r=0.02, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                mutation_aspect=kw.pop("aspect", 1)))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.15)


def arrow(ax, p, q, color=INK, lw=0.7, style="-|>", ms=6, cs="arc3", **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0, **kw))


def badge(ax, x, y, text, color, fs=7, ha="left", va="center", transform=None):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color="white", weight="bold",
            transform=transform or ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", fc=color, ec="none"))


# ---------------------------------------------------------------- Figure 0: Figgie deal snapshot (8817-inspired)
def fig0_deal():
    """One-glance vector snapshot of a real 4-player Figgie deal (Deal 400000, Tick 73/240)."""
    fig = plt.figure(figsize=(W, 2.55))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100), ax.set_ylim(0, 46), ax.axis("off")

    # Left card: Agent view (belief & 257-action output)
    ax.add_patch(FancyBboxPatch((0.6, 1.0), 34.4, 44.0, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="#FAFAF7", ec=HAIR, lw=0.8))
    ax.text(2.4, 42.6, "AGENT VIEW", fontsize=6.4, weight="bold", color=MUTE, va="center")
    ax.text(33.2, 42.6, "Tick 73 / 240", fontsize=6.4, color=MUTE, ha="right", va="center")
    ax.text(2.4, 39.2, "Valuation Slots · Seed 101", fontsize=7.6, weight="bold", color=COBALT, va="center")
    ax.text(2.4, 36.2, "Inferred goal posterior  P(goal | order flow)", fontsize=6.2, color=MUTE, va="center")

    suits = [("♠", "3 held", 0.02, INK), ("♣", "3 held", 0.01, INK),
             ("♥", "1 held", 0.00, CORAL), ("♦", "2 held", 0.97, CORAL)]
    for i, (sym, htxt, prob, sc) in enumerate(suits):
        y = 32.5 - i * 3.55
        ax.text(2.6, y, sym, fontsize=8.0, color=sc, va="center", ha="center", fontfamily="DejaVu Sans")
        ax.text(5.2, y, htxt, fontsize=6.4, color=INK, va="center")
        bx, bw = 12.2, 16.5
        ax.add_patch(FancyBboxPatch((bx, y - 0.7), bw, 1.4, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc="#E2E8F0", ec="none"))
        if prob > 0.005:
            ax.add_patch(FancyBboxPatch((bx, y - 0.7), max(0.7, bw * prob), 1.4,
                                        boxstyle="round,pad=0,rounding_size=0.4",
                                        fc=CORAL if prob > 0.5 else INK, ec="none"))
        ax.text(33.2, y, f"{prob:.2f}", fontsize=6.4, color=CORAL if prob > 0.5 else MUTE,
                weight="bold" if prob > 0.5 else "normal", ha="right", va="center")

    ax.plot([2.2, 33.2], [19.4, 19.4], color=HAIR, lw=0.7)
    ax.text(2.4, 17.0, "POLICY OUTPUT · 257 DISCRETE ACTIONS", fontsize=6.1, weight="bold", color=MUTE, va="center")
    pills = [("noop 0%", 2.4, 7.2, "#F1F5F9", MUTE), ("bid 18%", 10.2, 7.0, "#E1E8FA", COBALT),
             ("ask 82%", 17.8, 7.6, COBALT, "white"), ("lift/hit 0%", 26.0, 7.3, "#F1F5F9", MUTE)]
    for txt, px, pw, fc, tc in pills:
        ax.add_patch(FancyBboxPatch((px, 12.5), pw, 2.9, boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=fc, ec="none"))
        ax.text(px + pw / 2, 13.95, txt, fontsize=5.8, color=tc, weight="bold" if fc == COBALT else "normal",
                ha="center", va="center")

    ax.add_patch(FancyBboxPatch((2.4, 7.5), 30.8, 3.8, boxstyle="round,pad=0,rounding_size=0.7",
                                fc="#EBF2FF", ec=COBALT, lw=0.7))
    ax.text(3.6, 9.4, "Top action:  ask ♣ $12", fontsize=6.7, weight="bold", color=COBALT, va="center",
            fontfamily="DejaVu Sans")
    ax.text(32.0, 9.4, "p = 0.048", fontsize=6.1, color=MUTE, ha="right", va="center")

    ax.text(2.4, 4.6, r"Next:  ask ♥ \$13 (0.040)  ·  ask ♥ \$15 (0.038)", fontsize=5.7, color=MUTE, va="center",
            fontfamily="DejaVu Sans")
    ax.text(2.4, 2.3, "46 actions masked infeasible · 211 legal actions", fontsize=5.6, color=FAINT, va="center")

    # Right card: 4-player market table
    ax.add_patch(FancyBboxPatch((36.6, 1.0), 62.8, 44.0, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="white", ec=HAIR, lw=0.8))
    ax.text(38.6, 42.6, "FOUR-PLAYER CONTINUOUS MARKET · DEAL 400000", fontsize=6.5, weight="bold",
            color=INK, va="center")
    ax.text(97.6, 42.6, r"Pot \$200 · \$10 / goal card", fontsize=6.2, color=MUTE, ha="right", va="center")

    col_x = [60.8, 69.2, 77.6, 86.0]
    col_info = [("♠", "10 in deck", INK), ("♣", "8 in deck", INK),
                ("♥", "10 in deck", CORAL), ("♦", "12 in deck", CORAL)]
    # Dashed gold highlight on hidden goal suit (Hearts)
    ax.add_patch(FancyBboxPatch((73.8, 13.6), 7.6, 26.8, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="#FEFCE8", ec="#B8860B", lw=0.9, ls=(0, (2.5, 1.8)), zorder=1))
    ax.text(77.6, 12.1, "GOAL · hidden", fontsize=5.8, weight="bold", color="#9A7000", ha="center", va="center")

    for cx, (sym, sub, sc) in zip(col_x, col_info):
        ax.text(cx, 38.6, sym, fontsize=9.2, color=sc, ha="center", va="center", zorder=2, fontfamily="DejaVu Sans")
        ax.text(cx, 35.9, sub, fontsize=5.5, color=MUTE, ha="center", va="center", zorder=2)
    ax.text(94.2, 36.8, "cash", fontsize=6.0, color=MUTE, ha="center", va="center")

    players = [
        ("Valuation Slots", COBALT, "#EFF6FF", [3, 3, 1, 2], ["", "a12", "a15", ""], "$315"),
        ("Trades-Only Slots", TEAL, "white", [2, 2, 2, 5], ["", "a8", "", ""], "$290"),
        ("Concatenated Belief", AMBER, "white", [1, 2, 6, 4], ["", "", "", "b5 a17"], "$265"),
        ("Yang (2026) PPO", "#8391A5", "white", [4, 1, 1, 1], ["", "a8", "", "b1"], "$330"),
    ]
    for r, (pname, pc, rfc, counts, quotes, cash) in enumerate(players):
        ry = 30.8 - r * 4.95
        if r == 0:
            ax.add_patch(FancyBboxPatch((38.2, ry - 2.05), 59.6, 4.1, boxstyle="round,pad=0,rounding_size=0.6",
                                        fc=rfc, ec="none", zorder=0))
        ax.add_patch(FancyBboxPatch((38.8, ry - 0.75), 1.4, 1.5, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=pc, ec="none", zorder=2))
        ax.text(41.1, ry, pname, fontsize=6.4, weight="bold" if r == 0 else "normal",
                color=INK, va="center", zorder=2)
        for cx, cnt, q in zip(col_x, counts, quotes):
            ax.add_patch(FancyBboxPatch((cx - 3.0, ry - 1.75), 6.0, 3.5, boxstyle="round,pad=0,rounding_size=0.5",
                                        fc="white", ec=HAIR, lw=0.6, zorder=2))
            ax.text(cx, ry + (0.45 if q else 0.0), str(cnt), fontsize=7.0, weight="bold",
                    color=CORAL if (cx == col_x[2] and cnt >= 6) else INK, ha="center", va="center", zorder=3)
            if q:
                ax.text(cx, ry - 0.95, q, fontsize=5.1, color=pc, ha="center", va="center", zorder=3)
        ax.text(94.2, ry, cash, fontsize=6.6, color=INK, ha="center", va="center", zorder=2)

    # Order book & public trade tape
    ax.plot([38.2, 97.6], [10.3, 10.3], color=HAIR, lw=0.7)
    ax.text(38.6, 8.1, "BOOK", fontsize=6.1, weight="bold", color=INK, va="center")
    ax.text(38.6, 5.8, "best bid / ask", fontsize=5.5, color=MUTE, va="center")
    book_vals = [("– / –", MUTE), ("– / $8", TEAL), ("– / $15", COBALT), (r"\$5 / \$17", AMBER)]
    for cx, (btxt, bc) in zip(col_x, book_vals):
        ax.text(cx, 7.2, btxt, fontsize=6.3, color=bc, ha="center", va="center")

    ax.text(38.6, 3.1, "TAPE", fontsize=6.1, weight="bold", color=INK, va="center")
    ax.text(46.0, 3.1, "4 trades:", fontsize=5.7, color=MUTE, va="center")
    tape = [("♥ $15", CORAL), ("♦ $10", CORAL), ("♦ $10", CORAL), ("♦ $10", CORAL)]
    for i, (ttxt, tc) in enumerate(tape):
        ax.text(56.5 + i * 9.8, 3.1, ttxt, fontsize=6.4, weight="bold", color=tc, va="center",
                fontfamily="DejaVu Sans")

    save(fig, "fig0_figgie_deal")


# ---------------------------------------------------------------- Figure 1: interfaces
SLOTS = list(range(45, 57)) + list(range(65, 69))  # M2_IDX, figgie/rl/ladder: 16 per-suit belief slots


def obs_strip(ax, x0, y0, w, h, slot_color, extra=0, extra_color=None, extra_label=None):
    """85-dim policy observation (69 obs + 16 flow); the 16 belief slots are coloured."""
    n = 85
    cw = w / n
    for i in range(n):
        c = slot_color if i in SLOTS else "#F1F5F9"
        ax.add_patch(Rectangle((x0 + i * cw, y0), cw, h, fc=c, ec="none"))
    ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=MUTE, lw=0.5))
    if extra:
        ew = extra
        ax.add_patch(Rectangle((x0 + w + 0.012, y0), ew, h, fc=extra_color, ec=MUTE, lw=0.5))
        ax.text(x0 + w + 0.012 + ew / 2, y0 + h / 2, extra_label, ha="center", va="center", fontsize=6.5,
                color="white", weight="bold")


def fig1():
    fig = plt.figure(figsize=(W, 2.85))
    titles = [("Yang (2026) PPO", "#8391A5"), ("Concat. / Compressed", AMBER), ("Valuation Slots", TEAL),
              ("Belief Hypernetwork", COBALT)]
    pw, gap = 0.235, 0.02
    cx, bw = 0.30, 0.52  # column centre and width of the torso / actor boxes
    for k, (title, c) in enumerate(titles):
        ax = fig.add_axes([k * (pw + gap), 0.0, pw, 1.0])
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.0, 0.12), 1.0, 0.88, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="#FAFAF7", ec=HAIR, lw=0.6))
        ax.add_patch(Rectangle((0.0, 0.925), 1.0, 0.075, fc=c, ec="none"))
        ax.text(0.05, 0.962, title, fontsize=7.8, weight="bold", color="white", va="center")
        # source of the belief
        if k == 0:
            box(ax, 0.04, 0.16, 0.70, 0.12, "exact card count\n(own hand, 12 decks)", fc=TINT[GREY], ec=FAINT,
                fs=6.3)
        elif k == 1:
            box(ax, 0.04, 0.16, 0.30, 0.12, "card\ncount", fc=TINT[GREY], ec=FAINT, fs=6.3)
            box(ax, 0.40, 0.16, 0.56, 0.12, "GRU encoder\n(quotes+trades)", fc=TINT[c], ec=c, fs=6.3)
        else:
            box(ax, 0.04, 0.16, 0.70, 0.12, "frozen GRU encoder\n(quotes + trades)", fc=TINT[c], ec=c, fs=6.3)
        # observation strip
        sw = 0.60 if k == 1 else 0.90
        obs_strip(ax, 0.04, 0.37, sw, 0.07, "#8391A5" if k in (0, 1) else c,
                  extra=0.29 if k == 1 else 0, extra_color=AMBER, extra_label="128 | 16")
        # strip = the 85-dim observation x_t; the caption names it (a label here collides with the input arrow)
        if k == 1:
            arrow(ax, (0.79, 0.28), (0.79, 0.365), color=AMBER)
            ax.text(0.82, 0.32, "$h$", fontsize=6.8, color=AMBER, va="center")
            arrow(ax, (0.19, 0.28), (0.40, 0.365), color="#8391A5", cs="arc3,rad=-0.3")
        else:
            arrow(ax, (cx, 0.28), (cx, 0.365), color=c)
            ax.text(cx + 0.04, 0.31, "posterior → slots", fontsize=6, color=MUTE, va="center")
        box(ax, cx - bw / 2, 0.55, bw, 0.09, r"MLP + GRU → $z_t$", fc="white", ec=INK, fs=6.8)
        arrow(ax, (cx, 0.445), (cx, 0.55))
        box(ax, cx - bw / 2, 0.70, bw, 0.08, r"actor$(z)$", fc="white", ec=INK, fs=6.8)
        arrow(ax, (cx, 0.64), (cx, 0.70))
        arrow(ax, (cx, 0.78), (cx, 0.84))
        ax.text(cx, 0.875, r"logits $\ell\in\mathbb{R}^{257}$", ha="center", va="center", fontsize=6.6)
        if k == 3:
            box(ax, 0.62, 0.59, 0.35, 0.19, r"$\Sigma_k b_k W_k z$" + "\n" + r"$+\,c(b)$", fc=TINT[COBALT],
                ec=COBALT, fs=6.6)
            arrow(ax, (0.88, 0.445), (0.88, 0.59), color=COBALT)  # belief slots b feed the hypernetwork
            ax.text(0.905, 0.515, "$b$", fontsize=7, color=COBALT, va="center")
            arrow(ax, (cx + bw / 2, 0.595), (0.62, 0.63), color=INK)
            ax.text(0.59, 0.585, "$z$", fontsize=6.5, color=INK, va="top")
            arrow(ax, (0.80, 0.78), (0.58, 0.875), color=COBALT, cs="arc3,rad=0.35")
            ax.text(0.79, 0.86, "+", fontsize=8, color=COBALT, weight="bold")
    fig.text(0.5, 0.05,
             r"Belief Hypernetwork:  $\ell(z,b)=\mathrm{actor}(z)+\Sigma_{k=1}^{16}\, b_k\,(W_{\mathrm{hyp},k}\,z)+c(b)$;"
             r"  $W_{\mathrm{hyp}}$ and $c$ start at zero (identical to Valuation Slots at init)",
             ha="center", va="center", fontsize=6.7, color=INK)
    save(fig, "fig1_arch_interfaces")


# ---------------------------------------------------------------- Figure 2: VoI + causal arms
def causal_items():
    qt = {r["arm"]: r for r in rows("figgie-neon-e2a-quotes-trades.csv") if r["table"] == "T_eval PPOv2"}
    h4 = {(r["actor"], r["arm"]): r for r in rows("figgie-neon-e2a-h4-symmetry.csv")}
    b6 = {r["arm"]: r for r in rows("figgie-belief-6607-arms.csv")}
    bv = {r["arm"]: r for r in rows("figgie-belief-v2-pilot2.csv")}

    def f(r, a="gain_vs_hand", lo="low", hi="high"):
        return float(r[a]), float(r[lo]), float(r[hi])

    items = [  # label, (m, lo, hi), color, group
        ("placebo, 0 bits", f(qt["placebo_trades_only"]), GREY, 0),
        ("card count", f(qt["card_count"]), GREY, 0),
        ("trades only", f(qt["trades_only"]), TEAL, 0),
        ("quotes + trades", f(qt["quotes_trades"]), TEAL, 0),
        ("all 85 inputs", f(h4[("AdaptiveMM", "bayesrec_full85")]), GREY, 1),
        ("opponent inputs", f(h4[("AdaptiveMM", "bayesrec_opponly")]), TEAL, 1),
        ("encoder (uncalibrated)", f(b6["enc − cc"], "diff", "lo", "hi"), CORAL, 2),
        ("encoder (pilot 2)", f(bv["enc"], "diff", "lo", "hi"), CORAL, 2),
        ("+ temperature scaling", f(bv["enc_T"], "diff", "lo", "hi"), MUTE, 2),
    ]
    return items


if __name__ == "__main__":
    # Keep the separately authored deal and architecture diagrams intact.
    import sys
    import render_paper

    render_paper.style.apply()
    render_paper.figgie(sys.modules[__name__])
    render_paper.cross(sys.modules[__name__])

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
ARM_L = {"oracle_placebo": "Oracle placebo", "base_cc": "Base CC", "raw_exog": "Raw exog",
         "raw_bneck16": "Raw bneck16", "slot_exog": "Slot exog", "m2": "M2 hypernet", "oracle": "Oracle"}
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
    titles = [("Base CC", "#8391A5"), ("Raw exog / Bneck16", AMBER), ("Slot exog", TEAL),
              ("M2 hypernetwork", COBALT)]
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
             r"M2:  $\ell(z,b)=\mathrm{actor}(z)+\Sigma_{k=1}^{16}\, b_k\,(W_{\mathrm{hyp},k}\,z)+c(b)$;"
             r"  $W_{\mathrm{hyp}}$ and $c$ start at zero, so M2 starts as the Slot exog policy",
             ha="center", va="center", fontsize=7, color=INK)
    save(fig, "fig1_arch_interfaces")


# ---------------------------------------------------------------- Figure 2: VoI + causal arms
def fig2():
    grid = rows("figgie-neon-e1-voi-grid-2d.csv")
    fig = plt.figure(figsize=(W, 2.45))
    ticks = [0, 60, 120, 180]
    shades = ["#1B3A8A", "#2D5BD0", "#6F92E6", "#A9BDF0"]
    pos = [[0.075, 0.17, 0.2, 0.66], [0.335, 0.17, 0.2, 0.66]]
    for j, table in enumerate(["T_eval", "T_heldout"]):
        ax = fig.add_axes(pos[j])
        g = [r for r in grid if r["table"] == table and r["actor"] == "Bayesian"]
        v0, gam, dl, r2 = (float(g[0][k]) for k in ("law_v0", "law_gamma", "law_delta", "law_holdout_r2"))
        I = np.linspace(0, 2, 200)
        for t, c in zip(ticks, shades):
            ax.plot(I, v0 * (I / 2) ** gam * (1 - t / 240) ** dl, color=c, lw=1.1, zorder=2)
            pts = [r for r in g if r["split"] == "fit" and int(r["t_rev"]) == t]
            x = np.array([float(r["mi_bits"]) for r in pts])
            y = np.array([float(r["gain"]) for r in pts])
            lo = np.array([float(r["ci90_lo"]) for r in pts])
            hi = np.array([float(r["ci90_hi"]) for r in pts])
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=2.8, color=c, mec="white", mew=0.4,
                        elinewidth=0.6, capsize=0, zorder=3)
            ax.text(2.13, v0 * (1 - t / 240) ** dl, f"{t}", fontsize=6.3, color=c, va="center")
        ax.text(2.13, 92, "$t_{\\rm rev}$", fontsize=6.3, color=MUTE, va="center")
        for r in (r for r in g if r["split"] == "holdout"):
            ax.plot(float(r["mi_bits"]), float(r["gain"]), "D", ms=4, mfc="white", mec=CORAL, mew=0.9, zorder=4)
        ax.set_xlim(0, 2.1), ax.set_ylim(-4, 95)
        ax.set_xticks([0, 1, 2])
        if j == 1:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xlabel("revealed information $I$ (bits)")
        if j == 0:
            ax.set_ylabel("profit gain (\\$/game)")
        name = {"T_eval": "T$_{\\rm eval}$", "T_heldout": "T$_{\\rm heldout}$"}[table]
        ax.set_title(("a   " if j == 0 else "") + name)
        ax.text(0.04, 0.97, f"holdout $R^2$ = {r2:.3f}", transform=ax.transAxes, fontsize=6.4, color=MUTE,
                va="top")
        if j == 0:
            ax.plot([], [], "o", ms=2.8, color=COBALT, label="fit cell (CI90)")
            ax.plot([], [], "D", ms=4, mfc="white", mec=CORAL, mew=0.9, label="held-out cell")
            ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 0.89), fontsize=6.2, handletextpad=0.2,
                      borderaxespad=0.2, labelspacing=0.3)
    fig.text(0.075, 0.955, r"$V(I,t)=V_0\,(I/2)^{\gamma}\,(1-t/240)^{\delta}$, Bayesian actor", fontsize=6.6, color=MUTE)

    # panel b: causal arms
    ax = fig.add_axes([0.765, 0.17, 0.225, 0.74])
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
        ("encoder (#6607)", f(b6["enc − cc"], "diff", "lo", "hi"), CORAL, 2),
        ("encoder (pilot 2)", f(bv["enc"], "diff", "lo", "hi"), CORAL, 2),
        ("+ temperature", f(bv["enc_T"], "diff", "lo", "hi"), MUTE, 2),
    ]
    ys, y, last = [], 0.0, 0
    for it in items:
        if it[3] != last:
            y += 0.95
            last = it[3]
        ys.append(y)
        y += 1
    ys = -np.array(ys)
    ax.axvline(0, color=MUTE, lw=0.6, zorder=1)
    for (lab, (m, lo, hi), c, _), yy in zip(items, ys):
        ax.plot([lo, hi], [yy, yy], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
        ax.plot(m, yy, "o", ms=4, color=c, mec="white", mew=0.5, zorder=3)
        ax.text(-0.04, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.7)
        ax.text(hi + 1.5, yy, f"{m:+.2f}", va="center", fontsize=6.3, color=c)
    heads = [(ys[0], "Neon-E2a: T$_{\\rm eval}$, vs hand-only"), (ys[4], "H4: AdaptiveMM, vs hand-only"),
             (ys[6], "Belief value: vs card count")]
    for yy, t in heads:
        ax.text(-0.85, yy + 0.8, t, transform=ax.get_yaxis_transform(), fontsize=6.5, color=MUTE, weight="bold",
                va="center")
    ax.text(25, ys[4], "Δ +19.72", fontsize=6.3, color=TEAL, va="center", ha="left")
    ax.text(25, ys[7], "Δ +25.6", fontsize=6.3, color=MUTE, va="center", ha="left")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-30, 45)
    ax.set_xticks([-20, 0, 20, 40])
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 1.3)
    ax.set_xlabel("profit gain (\\$/game, CI90)")
    ax.text(-0.85, 1.045, "b", transform=ax.transAxes, fontsize=8.5, weight="bold", va="bottom")
    save(fig, "fig2_voi_and_e2a")


# ---------------------------------------------------------------- Figure 3: sealed forest
def fig3(d):
    vals = sealed_values(d)
    labels = {"P1": ("Slot exog − Base CC", "structured slots help"),
              "P2": ("Slot exog − Raw bneck16", "not just compression"),
              "P3": ("M2 − Slot exog", "hypernet adds to slots"),
              "P4": ("M2 − Base CC", "total interface gain"),
              "P5": ("Raw exog − Base CC", "raw belief: small"),
              "P6": ("Oracle − Base CC", "ceiling: true suit"),
              "P7": ("Base CC − Placebo", "placebo floor"),
              "P8": ("Oracle h512 − h128", "capacity on truth")}
    color = {"P1": TEAL, "P2": TEAL, "P3": COBALT, "P4": COBALT, "P5": AMBER, "P6": CORAL, "P7": "#8391A5",
             "P8": CORAL}
    fig = plt.figure(figsize=(W, 3.05))
    ax = fig.add_axes([0.37, 0.13, 0.43, 0.72])
    ax2 = fig.add_axes([0.83, 0.13, 0.155, 0.72], sharey=ax)
    n = len(vals)
    for i, (pid, a, b, (lo_s, hi_s), m, h) in enumerate(vals):
        y = n - 1 - i
        tgt = ax2 if pid == "P6" else ax
        c = color[pid]
        tgt.add_patch(Rectangle((lo_s, y - 0.27), hi_s - lo_s, 0.54, fc=TINT[c], ec="none", zorder=1))
        tgt.plot([lo_s, lo_s], [y - 0.27, y + 0.27], color=c, lw=0.5, alpha=0.6, zorder=1)
        tgt.plot([hi_s, hi_s], [y - 0.27, y + 0.27], color=c, lw=0.5, alpha=0.6, zorder=1)
        tgt.plot([m - h, m + h], [y, y], color=c, lw=1.8, solid_capstyle="butt", zorder=3)
        tgt.plot(m, y, "o", ms=4.8, color=c, mec="white", mew=0.6, zorder=4)
        tgt.text(m, y + 0.31, f"{m:+.2f} ± {h:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK, zorder=5,
                 bbox=dict(fc="white", ec="none", pad=0.35))
        name, gloss = labels[pid]
        ax.text(-0.53, y, pid, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.2,
                weight="bold", color=c)
        ax.text(-0.46, y + 0.13, name, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.2)
        ax.text(-0.46, y - 0.24, gloss, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.3, color=MUTE)
        if pid == "P6":
            ax.annotate("", xy=(30.5, y), xytext=(25.5, y),
                        arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.7, mutation_scale=6))
            ax.text(25, y, "ceiling →", ha="right", va="center", fontsize=6.3, color=CORAL)
    ax.axvline(0, color=MUTE, lw=0.6, zorder=2)
    ax.set_xlim(-7, 30.5)
    ax2.set_xlim(62, 96)
    ax.set_ylim(-0.6, n - 0.35)
    ax.set_yticks([])
    for a_ in (ax, ax2):
        a_.grid(axis="y", visible=False)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", left=False)
    ax2.set_xticks([65, 80, 95])
    ax.set_xticks([-5, 0, 5, 10, 15, 20, 25])
    for a_, xs in ((ax, 1.0), (ax2, 0.0)):  # break marks
        kw = dict(transform=a_.transAxes, color=MUTE, clip_on=False, lw=0.6)
        a_.plot([xs - 0.012 * (1 if a_ is ax else 3), xs + 0.012 * (1 if a_ is ax else 3)], [-0.02, 0.02], **kw)
    fig.text(0.6, 0.035, "profit difference on T$_{\\rm clean\\_rs}$ (\\$/game), pooled over widths, "
             "95% $t$-CI over 8 seeds", ha="center", fontsize=7, color=INK)
    badge(ax, -0.84, 1.08, "8 / 8 sealed intervals hit", INK, fs=7.2)
    ax.text(-0.84 + 0.5, 1.08, "shaded: sealed interval · sealed at 8f4acea · 112 runs · 7 arms × 2 widths × seeds 301–308",
            transform=ax.transAxes, fontsize=6.3, color=MUTE, va="center")
    save(fig, "fig3_t5894_forest")


# ---------------------------------------------------------------- Figure 4: capacity + shift
def fig4(d):
    fig = plt.figure(figsize=(W, 2.6))
    L, B, H = 0.135, 0.17, 0.70
    arms = ["oracle_placebo", "base_cc", "raw_bneck16", "raw_exog", "slot_exog", "m2", "oracle"]
    axa = fig.add_axes([L, B, 0.235, H])
    axb = fig.add_axes([L + 0.245, B, 0.075, H], sharey=axa)
    for i, arm in enumerate(arms):
        y = len(arms) - 1 - i
        a, b = d[(arm, 128, "T_clean_rs")].mean(), d[(arm, 512, "T_clean_rs")].mean()
        m, h = width_contrast(d, arm)
        c = ARM_C[arm]
        tgt = axb if arm == "oracle" else axa
        tgt.plot([a, b], [y, y], color=c, lw=1.3, alpha=0.55, zorder=2)
        tgt.plot(a, y, "o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=3)
        tgt.plot(b, y, "o", ms=4.2, color=c, mec="white", mew=0.4, zorder=3)
        axa.text(-0.03, y, ARM_L[arm], transform=axa.get_yaxis_transform(), ha="right", va="center", fontsize=7)
        sig = (m - h > 0) or (m + h < 0)
        axb.text(1.1, y, f"{m:+.2f}±{h:.2f}", transform=axb.get_yaxis_transform(), ha="left", va="center",
                 fontsize=6.5, color=c if sig else MUTE, weight="bold" if sig else "normal")
    axb.text(1.1, len(arms) - 0.45, "h512 − h128", transform=axb.get_yaxis_transform(), ha="left",
             va="center", fontsize=6.5, color=MUTE)
    axa.set_xlim(5, 36), axb.set_xlim(76, 100)
    axa.set_ylim(-0.6, len(arms) - 0.2)
    axa.set_yticks([]), axb.tick_params(axis="y", left=False)
    axb.spines["left"].set_visible(False)
    for a_ in (axa, axb):
        a_.grid(axis="y", visible=False)
    axb.set_xticks([80, 95])
    axa.set_xlabel("profit on T$_{\\rm clean\\_rs}$ (\\$/game)", x=0.7)
    axa.plot([], [], "o", ms=4.2, mfc="white", mec=INK, label="h128")
    axa.plot([], [], "o", ms=4.2, color=INK, label="h512")
    axa.legend(loc="lower left", ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8,
               bbox_to_anchor=(0.0, -0.02))
    axa.set_title("a  Width helps only goal-conditioned control", loc="left", x=-0.5)

    # b: shift across tables (two stacked axes: oracle on top, frozen-encoder arms below)
    top = fig.add_axes([0.665, B + 0.52, 0.215, 0.18])
    bot = fig.add_axes([0.665, B, 0.215, 0.49], sharex=top)
    xs = np.arange(4)
    lines = [("oracle", "base_cc", "Oracle − Base", CORAL, "-", top),
             ("slot_exog", "base_cc", "Slot − Base", TEAL, "-", bot),
             ("m2", "base_cc", "M2 − Base", COBALT, "-", bot),
             ("m2", "slot_exog", "M2 − Slot", COBALT, (0, (2.5, 1.5)), bot),
             ("raw_exog", "base_cc", "Raw − Base", AMBER, "-", bot)]
    vals = {}
    for a, b, lab, c, ls, ax in lines:
        mh = np.array([contrast(d, a, b, t) for t in TABLES])
        vals[(a, b)] = mh
        off = {"Slot − Base": -0.06, "M2 − Base": 0.0, "M2 − Slot": 0.06, "Raw − Base": 0.03}.get(lab, 0)
        ax.errorbar(xs + off, mh[:, 0], yerr=mh[:, 1], color=c, ls=ls, lw=1.1, marker="o", ms=3,
                    mec="white", mew=0.4, elinewidth=0.7, capsize=0, zorder=3)
        ax.text(3.3, mh[-1, 0], lab, fontsize=6.5, color=c, va="center")
    # spread the right-edge labels of the bottom panel (values are all within +-1.5 at T_heldout)
    for t_ in bot.texts:
        t_.remove()
    order = sorted([(vals[(a, b)][-1, 0], lab, c) for a, b, lab, c, ls, ax in lines[1:]], reverse=True)
    for k, (v, lab, c) in enumerate(order):
        bot.text(3.34, 9 - 5.2 * k, lab, fontsize=6.5, color=c, va="center")
    for a_ in (top, bot):
        a_.axhline(0, color=MUTE, lw=0.6, zorder=1)
        a_.set_xlim(-0.25, 3.15)
    top.set_ylim(38, 90), top.set_yticks([50, 75])
    bot.set_ylim(-12, 25)
    top.tick_params(axis="x", bottom=False, labelbottom=False)
    top.spines["bottom"].set_visible(False)
    bot.set_xticks(xs)
    bot.set_xticklabels(["T$_{\\rm clean\\_rs}$", "T$_{\\rm clean}$", "T$_{\\rm eval}$", "T$_{\\rm heldout}$"])
    bot.set_ylabel("difference (\\$/game, 95% CI)", y=0.72)
    mflip = vals[("m2", "slot_exog")][2]
    bot.annotate(f"{mflip[0]:+.2f}±{mflip[1]:.2f}", xy=(2.06, mflip[0]), xytext=(0.55, -10.6), fontsize=6.4,
                 color=COBALT, arrowprops=dict(arrowstyle="-", color=COBALT, lw=0.5))
    oh = vals[("oracle", "base_cc")][3]
    top.text(2.82, oh[0] + 11, f"{oh[0]:+.2f}±{oh[1]:.2f}", fontsize=6.4, color=CORAL, ha="center")
    hv = max(abs(vals[k][3, 0]) for k in [("slot_exog", "base_cc"), ("m2", "base_cc"), ("m2", "slot_exog"),
                                           ("raw_exog", "base_cc")])
    bot.text(2.85, 17.5, f"frozen-encoder\narms within ±{hv:.2f}", fontsize=6.3, color=INK, ha="center")
    top.set_title("b  Opponent shift breaks the frozen encoder", loc="left", x=-0.3)
    save(fig, "fig4_capacity_and_shift")
    return vals


# ---------------------------------------------------------------- Figure 5: cross-game scorecard
# iig-belief/report/tables.tex (\reprotable, \fixtable, \methodtable), 5 seeds, paired 95% t-CIs;
# Liar's long: report main.tex Sec. results (exploratory replicate, 2.5x budget).
IIG = {
    "Leduc hold'em": dict(sbase=(0.88, 0.07), probe=(0.23, 0.24), vi=(0.33, 0.31), m1=(0.35, 0.27),
                          m2=(0.14, 0.34), verdict="no gap left", vc=MUTE),
    "Figgie-lite": dict(sbase=(0.75, 0.22), probe=(0.75, 0.88), vi=(0.47, 0.44), m1=(1.00, 0.33),
                        m2=(2.08, 1.34), verdict="PPO closes it", vc=MUTE),
    "Liar's dice": dict(sbase=(0.25, 0.17), probe=(0.37, 0.99), vi=(-0.11, 0.25), m1=(0.33, 0.21),
                        m2=(0.03, 0.42), verdict="chasm + mirage", vc=CORAL),
}


def fig5(d):
    # Full Figgie on the iig definitions: S_base=(base-blind)/(ref-blind), S_x=(x-base)/(ref-base);
    # blind = oracle_placebo, ref = oracle; per-seed ratios of pooled T_clean_rs profit, 95% t over 8 seeds.
    P = {a: pooled(d, a, "T_clean_rs") for a in ARM_C}
    ff = dict(sbase=tci((P["base_cc"] - P["oracle_placebo"]) / (P["oracle"] - P["oracle_placebo"])),
              vi=tci((P["slot_exog"] - P["base_cc"]) / (P["oracle"] - P["base_cc"])),
              m2=tci((P["m2"] - P["base_cc"]) / (P["oracle"] - P["base_cc"])),
              m1=(0.06, 0.12))  # iig tables.tex \figgietable: M1 zero-shot share of oracle gap
    cp = json.loads((REPO / "runs/memory-diag/transformer_s1/common_probe.json").read_text())
    games = ["Leduc hold'em", "Figgie-lite", "Liar's dice", "Full Figgie"]
    fig = plt.figure(figsize=(W, 2.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.8, 1.35], wspace=0.17, left=0.155, right=0.83, top=0.86,
                          bottom=0.17)
    a1, a2, a3 = (fig.add_subplot(gs[i]) for i in range(3))
    for ax in (a1, a2, a3):
        ax.set_ylim(-0.6, len(games) - 0.4)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        for k in range(len(games)):
            if k % 2 == 0:
                ax.axhspan(k - 0.5, k + 0.5, color="#F6F7F9", zorder=0, lw=0)
    for i, gname in enumerate(games):
        y = len(games) - 1 - i
        g = IIG.get(gname)
        a1.text(-0.06, y, gname, transform=a1.get_yaxis_transform(), ha="right", va="center", fontsize=7.3,
                weight="bold" if gname == "Full Figgie" else "normal")
        sb = g["sbase"] if g else ff["sbase"]
        a1.plot([sb[0] - sb[1], sb[0] + sb[1]], [y, y], color=INK, lw=1.5, solid_capstyle="butt")
        a1.plot(sb[0], y, "o", ms=4.5, color=INK, mec="white", mew=0.5)
        a1.text(sb[0] + sb[1] + 0.04, y, f"{sb[0]:.2f}", fontsize=6.5, va="center")
        if g:
            tr, rn = g["probe"]
            a2.plot([tr, rn], [y, y], color=FAINT, lw=1.2, zorder=1)
            a2.plot(rn, y, "o", ms=4.3, mfc="white", mec=INK, mew=0.9, zorder=2)
            a2.plot(tr, y, "o", ms=4.3, color=CORAL if rn - tr > 0.3 else INK, mec="white", mew=0.4, zorder=3)
        else:  # Full Figgie probe is goal-suit accuracy (4-way), GRU core, common_probe.json
            tr = float(np.mean([v["acc"] for k, v in cp["nets"].items() if v["arch"] == "gru" and v["trained"]]))
            rn = float(np.mean([v["acc"] for k, v in cp["nets"].items() if v["arch"] == "gru" and not v["trained"]]))
            a2.plot([tr, rn], [y, y], color=FAINT, lw=1.2, ls=(0, (2, 1)), zorder=1)
            a2.plot(rn, y, "o", ms=4.3, mfc="white", mec=INK, mew=0.9, zorder=2)
            a2.plot(tr, y, "o", ms=4.3, color=CORAL, mec="white", mew=0.4, zorder=3)
            a2.text(rn + 0.06, y, "accuracy\n(GRU)", fontsize=6, color=MUTE, va="center", linespacing=0.95)
        for key, mk, c, dy in (("vi", "o", TEAL, 0.22), ("m1", "s", INK, 0.0), ("m2", "D", COBALT, -0.22)):
            v = (g or ff)[key]
            m, h = v
            lo, hi = m - h, m + h
            a3.plot([max(lo, -0.45), min(hi, 1.45)], [y + dy, y + dy], color=c, lw=1.1, solid_capstyle="butt")
            if m <= 1.45:
                a3.plot(m, y + dy, mk, ms=3.6, color=c, mec="white", mew=0.4, zorder=3)
            else:
                a3.annotate(f"{m:.2f}", xy=(1.45, y + dy), xytext=(1.3, y + dy - 0.17), fontsize=6, color=c,
                            va="center", ha="right",
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.6, mutation_scale=5))
        verdict, vc = (g["verdict"], g["vc"]) if g else ("chasm; slots + M2 close part", CORAL)
        a3.text(1.04, y, verdict, transform=a3.get_yaxis_transform(), fontsize=6.6, color=vc, va="center")
    a1.set_xlim(-0.05, 1.15), a1.set_xticks([0, 0.5, 1])
    a2.set_xlim(0, 1.15), a2.set_xticks([0, 0.5, 1])
    a3.set_xlim(-0.45, 1.45), a3.set_xticks([0, 0.5, 1])
    a3.axvline(0, color=MUTE, lw=0.6)
    a1.set_title("Baseline share $S_{\\rm base}$", fontsize=7.5)
    a2.set_title("Probe mirage", fontsize=7.5)
    a3.set_title("Fix share", fontsize=7.5)
    a1.set_xlabel("(base − blind)/(ref − blind)", fontsize=6.6)
    a2.set_xlabel("bits: trained ● vs random ○", fontsize=6.6)
    a3.set_xlabel("(arm − base)/(ref − base)", fontsize=6.6)
    for lab, mk, c in (("slots / VI", "o", TEAL), ("M1", "s", INK), ("M2", "D", COBALT)):
        a3.plot([], [], mk, ms=3.6, color=c, label=lab)
    a3.legend(loc="lower left", bbox_to_anchor=(0.27, 0.985), ncol=3, fontsize=6.4, handletextpad=0.2,
              columnspacing=0.9)
    save(fig, "fig5_cross_game")
    return ff


if __name__ == "__main__":
    D = load_confirm()
    for pid, a, b, iv, m, h in sealed_values(D):
        print(f"{pid} {a}-{b}: {m:+.2f} ± {h:.2f}  sealed {iv}  hit={iv[0] <= m <= iv[1]}")
    fig1()
    fig2()
    fig3(D)
    v = fig4(D)
    for k, mh in v.items():
        print(k, " / ".join(f"{m:+.2f}±{h:.2f}" for m, h in mh))
    ff = fig5(D)
    print("Full Figgie shares", {k: (round(a, 3), round(b, 3)) for k, (a, b) in ff.items()})

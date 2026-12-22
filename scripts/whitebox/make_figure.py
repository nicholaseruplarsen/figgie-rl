"""whitebox_dissection.pdf: (a) live causal ablations of M2 on T_clean_rs vs T_eval and the rank-r curve,
(b) WhiteBox fit control (plain refit vs symbolic structural families, M2 and oracle) with the live graft test,
(c) single-deal attribution trace. Reads results/t5894/whitebox/metrics_{ablate,distill}.json and trace.json only.
Paper style of assignments/final/figs_paper/make_final_figs.py (Aptos, slate ink, cobalt M2, teal slot, coral oracle).

  ~/.venvs/figgie-cpu/bin/python3 scripts/whitebox/make_figure.py [--copy]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parents[2] / "results/t5894/whitebox"
PAPER = Path("/Users/nicho/Desktop/Machine Learning (80245013)/figgie-rl/assignments/final/figs_paper")

INK, MUTE, FAINT, HAIR = "#1E293B", "#64748B", "#94A3B8", "#E2E8F0"
GREY, AMBER, TEAL, COBALT, CORAL = "#A3ADBB", "#D08A0E", "#0E8C8C", "#2D5BD0", "#E0573F"
VIOLET = "#7C5CC4"
GROUP_C = {"P_goal": COBALT, "eb_buy": TEAL, "eb_sell": AMBER, "lift_opp": VIOLET}
GROUP_L = {"P_goal": r"$P$(goal)", "eb_buy": r"$e_b$ buy", "eb_sell": r"$e_b$ sell", "lift_opp": "lift opp."}
SUITS = "SCHD"
SUIT_N = {"S": "spades", "C": "clubs", "H": "hearts", "D": "diamonds"}
W = 5.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Aptos", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Aptos", "mathtext.it": "Aptos:italic",
    "mathtext.bf": "Aptos:bold", "mathtext.sf": "Aptos",
    "font.size": 7, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 5, "axes.labelsize": 7, "axes.labelcolor": INK, "axes.edgecolor": MUTE,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": HAIR, "grid.linewidth": 0.5, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "xtick.color": MUTE, "ytick.color": MUTE, "xtick.labelcolor": INK,
    "ytick.labelcolor": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "text.color": INK, "legend.fontsize": 6.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "figure.facecolor": "white",
})


def load(name):
    return json.loads((OUT / name).read_text())


# ---------------------------------------------------------------- (a) ablations
ROWS = [("slot_pool", "slot_pool (separate run)"), ("base_cc", "base_cc (separate run)"),
        ("mean_hyp_w", r"$hyp_w$ at $\bar b$"), ("mean_hyp_c", r"$hyp_c$ at $\bar b$"),
        ("mean_hyper", r"both at $\bar b$"),
        ("m:slot:P_goal", r"$hyp_w$ $P$(goal) rows at $\bar b$"), ("m:slot:eb_buy", r"$hyp_w$ $e_b$ buy rows at $\bar b$"),
        ("m:slot:eb_sell", r"$hyp_w$ $e_b$ sell rows at $\bar b$"), ("m:slot:lift_opp", r"$hyp_w$ lift-opp. rows at $\bar b$"),
        ("m:neur_top:64", r"top-64 $z$ units of $hyp_w$ at $\bar b$"), ("m:neur_rand:64", r"random 64 $z$ units at $\bar b$"),
        ("no_hyp_w", r"$hyp_w$ zeroed"), ("no_hyp_c", r"$hyp_c$ zeroed"), ("no_hyper", "both zeroed")]


TABS = (("T_clean_rs", COBALT, "o", r"$T_\mathrm{clean,rs}$ (train-like)"),
        ("T_eval", CORAL, "s", r"$T_\mathrm{eval}$ (opponent shift)"),
        ("T_heldout", AMBER, "^", r"$T_\mathrm{heldout}$"))


def panel_a(ax, axr, M):
    rows = [(s, n) for s, n in ROWS if any(f"h512|{t}|{s}-intact" in M for t, *_ in TABS)]
    ys, lab = [], []
    for i, (spec, name) in enumerate(rows):
        y = -i
        for (t, c, mk, _), dy in zip(TABS, (0.22, 0.0, -0.22)):
            k = f"h512|{t}|{spec}-intact"
            if k not in M:
                continue
            m, h = M[k]["mean"], M[k]["ci95"]
            ax.errorbar(m, y + dy, xerr=h, fmt=mk, ms=3.0, color=c, mfc=c if t == "T_clean_rs" else "white",
                        mew=0.9, elinewidth=0.9, capsize=1.5)
        ys.append(y)
        lab.append(name)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels(lab)
    ax.set_ylim(-len(rows) + 0.45, 0.55)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("chips / game vs intact M2\n(paired deals, 4 seeds, 95% CI)")
    ax.set_title("a  Live causal ablations of M2 (h512)")
    for t, c, mk, l in TABS:
        ax.plot([], [], mk, color=c, mfc=c if t == "T_clean_rs" else "white", ms=3.0, label=l)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.40), ncol=3, handletextpad=0.3, columnspacing=0.9,
              borderaxespad=0)
    # shift rescue: M2 - slot_pool, intact vs hyp_w at b-bar, per table
    x = np.arange(len(TABS))
    for (lbl, key, c, mk, dx) in (("M2 intact", "intact-slot_pool", COBALT, "o", -0.14),
                                  (r"M2, $hyp_w$ at $\bar b$", "mean_hyp_w-slot_pool", GREY, "D", 0.14)):
        for j, (t, *_r) in enumerate(TABS):
            k = f"h512|{t}|{key}"
            if key == "intact-slot_pool":
                v = M.get(f"h512|{t}|slot_pool-intact")
                mh = (-v["mean"], v["ci95"]) if v else None
            else:
                v = M.get(k)
                mh = (v["mean"], v["ci95"]) if v else None
            if mh is None:
                continue
            axr.errorbar(j + dx, mh[0], yerr=mh[1], fmt=mk, ms=3.2, color=c, mew=0.9, elinewidth=0.9, capsize=1.5,
                         label=lbl if j == 0 else None)
    axr.axhline(0, color=TEAL, lw=0.9, ls="--")
    axr.text(-0.47, -0.9, "slot_pool", color=TEAL, ha="left", va="top", fontsize=6.2)
    axr.set_xticks(x)
    axr.set_xticklabels([r"$T_\mathrm{clean,rs}$", r"$T_\mathrm{eval}$", r"$T_\mathrm{heldout}$"])
    axr.set_xlim(-0.5, len(TABS) - 0.5)
    axr.grid(axis="x", visible=False)
    axr.set_ylabel("chips / game vs slot_pool")
    axr.set_title("Shift: does removing $hyp_w$ help?", fontsize=7.5)
    axr.legend(loc="upper right", borderaxespad=0.1, handletextpad=0.3)


# ---------------------------------------------------------------- (b) fit control
STEPS = ["plain", "cum:time", "cum:time+inventory", "cum:time+inventory+quotes",
         "cum:time+inventory+quotes+confidence", "cum:time+inventory+quotes+confidence+cash"]
STEP_L = ["plain\nrefit", "+time", "+inven-\ntory", "+quotes", "+confi-\ndence", "+cash"]


def panel_b(ax, D, M):
    x = np.arange(len(STEPS))
    for who, key, c in (("m2", "dev", COBALT), ("oracle", "goal_path", CORAL)):
        vals = np.array([[D[who][s]["sets"][st][key]["kl_closed_frac"] for st in STEPS] for s in D[who]])
        mu = vals.mean(0)
        ax.fill_between(x, vals.min(0), vals.max(0), color=c, alpha=0.15, lw=0)
        ax.plot(x, mu, "-o", color=c, ms=3, lw=1.3,
                label="M2: belief-dependent $hyp_w$" if who == "m2" else "Oracle: goal pathway")
        rk = [k for k in D[who][next(iter(D[who]))]["sets"] if k.startswith("random")][0]
        rv = np.array([D[who][s]["sets"][rk][key]["kl_closed_frac"] for s in D[who]])
        ax.errorbar(len(STEPS) - 1 + 0.35, rv.mean(), yerr=[[rv.mean() - rv.min()], [rv.max() - rv.mean()]], fmt="D",
                    ms=3, color=c, mfc="white", mew=0.9, elinewidth=0.8, capsize=1.5)
    ax.plot([], [], "D", ms=3, color=MUTE, mfc="white", mew=0.9, label=r"random $b\times x$ features, same count")
    ax.set_ylim(0.45, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(STEP_L, fontsize=6)
    ax.set_xlim(-0.3, len(STEPS) - 1 + 0.65)
    ax.set_ylabel("share of policy KL closed (held-out deals)")
    ax.set_title("b  Plain refit vs symbolic structure")
    ax.legend(loc="lower right", borderaxespad=0.1, fontsize=6)


def panel_b2(ax, M):
    rows = [("mean_hyp_w", r"$hyp_w$ at $\bar b$"), ("mgraft:plain", "+ plain refit head"),
            ("mgraft:sym", "+ symbolic head")]
    for i, (s, _) in enumerate(rows):
        for (t, c, mk, _l), dy in zip(TABS[:2], (0.13, -0.13)):
            k = f"h512|{t}|{s}-intact"
            if k not in M:
                continue
            m, h = M[k]["mean"], M[k]["ci95"]
            ax.errorbar(m, -i + dy, xerr=h, fmt=mk, ms=3.0, color=c, mfc=c if t == "T_clean_rs" else "white",
                        mew=0.9, elinewidth=0.9, capsize=1.5)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks([-i for i in range(len(rows))])
    ax.set_yticklabels([r[1] for r in rows])
    ax.set_ylim(-len(rows) + 0.5, 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("live, chips / game vs intact M2")
    ax.set_title("Graft onto M2 with $hyp_w$ at $\\bar b$", fontsize=7.5)


# ---------------------------------------------------------------- (c) trace
def panel_c(fig, gs, T):
    m2 = T["m2"]
    goal = m2["goal"]
    ticks = np.array([r["t"] for r in m2["ticks"]])
    P = np.array([r["p_goal"] for r in m2["ticks"]])
    g1 = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs, height_ratios=[1, 1, 1.25], hspace=0.22)
    a1 = fig.add_subplot(g1[0])
    for s in range(4):
        a1.plot(ticks, P[:, s], color=CORAL if s == goal else FAINT, lw=1.4 if s == goal else 0.8,
                label=f"goal: {SUIT_N[SUITS[s]]}" if s == goal else None)
    a1.set_ylim(0, 1)
    a1.set_ylabel("M2 encoder\n$P$(goal)")
    a1.legend(loc="upper left", borderaxespad=0.1)
    a1.set_title(f"c  One deal ({T['deal']['deal']}, seed {T['deal']['seed']}): M2 {m2['profit']:+.0f}, "
                 f"slot_pool {T['slot_pool']['profit']:+.0f}, $hyp_w$ at $\\bar b$ {T['mean_hyp_w']['profit']:+.0f}, "
                 f"oracle {T['oracle']['profit']:+.0f} chips")
    a2 = fig.add_subplot(g1[1], sharex=a1)
    for k, c, l in (("m2", COBALT, "M2"), ("slot_pool", TEAL, "slot_pool"), ("mean_hyp_w", GREY, r"M2, $hyp_w$ at $\bar b$"),
                    ("oracle", CORAL, "oracle")):
        h = np.array([r["hand"][goal] for r in T[k]["ticks"]])
        a2.step([r["t"] for r in T[k]["ticks"]], h, where="post", color=c, lw=1.1, label=l)
    a2.set_ylabel("goal-suit\ncards held")
    a2.set_ylim(-0.4, 8.5)
    a2.legend(loc="upper left", ncol=4, borderaxespad=0.1, columnspacing=0.8)
    a3 = fig.add_subplot(g1[2], sharex=a1)
    piv = [r for r in m2["ticks"] if r.get("alt") is not None and r["a"] != r["alt"]]
    def lead(r):
        return sum(abs(r["chosen"]["hyp_w_dev"][g] - r["alt_parts"]["hyp_w_dev"][g]) for g in GROUP_C)
    n_piv = len(piv)
    piv = sorted(sorted(piv, key=lead, reverse=True)[:24], key=lambda r: r["t"])   # the 24 most belief-driven
    parts = ["actor", "hyp_c", "hyp_w_mean_b"] + [f"g:{g}" for g in GROUP_C]
    col = {"actor": GREY, "hyp_c": "#8B5E34", "hyp_w_mean_b": "#C7D2E3", **{f"g:{g}": c for g, c in GROUP_C.items()}}
    for r in piv:
        d = {"actor": r["chosen"]["actor"] - r["alt_parts"]["actor"], "hyp_c": r["chosen"]["hyp_c"] - r["alt_parts"]["hyp_c"],
             "hyp_w_mean_b": r["chosen"]["hyp_w_mean_b"] - r["alt_parts"]["hyp_w_mean_b"]}
        for g in GROUP_C:
            d[f"g:{g}"] = r["chosen"]["hyp_w_dev"][g] - r["alt_parts"]["hyp_w_dev"][g]
        pos = neg = 0.0
        for p in parts:
            v = d[p]
            a3.bar(r["t"], v, bottom=pos if v >= 0 else neg, width=3.0, color=col[p], lw=0)
            if v >= 0:
                pos += v
            else:
                neg += v
    a3.axhline(0, color=INK, lw=0.6)
    a3.margins(y=0.12)
    from matplotlib.patches import Patch
    hs = [Patch(color=col[p], label=l) for p, l in (("actor", "actor$(z)$"), ("hyp_c", "$hyp_c(b)$"),
                                                     ("hyp_w_mean_b", r"$hyp_w(z,\bar b)$"))]
    hs += [Patch(color=GROUP_C[g], label=f"$\\Delta hyp_w$: {GROUP_L[g]}") for g in GROUP_C]
    a3.legend(handles=hs, loc="upper left", bbox_to_anchor=(0, -0.72), ncol=4, borderaxespad=0, columnspacing=0.8,
              handlelength=1, fontsize=6)
    a3.text(0.01, 0.04, f"24 of {n_piv} ticks where M2's action differs\nfrom the $\\bar b$ one (largest belief term)",
            transform=a3.transAxes, ha="left", va="bottom", fontsize=5.8, color=MUTE)
    a3.set_ylabel("logit lead of M2's\naction over the\n" r"$\bar b$ alternative")
    a3.set_xlabel("tick (240 per deal)")
    for a in (a1, a2):
        plt.setp(a.get_xticklabels(), visible=False)
    a1.set_xlim(0, 240)
    return a1, a2, a3


def main():
    M = load("metrics_ablate.json")
    D = load("metrics_distill.json")
    T = load("trace.json")
    fig = plt.figure(figsize=(W, 7.6))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.35, 1.0, 1.45], width_ratios=[1.25, 1], hspace=0.75, wspace=0.42)
    panel_a(fig.add_subplot(gs[0, :]) if False else fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), M)
    panel_b(fig.add_subplot(gs[1, 0]), D, M)
    panel_b2(fig.add_subplot(gs[1, 1]), M)
    panel_c(fig, gs[2, :], T)
    p = OUT / "whitebox_dissection.pdf"
    fig.savefig(p)
    print("wrote", p)
    if "--copy" in sys.argv:
        shutil.copy(p, PAPER / "whitebox_dissection.pdf")
        print("copied to", PAPER)


if __name__ == "__main__":
    main()

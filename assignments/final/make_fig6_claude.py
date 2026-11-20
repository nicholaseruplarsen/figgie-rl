"""Figure 6, activations in inferno, drawn only from data_claude/fig6_activations.npz (+ .json).

That file is the output of scripts/fig6_activations.py run on compute-01 (job and checkpoint hashes in
data_claude/SOURCES.md, job f06149dd on compute-01): real forward passes of a random-init GRU, PPO GRU gru_s0 and the frozen supervised sequence
GRU encoder over 300 recorded probe-table games, with out-of-fold linear probes at every tick.

    python make_fig6_claude.py      # writes figs_claude/fig6_activations_inferno.pdf and .png (150 DPI)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

# Style and label helpers copied from make_figs_claude.py (that module needs seaborn, this one does not).
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data_claude")
OUT = os.path.join(HERE, "figs_claude")
os.makedirs(OUT, exist_ok=True)

INK = "#1f2937"        # text and dark marker edges
SLATE = "#475569"      # theory, sealed intervals
SLATE_L = "#cbd5e1"
TEAL = "#2f8f83"       # confirmed results
TEAL_L = "#cfe8e4"
CORAL = "#e4572e"      # misses and failed placebos
CORAL_L = "#f7cfc2"
MUTED = "#6b7280"      # unit subtitles, notes
GRID = "#e5e7eb"
EDGE = "#1f2937"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7.5, "legend.fontsize": 6.3, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9ca3af", "axes.linewidth": 0.6,
    "xtick.color": "#4b5563", "ytick.color": "#4b5563", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "lines.linewidth": 1.4, "axes.labelcolor": INK,
    "text.color": INK, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 4, "mathtext.default": "regular",
})
MK = dict(mec=EDGE, mew=0.6)


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def xlab(ax, title, unit=None):
    ax.set_xlabel(title, fontweight="bold", labelpad=2)
    if unit:
        ax.annotate(unit, xy=(0.5, 0), xycoords=ax.xaxis.label, xytext=(0, -1), textcoords="offset points",
                    ha="center", va="top", color=MUTED, fontsize=6.2)


def ylab(ax, title, unit=None):
    ax.set_ylabel(title, fontweight="bold", labelpad=2)
    if unit:
        ax.annotate(unit, xy=(0, 0.5), xycoords=ax.yaxis.label, xytext=(-1, 0), textcoords="offset points",
                    ha="right", va="center", rotation=90, color=MUTED, fontsize=6.2)

NAVY = "#1e3a8a"
SLATE_M = "#94a3b8"
SLATE_L = "#cbd5e1"
SUITS = ["spades", "clubs", "hearts", "diamonds"]       # figgie.engine.SUITS = "SCHD"
SYM = ["♠", "♣", "♥", "♦"]


def boot_band(c, n=2000, seed=0):
    """c [T, G] 0/1 -> 5% and 95% bootstrap quantiles of the mean over games, per tick."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, c.shape[1], size=(n, c.shape[1]))
    m = c[:, idx].mean(-1)                                  # [T, n]
    return np.quantile(m, 0.05, axis=1), np.quantile(m, 0.95, axis=1)


def heat(ax, M, title, sub, vmin, vmax, cmap="inferno"):
    T = M.shape[1]
    im = ax.imshow(M, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="none",
                   extent=(-0.5, T - 0.5, M.shape[0] - 0.5, -0.5), rasterized=False)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_yticks([0, 32, 64, 96, 127])
    ax.tick_params(length=2, pad=1.5)
    ax.set_title(title, fontsize=6.9, fontweight="bold", loc="left", pad=11)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=5.6, color=MUTED, va="bottom", ha="left")
    return im


def main():
    d = np.load(os.path.join(DATA, "fig6_activations.npz"))
    info = json.load(open(os.path.join(DATA, "fig6_activations.json")))
    y, deal, tsel = d["y"], int(d["deal"]), d["tsel"]
    g = int(y[deal])
    T = d["z_ppo"].shape[0]
    assert len(tsel) == T, "the figure expects probes at every tick"

    order = {n: np.argsort(-d[f"w_{n}"][g]) for n in ("random", "ppo", "sup")}
    Z = {n: d[f"z_{n}"][:, order[n]].T for n in order}       # [128, T], unit rank 0 = largest goal-suit weight
    w = d["w_sup"]
    margin_w = w[g] - np.delete(w, g, 0).mean(0)               # goal-vs-rest logit weight per unit
    zs = (d["z_sup"] - d["mu_sup"]) / d["sd_sup"]
    C = (zs * margin_w).T[order["sup"]]                       # [128, T] per-unit contribution to the margin
    clim = float(np.quantile(np.abs(C), 0.99))

    fig = plt.figure(figsize=(5.6, 4.55))
    gs = GridSpec(2, 1, height_ratios=[1.0, 1.08], hspace=0.5, figure=fig, left=0.075, right=0.985, top=0.9,
                  bottom=0.1)
    top = GridSpecFromSubplotSpec(1, 6, subplot_spec=gs[0], width_ratios=[1, 1, 1, 0.05, 1, 0.05], wspace=0.22)
    axs = [fig.add_subplot(top[0, i]) for i in (0, 1, 2, 4)]
    cax1, cax2 = fig.add_subplot(top[0, 3]), fig.add_subplot(top[0, 5])
    im = heat(axs[0], Z["random"], "Random-init GRU", "untrained, |h| ≤ %.2f" % np.abs(d["z_random"]).max(), -1, 1)
    heat(axs[1], Z["ppo"], "PPO GRU", "gru_s0, 2000 updates", -1, 1)
    heat(axs[2], Z["sup"], "Supervised GRU", "goal-suit CE, H1 recipe", -1, 1)
    im2 = heat(axs[3], C, "Probe margin share", "supervised GRU, goal vs rest", -clim, clim)
    for a in axs[1:]:
        a.set_yticklabels([])
    for a in axs:
        a.set_xlabel("Tick", fontweight="bold", labelpad=1.5, fontsize=6.4)
    ylab(axs[0], "Hidden unit", "rank by %s probe weight" % SYM[g])
    cb = fig.colorbar(im, cax=cax1, ticks=[-1, 0, 1])
    cb2 = fig.colorbar(im2, cax=cax2, ticks=[-clim, 0, clim])
    cb2.ax.set_yticklabels(["−", "0", "+"])
    cb2.set_label("logit share", fontsize=5.8, color=MUTED, labelpad=1)
    for c in (cb, cb2):
        c.outline.set_visible(False)
        c.ax.tick_params(length=1.5, labelsize=5.6, pad=1)
    cross = info["cross_tick"]
    for a in axs:
        a.axvline(cross, color="white", lw=0.5, ls=(0, (2, 2)), alpha=0.75)

    # ---- bottom left: posterior over the 4 suits, three readers stacked ----
    bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.0, 1.0], wspace=0.3)
    left = GridSpecFromSubplotSpec(3, 1, subplot_spec=bot[0, 0], hspace=0.28)
    tr = d["trades"]                                          # tick, suit, price, buyer, seller, buyer_aggressed
    informed = np.unique(tr[(tr[:, 1] == g) & (tr[:, 5] == 1), 0])
    srcs = [("CardCounter", d["cc"][deal]), ("Supervised GRU (own head)", d["sup_head"][deal]),
            ("PPO GRU (linear probe)", d["p_ppo"][:, deal])]
    t = np.arange(T)
    lax = []
    for k, (name, p) in enumerate(srcs):
        a = fig.add_subplot(left[k, 0])
        lax.append(a)
        for tk in informed:
            a.axvline(tk, color=SLATE_L, lw=0.45, zorder=0)
        for s in range(4):
            if s != g:
                a.plot(t, p[:, s], color=SLATE_M, lw=0.7, alpha=0.9)
        a.plot(t, p[:, g], color=NAVY, lw=1.3)
        a.set_xlim(0, T - 1)
        a.set_ylim(-0.02, 1.02)
        a.set_yticks([0, 0.5, 1])
        a.set_xticks([0, 60, 120, 180, 240])
        a.text(0.012, 0.93, name, transform=a.transAxes, fontsize=5.8, color=INK, va="top", fontweight="bold",
               bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        if k < 2:
            a.set_xticklabels([])
    lax[0].set_title("Goal posterior on one deal", fontsize=6.9, fontweight="bold", loc="left", pad=11)
    lax[0].text(0, 1.04, "seed %d (illustrative); navy %s goal, grey other suits" % (info["deal_seed"], SYM[g]), transform=lax[0].transAxes, fontsize=5.6, color=MUTED, va="bottom")
    ylab(lax[1], "P(goal suit)", None)
    xlab(lax[2], "Tick", "lines: aggressive %s buys" % SYM[g])

    # ---- bottom right: mean probe accuracy over 300 deals ----
    b = fig.add_subplot(bot[0, 1])
    for n, label, col, lw in (("random", "random-init GRU", SLATE_M, 1.0), ("ppo", "PPO GRU", SLATE, 1.2),
                              ("sup", "supervised GRU", NAVY, 1.4)):
        c = (d[f"p_{n}"].argmax(-1) == y[None]).astype(float)   # [T, G]
        lo, hi = boot_band(c)
        b.fill_between(t, 100 * lo, 100 * hi, color=col, alpha=0.16, lw=0)
        b.plot(t, 100 * c.mean(1), color=col, lw=lw, label=label)
    b.axhline(25, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    b.text(T - 2, 26, "chance", fontsize=5.6, color=MUTED, ha="right", va="bottom")
    b.set_xlim(0, T - 1)
    b.set_xticks([0, 60, 120, 180, 240])
    b.set_ylim(15, 100)
    b.set_title("Goal-suit probe accuracy", fontsize=6.9, fontweight="bold", loc="left", pad=11)
    b.text(0, 1.04, "%d deals, 5-fold probe per tick, 90%% bootstrap band" % len(y),
           transform=b.transAxes, fontsize=5.6, color=MUTED, va="bottom")
    xlab(b, "Tick", "decision index within the game")
    ylab(b, "Accuracy", "%")
    b.legend(loc="upper left", fontsize=5.8, handlelength=1.6)
    for a in lax + [b]:
        a.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    fig.text(0.075, 0.975, "Hidden state over one game, %d units × %d ticks (deal seed %d, %s goal; white "
             "line: tick %d, where the supervised head commits)" % (Z["ppo"].shape[0], T, info["deal_seed"],
                                                                    SYM[g], cross),
             fontsize=6.0, color=MUTED, ha="left", va="top")
    for ext, kw in (("pdf", {}), ("png", {"dpi": 150})):
        fig.savefig(os.path.join(OUT, "fig6_activations_inferno." + ext), bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)
    print(json.dumps({k: info[k] for k in ("deal", "deal_seed", "goal", "cross_tick", "acc_last", "rule")}))
    print("informed trade ticks:", informed.tolist())


if __name__ == "__main__":
    main()

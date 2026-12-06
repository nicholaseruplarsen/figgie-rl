"""Portal-style dark hero showcase for the Figgie paper. All numbers come from real local data.

Sources
  WhiteBox states  : ~/scratch/2026-12-05/wb_states/states_h512_s301 (300 fit deals x 240 ticks, h512 seed 301)
                     z_m2.npy = Belief Hypernetwork hidden state, x.npy[:,45:49] = goal-suit belief (sums to 1)
  Sealed summary   : results/t5894/confirm_optA_summary.txt (112 runs, per-seed T_clean_rs means)
  Sealed contrast  : make_final_figs.SEALED P4 = Hypernetwork - Card-Count, +18.19 +- 2.55, 8/8 intervals hit
Run under the 2500M cgroup cap, one thread.
"""
from pathlib import Path
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.collections import LineCollection

WB = Path("/home/nicholas/scratch/2026-12-05/wb_states/states_h512_s301")
SUMMARY = Path("/home/nicholas/worktrees/figgie-rl/t5894/results/t5894/confirm_optA_summary.txt")
OUT = Path(__file__).resolve().parent

BG, CARD, EDGE, HAIR = "#0B0D10", "#111318", "#2A2E36", "#23272F"
TXT, SUB, DIM = "#F2F2F3", "#A9ADB6", "#6E737D"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})

ARMS = [("base_cc", "Card-Count PPO (Yang 2026)"), ("raw_exog", "Concatenated Belief"),
        ("slot_exog", "Valuation Slots"), ("m2", "Belief Hypernetwork"), ("oracle", "Goal-Aware Oracle")]


# ---------------------------------------------------------------- pure core
def parse_arm_means(text, width=512, table="T_clean_rs"):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+)\|(\d+)\|(\w+)\s+([+-][\d.]+)\s+\[", line)
        if m and int(m.group(2)) == width and m.group(3) == table:
            out[m.group(1)] = float(m.group(4))
    return out


def count_runs(text):
    seeds = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+)\|(\d+)\|(\w+)\s+[+-][\d.]+\s+\[(.*)\]", line)
        if m:
            seeds[(m.group(1), m.group(2))] = len(m.group(4).split(","))
    return len(seeds), sum(seeds.values())


def pca2(z, n_fit=20000, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(z), size=min(n_fit, len(z)), replace=False))
    sub = np.asarray(z[idx], dtype=np.float64)
    mu = sub.mean(0)
    _, s, vt = np.linalg.svd(sub - mu, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    return mu, vt[:2], ev


def project_chunked(z, mu, w, chunk=8000):
    return np.concatenate([(np.asarray(z[i:i + chunk], np.float64) - mu) @ w.T for i in range(0, len(z), chunk)])


def glow(h):
    g = np.log1p(h)
    return g / g.max()


# ---------------------------------------------------------------- shell
def card(fig, rect, title, body, kpis):
    x, y, w, h = rect
    bg = fig.add_axes([0, 0, 1, 1], zorder=0); bg.set_axis_off()
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                fc=CARD, ec=EDGE, lw=1.0, transform=fig.transFigure, mutation_aspect=1.9))
    fig.text(x + 0.018, y + 0.315, title, color=TXT, fontsize=15, weight="bold", va="top")
    fig.text(x + 0.018, y + 0.268, body, color=SUB, fontsize=10.2, va="top", linespacing=1.5)
    bg.plot([x + 0.018, x + w - 0.018], [y + 0.135, y + 0.135], color=HAIR, lw=0.9, transform=fig.transFigure)
    for i, (big, small) in enumerate(kpis):
        kx = x + 0.018 + i * (w - 0.036) / 3
        fig.text(kx, y + 0.098, big, color=TXT, fontsize=18, weight="bold", va="center")
        fig.text(kx, y + 0.045, small, color=DIM, fontsize=9.6, va="center")
    return bg


def main():
    text = SUMMARY.read_text()
    means = parse_arm_means(text)
    n_cells, n_runs = count_runs(text)
    assert n_runs == 112, n_runs

    z = np.load(WB / "z_m2.npy", mmap_mode="r")
    x = np.load(WB / "x.npy", mmap_mode="r")
    goal = np.load(WB / "goal.npy"); tick = np.load(WB / "tick.npy"); deal = np.load(WB / "deal.npy")
    profit = np.load(WB / "profit_deal.npy")
    n_states, n_deals = len(z), len(np.unique(deal))

    mu, w, ev = pca2(z)
    p = project_chunked(z, mu, w)
    belief = np.asarray(x[:, 45:49], np.float64)
    assert np.allclose(belief.sum(1), 1, atol=1e-3)
    b_true = belief[np.arange(len(goal)), goal]

    fig = plt.figure(figsize=(18, 8.6), facecolor=BG)
    fig.text(0.02, 0.955, "Inside a Figgie trading agent", color=TXT, fontsize=30, weight="bold", va="top")
    fig.text(0.02, 0.885, f"{n_states:,} market ticks from {n_deals} real deals, read straight out of the Belief Hypernetwork, "
             f"and {n_runs} independent training runs comparing five architectures.", color=SUB, fontsize=12.5, va="top")

    W, H, Y, gap = 0.3083, 0.80, 0.03, 0.0175
    xs = [0.02, 0.02 + W + gap, 0.02 + 2 * (W + gap)]
    img_h = H - 0.355

    # Card 1: hidden-state manifold density
    card(fig, (xs[0], Y, W, H), "The shape of a belief",
         f"Every hidden state of the Belief Hypernetwork,\nprojected on its top two principal axes. Glow is\nlog tick density across {n_states:,} states.",
         [(f"{n_states/1000:.0f}k", "hidden states"), ("512", "dimensions"), (f"{100*ev[:2].sum():.0f}%", "variance in 2 axes")])
    ax = fig.add_axes([xs[0] + 0.004, Y + 0.35, W - 0.008, img_h - 0.002])
    lo, hi = np.percentile(p, [0.05, 99.95], axis=0)
    H2, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=(300, 170), range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    ax.imshow(glow(H2).T, origin="lower", cmap="inferno", aspect="auto", interpolation="bilinear", vmin=0, vmax=1)
    ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

    # Card 2: belief trajectories
    final = b_true[tick == 239]
    card(fig, (xs[1], Y, W, H), "Finding the goal suit, tick by tick",
         f"Belief placed on the true goal suit over the 240-tick\nmarket, one glowing trace per deal ({n_deals} deals).\nChance level is 25%.",
         [(f"{100*np.median(final):.0f}%", "median final belief"), (f"{100*np.mean(final > 0.5):.0f}%", "deals above 50%"),
          (f"+{profit[:, 1].mean():.1f}", "mean profit / deal")])
    ax = fig.add_axes([xs[1] + 0.004, Y + 0.35, W - 0.008, img_h - 0.002])
    ax.set_facecolor("black")
    order = np.lexsort((tick, deal))
    segs = [np.column_stack([tick[order][deal[order] == d], b_true[order][deal[order] == d]]) for d in np.unique(deal)]
    # additive glow: three passes, wide-dim to thin-bright
    ends = np.array([s[-1, 1] for s in segs])
    cols = plt.get_cmap("plasma")(0.15 + 0.8 * ends)
    for lw, a in [(3.0, 0.010), (1.2, 0.025), (0.45, 0.10)]:
        c = cols.copy(); c[:, 3] = a
        ax.add_collection(LineCollection(segs, colors=c, linewidths=lw))
    ax.plot([0, 239], [0.25, 0.25], color="#ffffff", lw=0.8, ls=(0, (3, 3)), alpha=0.45)
    ax.text(236, 0.27, "chance", color=SUB, fontsize=8.5, ha="right")
    ax.text(4, 0.94, "1.0", color=DIM, fontsize=8); ax.text(4, 0.03, "0.0", color=DIM, fontsize=8)
    ax.text(236, 0.03, "tick 240", color=DIM, fontsize=8, ha="right")
    ax.set_xlim(0, 239); ax.set_ylim(0, 1.0); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

    # Card 3: profit bars
    card(fig, (xs[2], Y, W, H), "Profit per game, five architectures",
         "Mean profit per game at width 512 on clean tables,\n8 seeds each. Belief Hypernetwork beats Yang (2026)\nPPO by +$18.19 pooled over both widths.",
         [(f"{n_runs}", "training runs"), ("+$18.19", "Hypernetwork gain"), (f"{means['m2']/means['base_cc']:.1f}×", "vs. Yang (2026), h=512")])
    ax = fig.add_axes([xs[2] + 0.14, Y + 0.385, W - 0.155, img_h - 0.07])
    ax.set_facecolor(CARD)
    vals = [means[k] for k, _ in ARMS]
    ys = np.arange(len(ARMS))[::-1]
    vmax = max(vals)
    for yy, (k, lab), v in zip(ys, ARMS, vals):
        hl = k == "m2"
        ax.barh(yy, vmax * 1.0, height=0.30, color="#1A1D23", lw=0)
        ax.barh(yy, v, height=0.30, color="#FFFFFF" if hl else "#4A505C", lw=0)
        ax.text(-0.025 * vmax, yy, lab, ha="right", va="center", color=TXT if hl else SUB, fontsize=10.5,
                weight="bold" if hl else "normal")
        ax.text(vmax * 1.03, yy, f"+${v:.2f}", ha="left", va="center", color=TXT if hl else SUB,
                fontsize=10, family="DejaVu Sans Mono")
    ax.set_xlim(0, vmax * 1.3); ax.set_ylim(-0.6, len(ARMS) - 0.4)
    ax.set_axis_off()

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_hero_showcase.{ext}", dpi=300, facecolor=BG)
    print(f"states={n_states} deals={n_deals} runs={n_runs} cells={n_cells} ev2={ev[:2].sum():.3f} "
          f"median_final={np.median(final):.3f} frac>0.5={np.mean(final>0.5):.3f} profit={profit[:,1].mean():.2f} means={vals}")


if __name__ == "__main__":
    main()

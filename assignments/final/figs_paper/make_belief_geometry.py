"""White-background 3-panel scientific figure for the Figgie paper (replaces dark showcase in main.tex).

Shows three clear patterns from real Figgie data (h=512, seed 301 + 112-run benchmark):
  (a) Top-2 SVD of the Belief Hypernetwork's live bilinear logit shift hyp_w(z, b), colored by
      dominant inferred goal suit (4 distinct suit-conditioned rays/clusters).
  (b) True-goal posterior trajectories over 240 ticks across 300 real deals, split into top-quartile
      profitable deals vs. bottom-quartile losing deals (median + IQR + faint traces).
  (c) Architecture comparison at width 512 on Matched Pool (Shuffled), with gap-closure annotations.
"""
import re
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

T5894 = Path("/home/nicholas/worktrees/figgie-rl/t5894")
sys.path.insert(0, str(T5894 / "scripts" / "whitebox"))
import wb_core as W  # noqa: E402

WB = Path("/home/nicholas/scratch/2026-12-05/wb_states/states_h512_s301")
SUMMARY = T5894 / "results/t5894/confirm_optA_summary.txt"
OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})

INK, MUTE, GRID = "#0F172A", "#64748B", "#E2E8F0"
SUIT_META = [
    ("♠ Spades", "#1E293B", "♠"),
    ("♣ Clubs", "#0F766E", "♣"),
    ("♥ Hearts", "#DC2626", "♥"),
    ("♦ Diamonds", "#D97706", "♦"),
]
ARMS = [
    ("base_cc", "Yang (2026) PPO", "#64748B"),
    ("raw_exog", "Concatenated Belief", "#D97706"),
    ("slot_exog", "Valuation Slots", "#0F766E"),
    ("m2", "Belief Hypernetwork", "#2563EB"),
    ("oracle", "Goal-Aware Oracle", "#DC2626"),
]


def parse_arm_means(text, width=512, table="T_clean_rs"):
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(\w+)\|(\d+)\|(\w+)\s+([+-][\d.]+)\s+\[", line)
        if m and int(m.group(2)) == width and m.group(3) == table:
            out[m.group(1)] = float(m.group(4))
    return out


def compute_hyp_w_svd(z_mmap, x_mmap, tick, n_pts=6000):
    net = W.build_net("m2_pool", 512, 301)
    net.eval()
    idx_late = np.where(tick >= 80)[0]
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(idx_late, size=min(n_pts, len(idx_late)), replace=False))
    z = torch.from_numpy(np.asarray(z_mmap[idx], dtype=np.float32))
    x = np.asarray(x_mmap[idx], dtype=np.float32)
    b = torch.from_numpy(x[:, W.M2_IDX])
    b_bar = b.mean(0, keepdim=True)
    with torch.no_grad():
        W_hyp = net.state_dict()["hyp_w.weight"].float().view(16, 257, 512)
        db = b - b_bar
        delta = torch.zeros((len(idx), 257), dtype=torch.float32)
        for k in range(16):
            delta += db[:, k:k + 1] * (z @ W_hyp[k].T)
        delta = delta.numpy()
    mu = delta.mean(0)
    _, s, vt = np.linalg.svd(delta - mu, full_matrices=False)
    ev = (s ** 2) / (s ** 2).sum()
    proj = (delta - mu) @ vt[:2].T
    belief = x[:, 45:49]
    dom_suit = belief.argmax(axis=1)
    conf = belief.max(axis=1)
    return proj, dom_suit, conf, ev


def main():
    means = parse_arm_means(SUMMARY.read_text())
    z = np.load(WB / "z_m2.npy", mmap_mode="r")
    x = np.load(WB / "x.npy", mmap_mode="r")
    goal = np.load(WB / "goal.npy")
    tick = np.load(WB / "tick.npy")
    deal = np.load(WB / "deal.npy")
    profit = np.load(WB / "profit_deal.npy")

    proj, dom_suit, conf, ev = compute_hyp_w_svd(z, x, tick)

    fig = plt.figure(figsize=(11.2, 3.25), facecolor="white")
    ax_a = fig.add_axes([0.060, 0.17, 0.255, 0.69])
    ax_b = fig.add_axes([0.375, 0.17, 0.265, 0.69])
    ax_c = fig.add_axes([0.765, 0.17, 0.220, 0.69])

    # ---- Panel (a): Rank-4 bilinear action geometry colored by dominant inferred suit ----
    ax = ax_a
    ax.set_facecolor("white")
    keep = conf >= 0.45
    offsets = [(18, 18), (0, 22), (-22, 14), (16, -22)]  # clean non-overlapping label positions per suit
    for s_idx, (lab, col, sym) in enumerate(SUIT_META):
        m = keep & (dom_suit == s_idx)
        ax.scatter(proj[m, 0], proj[m, 1], s=4.0, alpha=0.30, color=col, edgecolors="none", rasterized=True)
        if m.sum() > 10:
            # Place suit marker at 80th-percentile radius along each suit's ray so all 4 are clearly separated
            pts = proj[m]
            r = np.hypot(pts[:, 0], pts[:, 1])
            top_pts = pts[r >= np.percentile(r, 75)]
            cx, cy = np.median(top_pts[:, 0]), np.median(top_pts[:, 1])
            dx, dy = offsets[s_idx]
            ax.scatter([cx], [cy], s=36, color=col, edgecolors="white", lw=1.0, zorder=5)
            ax.annotate(f"{sym} {lab.split()[1]}", xy=(cx, cy), xytext=(cx + dx, cy + dy),
                        color=col, fontsize=7.0, weight="bold", va="center", ha="center", zorder=6,
                        bbox=dict(fc="white", ec=col, lw=0.5, alpha=0.92, pad=1.2),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.6, alpha=0.7))
    ax.axhline(0, color=GRID, lw=0.7, zorder=0)
    ax.axvline(0, color=GRID, lw=0.7, zorder=0)
    ax.set_xlabel(f"Bilinear logit axis 1 ({100*ev[0]:.0f}% var.)", color=INK, fontsize=7.5)
    ax.set_ylabel(f"Bilinear logit axis 2 ({100*ev[1]:.0f}% var.)", color=INK, fontsize=7.5)
    ax.set_title("a   Rank-4 bilinear action geometry", loc="left", fontsize=8.5, weight="bold", color=INK, pad=6)
    ax.text(0.03, 0.96, f"top 4 axes = {100*ev[:4].sum():.0f}% energy\ncolored by argmax P(goal)",
            transform=ax.transAxes, va="top", fontsize=6.4, color=MUTE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=6.8, colors=MUTE)

    # ---- Panel (b): Belief trajectory split by top vs bottom profit quartile ----
    ax = ax_b
    ax.set_facecolor("white")
    belief = np.asarray(x[:, 45:49], dtype=np.float32)
    b_true = belief[np.arange(len(goal)), goal]
    uniq_deals = np.unique(deal)
    order = np.lexsort((tick, deal))
    B_mat = b_true[order].reshape(len(uniq_deals), 240)
    p_m2 = profit[:, 1]
    q75, q25 = np.percentile(p_m2, [75, 25])
    hi_mask = p_m2 >= q75
    lo_mask = p_m2 <= q25
    ts = np.arange(240)

    for row in B_mat[hi_mask][:25]:
        ax.plot(ts, row, color="#0F766E", alpha=0.08, lw=0.6)
    for row in B_mat[lo_mask][:25]:
        ax.plot(ts, row, color="#DC2626", alpha=0.08, lw=0.6)

    hi_m, lo_m = p_m2[hi_mask].mean(), p_m2[lo_mask].mean()
    for mask, col, lab in [
        (hi_mask, "#0F766E", f"Top quartile profit (mean +${hi_m:.0f})"),
        (lo_mask, "#DC2626", f"Bottom quartile (mean −${abs(lo_m):.0f})"),
    ]:
        med = np.median(B_mat[mask], axis=0)
        p25, p75 = np.percentile(B_mat[mask], [25, 75], axis=0)
        ax.fill_between(ts, p25, p75, color=col, alpha=0.16, lw=0)
        ax.plot(ts, med, color=col, lw=1.8, label=lab)

    ax.axhline(0.25, color=MUTE, ls="--", lw=0.8)
    ax.text(236, 0.275, "chance (0.25)", color=MUTE, fontsize=6.3, ha="right")
    ax.set_xlim(0, 239)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Market tick (of 240)", color=INK, fontsize=7.5)
    ax.set_ylabel("Inferred P(true goal suit)", color=INK, fontsize=7.5)
    ax.set_title("b   Belief lock-in separates winning deals", loc="left", fontsize=8.5, weight="bold", color=INK, pad=6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88, fontsize=6.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=6.8, colors=MUTE)

    # ---- Panel (c): Architecture profit at width 512 ----
    ax = ax_c
    ax.set_facecolor("white")
    ys = np.arange(len(ARMS))
    vals = [means[k] for k, _, _ in ARMS]
    cols = [c for _, _, c in ARMS]
    labs = [l for _, l, _ in ARMS]
    ax.barh(ys, vals, height=0.56, color=cols, alpha=0.9, edgecolor="none")
    for yy, (k, lab, col), v in zip(ys, ARMS, vals):
        extra = " (3.4×)" if k == "m2" else (" (oracle)" if k == "oracle" else "")
        ax.text(v + 2.0, yy, f"+${v:.2f}{extra}", va="center", ha="left",
                fontsize=6.7, color=INK if k == "m2" else MUTE, weight="bold" if k == "m2" else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels(labs, fontsize=7.1, color=INK)
    ax.set_xlim(0, 152)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Mean profit (\\$/game, h=512)", color=INK, fontsize=7.5)
    ax.set_title("c   Interface governs profit (h=512)", loc="left", fontsize=8.5, weight="bold", color=INK, pad=6)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=6.8, colors=MUTE)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_belief_geometry.{ext}", dpi=250, facecolor="white")
    print(f"DONE: ev4={ev[:4].sum():.3f}, hi_final={np.median(B_mat[hi_mask, -1]):.3f}, lo_final={np.median(B_mat[lo_mask, -1]):.3f}")


if __name__ == "__main__":
    main()

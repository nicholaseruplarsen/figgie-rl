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

    z = np.load(WB / "z_m2.npy", mmap_mode="r")
    x = np.load(WB / "x.npy", mmap_mode="r")
    goal = np.load(WB / "goal.npy")
    tick = np.load(WB / "tick.npy")
    deal = np.load(WB / "deal.npy")
    profit = np.load(WB / "profit_deal.npy")

    proj, dom_suit, conf, ev = compute_hyp_w_svd(z, x, tick)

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

    from render_paper import geometry
    geometry(proj, dom_suit, conf, ev, B_mat, hi_mask, lo_mask, ARMS)


if __name__ == "__main__":
    main()

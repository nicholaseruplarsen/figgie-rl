"""Two-panel hyperparameter study figure for Figgie PPO.

    python make_hyperparam_constellation.py            # draw from the CSV beside this file
    python make_hyperparam_constellation.py --extract  # first rebuild the CSV from the raw run folders

Left: every sweep trial, cumulative sweep budget against profit, with each search method's Pareto frontier.
Right: where the trials sit in each hyperparameter's searched range, coloured by profit on a smooth map whose hue turns
fastest near the top 25% and top 10% of sweep trials. Bars under the dots span
the middle half of the top 10% of sweep trials.
"""
import argparse
import csv
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import FuncNorm
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figs_paper"))
import paper_style as S  # noqa: E402

CSV = HERE / "hyperparam_trials.csv"
HOME = Path.home()
RANDOM_DIR = HOME / "scratch/2026-11-25/e1_random"
PROTEIN_DIR = HOME / "compute-sync/geoff/6a1d240c/e1"
CLIP_DIR = HOME / "scratch/2026-12-20/t7607"
PARAMS = ("learning_rate", "ent_coef", "clip_coef", "gae_lambda", "vf_coef", "max_grad_norm")
FIELDS = ("study", "sweep", "tuner", "trial", "profit", "steps", "cum_steps", *PARAMS)

LOW_CLIP, STD_CLIP = (0.00625, 0.0125, 0.025), (0.2, 0.4)
PRIMARY_LR = 1.086885e-4
Y_LO, Y_HI = -12, 26.5
METHOD = {"random": ("Random search (R)", S.GOLD, "o"), "protein": ("PROTEIN (P)", S.BLUE, "o")}
PROFIT = plt.get_cmap("viridis_r")  # yellow, teal, purple
PEAK = {"random": ("R", "#8F6400", (950, 21.3), "right"), "protein": ("P", S.BLUE, (65.5, 24.6), "center")}
P_LO, P_HI = 0, 20


# ---------- core: data in, data out ----------
def parse_ledger(records):
    """Join ask and tell records into scored trials in id order, with the sweep's running step total."""
    asked = {i: p for r in records if r["kind"] == "ask" for i, p in zip(r["ids"], r["params"])}
    told = sorted((r for r in records if r["kind"] == "tell" and r.get("score") is not None), key=lambda r: r["id"])
    assert len({r["id"] for r in told}) == len(told), "a trial was scored twice"
    out, total = [], 0
    for r in told:
        total += r["cost_steps"]
        p = r.get("params") or asked[r["id"]]
        out.append(dict(trial=r["id"], profit=r["score"], steps=r["cost_steps"], cum_steps=total,
                        **{k: p[k] for k in PARAMS}))
    return out


def frontier(cost, value):
    """Points no other point beats on both lower cost and higher value, by rising cost."""
    best, keep = -np.inf, []
    for i in sorted(range(len(cost)), key=lambda i: (cost[i], -value[i])):
        if value[i] > best:
            best = value[i]
            keep.append(i)
    return keep


def cutoff(profits, share):
    """Lowest profit still inside the best `share` of trials."""
    return sorted(profits, reverse=True)[round(share * len(profits)) - 1]


def tier_norm(profits):
    """Stretch profit so the lower 75% stays yellow to green and the top 10% is indigo to purple, and return the two cutoffs."""
    top25, top10 = cutoff(profits, 0.25), cutoff(profits, 0.10)
    v, u = [P_LO, top25, top10, P_HI], [0, 0.3, 0.75, 1]


    def fwd(x):
        x = np.asarray(x, float)
        return np.where(x < P_LO, x - P_LO, np.where(x > P_HI, 1 + x - P_HI, np.interp(x, v, u)))

    def inv(y):
        y = np.asarray(y, float)
        return np.where(y < 0, y + P_LO, np.where(y > 1, y - 1 + P_HI, np.interp(y, u, v)))

    return FuncNorm((fwd, inv), P_LO, P_HI), top25, top10


def spread(x_log, half):
    """Even vertical offsets in [-half, half], a low-discrepancy sequence along the row so neighbours separate."""
    off = np.empty(len(x_log))
    off[np.argsort(x_log, kind="stable")] = ((np.arange(len(x_log)) * (np.sqrt(5) - 1) / 2 + 0.5) % 1 * 2 - 1) * half
    return off


def clip_contrast(rows):
    """Seed-paired low-clip minus standard-clip profit at the primary learning rate."""
    by = {}
    for r in rows:
        if abs(r["learning_rate"] / PRIMARY_LR - 1) < 1e-6:
            by.setdefault(r["trial"], {})[r["clip_coef"]] = r["profit"]
    return np.array([np.mean([d[c] for c in LOW_CLIP]) - np.mean([d[c] for c in STD_CLIP]) for d in by.values()])


# ---------- shell: files ----------
def extract():
    rows = []
    jl = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for tuner, root in (("random", RANDOM_DIR), ("protein", PROTEIN_DIR)):
        for f in sorted(root.glob(f"*-{tuner}-*/trials.jsonl")):
            rows += [dict(study="sweep", sweep=f.parent.name, tuner=tuner, **t) for t in parse_ledger(jl(f))]
    for f in sorted(CLIP_DIR.glob("D/*/trials.jsonl")):
        tuner = f.parent.name.split("_")[1]
        rows += [dict(study="replication", sweep=f.parent.name, tuner=tuner, **t) for t in parse_ledger(jl(f))]
    for f in sorted(CLIP_DIR.glob("A[12]/*/eval.json")):
        s = json.loads((f.parent / "spec.json").read_text())
        steps = s["updates"] * s["steps"] * s["envs"]
        rows.append(dict(study="controlled", sweep=s["block"], tuner="", trial=s["seed"],
                         profit=json.loads(f.read_text())["profit"], steps=steps, cum_steps="",
                         learning_rate=s["lr"], ent_coef=s["ent"], clip_coef=s["clip"], gae_lambda=s["lam"],
                         vf_coef=s["vf"], max_grad_norm=s["max_grad_norm"]))
    with CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)


def load():
    num = lambda k, v: v if k in ("study", "sweep", "tuner") or v == "" else float(v)
    rows = [{k: num(k, v) for k, v in r.items()} for r in csv.DictReader(CSV.open())]
    trials = [r for r in rows if r["study"] != "controlled"]
    ctrl = [r for r in rows if r["study"] == "controlled"]
    # Checks against the sealed summaries of both studies.
    n = lambda s, t: sum(r["study"] == s and r["tuner"] == t for r in trials)
    assert (n("sweep", "random"), n("sweep", "protein")) == (84, 53)
    assert (n("replication", "random"), n("replication", "protein")) == (60, 60)
    assert len(ctrl) == 77
    assert max(r["profit"] for r in trials) == 18.44
    d = clip_contrast(ctrl)
    assert len(d) == 5 and abs(d.mean() - 5.177666666666665) < 1e-9
    return trials, ctrl, d.mean()


# ---------- drawing ----------
def draw_left(ax, trials):
    best = max(trials, key=lambda r: r["profit"])
    for tuner, (name, color, mk) in METHOD.items():
        rs = [r for r in trials if r["tuner"] == tuner]
        x = np.array([r["cum_steps"] for r in rs]) / 1e6
        y = np.array([r["profit"] for r in rs])
        ok = y >= Y_LO
        ax.scatter(x[ok], y[ok], s=8, marker=mk, color=color, alpha=0.5, lw=0, zorder=2)
        ax.scatter(x[~ok], np.full((~ok).sum(), Y_LO + 0.6), s=13, marker="v", color=color, alpha=0.8, lw=0, zorder=2)
        k = frontier(x, y)
        fx, fy = np.append(x[k], x.max()), np.append(y[k], y[k][-1])
        ax.step(fx, fy, where="post", color="white", lw=2.1, zorder=3)
        ax.step(fx, fy, where="post", color=color, lw=1.5, zorder=4)
        ax.scatter(x[k], y[k], s=15, color=color, ec="white", lw=0.5, zorder=5)
        # Best trial of this method: theta* is its setting, J its profit per game.
        i, sub, ink, xy, ha = k[-1], *PEAK[tuner]
        ax.annotate(rf"$J(\theta^{{*}}_{{\mathrm{{{sub}}}}}) = \${y[i]:.2f}$", (x[i], y[i]), xytext=xy, ha=ha, va="center",
                    fontsize=7.5, color=ink, zorder=10, arrowprops=dict(arrowstyle="-", color=ink, lw=0.7, shrinkA=1,
                                                                      shrinkB=4 if tuner == "protein" else 2.5))
    star(ax, best["cum_steps"] / 1e6, best["profit"])
    ax.set(xscale="log", xlim=(6.5, 950), ylim=(Y_LO, Y_HI), xlabel="Cumulative sweep budget\n(million game steps)",
           ylabel="Profit per game ($)")
    ax.set_xticks([10, 30, 100, 300], ["10", "30", "100", "300"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks([-10, 0, 10, 20], ["−10", "0", "10", "20"])
    ax.set_title("(a) Search progress", loc="left")


def star(ax, x, y):
    ax.scatter([x], [y], marker="*", s=75, color=S.RED, ec="white", lw=0.6, zorder=9)


def draw_right(ax, trials, ctrl, gain, norm):
    rows = [("Learning rate", "learning_rate", trials), ("Entropy coef.", "ent_coef", trials),
            ("Clip ε", "clip_coef", trials), ("Clip ε, controlled", "clip_coef", ctrl),
            ("GAE λ", "gae_lambda", trials), ("Value coef.", "vf_coef", trials),
            ("Gradient clip", "max_grad_norm", trials), ("Steps (millions)", "steps", trials)]
    best = max(trials, key=lambda r: r["profit"])
    for i, (label, key, rs) in enumerate(rows):
        scale = 1e6 if key == "steps" else 1
        rs = sorted(rs, key=lambda r: r["profit"])  # best drawn last, so on top
        x = np.log10([r[key] / scale for r in rs])
        ax.add_patch(FancyBboxPatch((x.min(), i - 0.38), np.ptp(x), 0.76, boxstyle="round,pad=0.07,rounding_size=0.07",
                                    mutation_aspect=0.4, fc="#EEF0F2", ec="#C9CED3", lw=0.5, zorder=1))
        ax.scatter(x, i - 0.08 + spread(x, 0.26), c=[r["profit"] for r in rs], cmap=PROFIT, norm=norm, s=4.5, lw=0,
                   zorder=3)
        if rs[0]["study"] != "controlled":
            top = np.percentile(x[-round(0.1 * len(rs)):], [25, 75])
            print(f"{label}: top 10% middle half {10 ** top[0]:.3g} to {10 ** top[1]:.3g}")
            mid, w = top.mean(), max(np.ptp(top), 0.09)  # narrow spans get a visible minimum width
            ax.plot([mid - w / 2, mid + w / 2], [i + 0.3] * 2, color=S.BLACK, lw=2, solid_capstyle="butt", zorder=4)
            star(ax, np.log10(best[key] / scale), i - 0.08)
        else:
            ax.text(x.max() + 0.14, i, f"+${gain:.2f} at low ε", va="center", fontsize=7.5, color=S.BLACK)
    ax.set(xlim=(-4.75, 2.6), ylim=(len(rows) - 0.45, -0.55), xlabel="Value (log scale)")
    ax.set_xticks([-4, -3, -2, -1, 0, 1], ["$10^{-4}$", "$10^{-3}$", "0.01", "0.1", "1", "10"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_title("(b) Where trials land", loc="left")


def check_text(fig):
    """Font sizes in 7.0 to 9.5 pt, no internal names, nothing clipped, no two labels touching."""
    S.assert_readable(fig, target_width_in=S.NEURIPS_WIDTH, min_pt=7.0)
    r = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not (t.get_visible() and s):
            continue
        assert 7.0 <= t.get_fontsize() <= 9.5, (s, t.get_fontsize())
        plain = re.sub(r"(?<!\\)\$.*?(?<!\\)\$", "", s)  # a subscript in math is not a visible underscore
        assert "_" not in plain and "T-" not in plain, s
        b = Text.get_window_extent(t, r)  # the words only, without an annotation leader line
        in_axis = t.axes is None or any(t in a.get_ticklabels() for a in (t.axes.xaxis, t.axes.yaxis))
        if in_axis and not fig.bbox.overlaps(b):
            continue
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.x1 and b.y1 <= fig.bbox.y1, f"clipped: {s}"
        boxes.append((s, b))
    hits = [(a, b) for (a, p), (b, q) in combinations(boxes, 2) if p.overlaps(q)]
    assert not hits, hits
    sizes = sorted({t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    print(f"text ok: {len(boxes)} labels, {len(hits)} overlaps, sizes {sizes} pt, width {fig.get_figwidth()} in")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    if ap.parse_args().extract:
        extract()
    trials, ctrl, gain = load()
    S.apply()
    plt.rcParams.update({"axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 8, "legend.fontsize": 7.5})
    fig = plt.figure(figsize=(S.NEURIPS_WIDTH, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1, 0.035])
    axl, axr = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    draw_left(axl, trials)
    norm, top25, top10 = tier_norm([r["profit"] for r in trials])
    draw_right(axr, trials, ctrl, gain, norm)
    h = [plt.Line2D([], [], color=c, marker=m, ms=3.5, lw=1.5, label=n) for n, c, m in METHOD.values()]
    h.append(plt.Line2D([], [], color=S.RED, marker="*", ms=8, mec="white", mew=0.5, lw=0, label="Best trial"))
    h.append(plt.Line2D([], [], color=S.BLACK, lw=2, label="Top 10%, middle half"))
    axk = fig.add_subplot(gs[1, 0])
    axk.axis("off")
    axk.legend(handles=h, loc="upper center", bbox_to_anchor=(0.42, 2.6), ncol=1, handlelength=1.6, labelspacing=0.3,
               borderaxespad=0)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, PROFIT), cax=fig.add_subplot(gs[1, 1]), orientation="horizontal",
                      extend="both")
    cb.set_label("Profit per game ($)")
    cb.set_ticks([P_LO, top25, top10, P_HI], labels=[f"{P_LO}", f"{top25:.1f}\nTop 25%", f"{top10:.1f}\nTop 10%", f"{P_HI}"])
    cb.minorticks_off()
    n = [sum(r["profit"] >= c for r in trials) for c in (top25, top10)]
    m = [sum(r["profit"] >= c for r in ctrl) for c in (top25, top10)]
    print(f"cutoffs {top25} and {top10}: {n} of {len(trials)} sweep trials, {m} of {len(ctrl)} controlled runs")
    cb.outline.set_linewidth(0.5)
    check_text(fig)
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig_hyperparam_constellation.{ext}", dpi=300)
    print("below axis:", sum(r["profit"] < Y_LO for r in trials), "of", len(trials))


if __name__ == "__main__":
    main()

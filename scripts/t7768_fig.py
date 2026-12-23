"""T-7768 figure: (left) greedy profit from Matched to Legacy to Unseen opponents, (right) learning curves with a band of
one seed SD.

  python scripts/t7768_fig.py --summary results/t7768/summary.json --out results/t7768/fig_world_model [--dark]"""
import argparse
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# colour = backbone, line and marker = what was added
LINES = [("slot_pool", "Slots", "slots", "o", "-"), ("slots_wm", "Slots + world model", "slots", "D", "--"),
         ("slots_wm_shuf", "Slots + shuffled", "slots", "x", ":"), ("m2_pool", "Hypernet", "hyper", "o", "-"),
         ("hyper_wm", "Hypernet + world model", "hyper", "D", "--"), ("hyper_wm_shuf", "Hypernet + shuffled", "hyper", "x", ":")]
COLOR = {False: dict(slots="#0072B2", hyper="#D55E00"), True: dict(slots="#56B4E9", hyper="#F0915A")}
X = ["Matched", "Legacy", "Unseen"]


def draw(s, dark=False):
    fg, bg = ("#E6E6E6", "#161616") if dark else ("#222222", "white")
    plt.rcParams.update({"font.size": 8, "text.color": fg, "axes.labelcolor": fg, "axes.edgecolor": fg, "xtick.color": fg, "ytick.color": fg,
                         "axes.titlesize": 8.5, "pdf.fonttype": 42, "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 3.1), layout="constrained", width_ratios=[1.25, 1])
    shown = [x for x in LINES if x[0] in s["levels"]]
    for i, (m, name, f, mk, ls) in enumerate(shown):
        c, lv = COLOR[dark][f], s["levels"][m]
        y = [lv[x]["mean"] for x in X]
        ax.errorbar([k + 0.075 * (i - (len(shown) - 1) / 2) for k in range(3)], y, yerr=[lv[x]["ci95"][1] - lv[x]["mean"] for x in X], color=c, marker=mk,
                    ls=ls, ms=4.5, lw=1.4, elinewidth=0.9, capsize=2, label=name)
        runs = [v for k, v in s["curves"].items() if k.rsplit("_s", 1)[0] == m]
        if runs:
            u = [p[0] for p in runs[0]]
            mu, sd = zip(*((mean(v), stdev(v)) for v in ([r[j][1] for r in runs] for j in range(len(u)))))
            bx.plot(u, mu, color=c, ls=ls, lw=1.4)
            bx.fill_between(u, [a - b for a, b in zip(mu, sd)], [a + b for a, b in zip(mu, sd)], color=c, alpha=0.15, lw=0)
    ax.axhline(0, color=fg, lw=0.6, alpha=0.5)
    ax.set_xticks(range(3), X)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylabel("Profit per game ($)")
    ax.set_title("After training, by opponents", loc="left")
    bx.set_title("During training, Matched pool", loc="left")
    bx.set_xlabel("PPO updates")
    bx.set_xticks([0, 500, 1000])
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=7.5, ncols=2 if len(shown) > 3 else 3, loc="outside lower center")
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dark", action="store_true")
    a = ap.parse_args()
    fig = draw(json.load(open(a.summary)), a.dark)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}{'_dark' if a.dark else ''}.{ext}", dpi=300)

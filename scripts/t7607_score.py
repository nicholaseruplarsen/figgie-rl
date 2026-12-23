"""Score T-7607 results by the sealed prereg rules and render publication figures.

Thin I/O + plotting shell around the pure functional core in scripts/t7607_core.py.

Usage:
    python scripts/t7607_score.py --data-dir ~/scratch/2026-12-20/t7607 --out-dir results/t7607
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7607_core as core  # noqa: E402


def _read_post_update_means(train_log: Path, min_update: int = 51) -> dict[str, float]:
    keys = ["post_kl", "post_max_ratio_dev", "post_p99_ratio_dev", "post_mean_ratio_dev", "post_overshoot_frac", "clipfrac"]
    acc: dict[str, list[float]] = {k: [] for k in keys}
    if not train_log.exists():
        return {}
    for line in train_log.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row.get("update", 0)) < min_update:
            continue
        for k in keys:
            if k in row and row[k] is not None:
                acc[k].append(float(row[k]))
    return {k: (sum(v) / len(v)) for k, v in acc.items() if v}


def load_part_a(data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for sp in core.part_a_specs():
        rdir = data_dir / sp["block"] / sp["run_id"]
        ev_path = rdir / "eval.json"
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text())
        post = _read_post_update_means(rdir / "train_log.jsonl")
        rows.append(dict(
            run_id=sp["run_id"],
            lr=sp["lr"],
            clip=sp["clip"],
            seed=sp["seed"],
            profit=float(ev["profit"]),
            ci95=float(ev["ci95"]),
            **post,
        ))
    return rows


def load_part_b(data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for sp in core.part_b_specs():
        rdir = data_dir / "B" / sp["run_id"]
        e500 = rdir / "eval_u500.json"
        e1000 = rdir / "eval.json"
        if not e500.exists() and not e1000.exists():
            continue
        rec = dict(
            run_id=sp["run_id"],
            cfg=sp["meta"]["config_key"],
            tuner=sp["meta"]["tuner"],
            tier=sp["meta"]["tier"],
            seed=sp["seed"],
            profit_u500=float(json.loads(e500.read_text())["profit"]) if e500.exists() else None,
            profit_u1000=float(json.loads(e1000.read_text())["profit"]) if e1000.exists() else None,
        )
        rows.append(rec)
    return rows


def load_part_c(data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    # Shared mom_on runs from Part A1
    for clip, seed, rid in core.part_c_shared_mom_on_ids():
        rdir = data_dir / "A1" / rid
        ev_path = rdir / "eval.json"
        post = _read_post_update_means(rdir / "train_log.jsonl")
        if post and ev_path.exists():
            ev = json.loads(ev_path.read_text())
            rows.append(dict(run_id=rid, arm="mom_on", clip=clip, seed=seed, profit=float(ev["profit"]), **post))
    # New mom_off runs from Block C
    for sp in core.part_c_specs():
        rdir = data_dir / "C" / sp["run_id"]
        ev_path = rdir / "eval.json"
        post = _read_post_update_means(rdir / "train_log.jsonl")
        if post and ev_path.exists():
            ev = json.loads(ev_path.read_text())
            rows.append(dict(
                run_id=sp["run_id"],
                arm=sp["meta"]["arm"],
                clip=sp["clip"],
                seed=sp["seed"],
                profit=float(ev["profit"]),
                **post,
            ))
    return rows


def load_part_d(data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for sw in core.part_d_sweep_specs():
        sp = data_dir / "D" / sw["sweep_id"] / "summary.json"
        if sp.exists():
            rows.append(json.loads(sp.read_text()))
    return rows


def _plot_all(scores: dict[str, Any], runs_c: list[dict[str, Any]], sweeps_d: list[dict[str, Any]], fig_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    saved: list[str] = []

    # Okabe-Ito palette
    BLUE, ORANGE, TEAL, VERM, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"

    # Fig 1: Part A clip response curve + clip x lr heatmap
    sa = scores["A"]
    if any(pt["n"] > 0 for pt in sa["curve"]):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
        clips = [pt["clip"] for pt in sa["curve"]]
        means = [pt["mean"] for pt in sa["curve"]]
        err_lo = [pt["mean"] - pt["ci_lo"] if not math.isnan(pt.get("ci_lo", float("nan"))) else 0.0 for pt in sa["curve"]]
        err_hi = [pt["ci_hi"] - pt["mean"] if not math.isnan(pt.get("ci_hi", float("nan"))) else 0.0 for pt in sa["curve"]]

        ax1.errorbar(clips, means, yerr=[err_lo, err_hi], fmt="o-", color=BLUE, lw=2, capsize=4, markersize=6, label="Mean +/- 95% CI (n=5 seeds)")
        ax1.axvline(0.025, color=VERM, ls="--", lw=1.2, label="E1 floor (0.025)")
        ax1.axvline(0.2, color="#666666", ls=":", lw=1.2, label="PPO default (0.2)")
        ax1.set_xscale("log", base=2)
        ax1.set_xticks(clips)
        ax1.set_xticklabels([f"{c:g}" for c in clips], rotation=25)
        ax1.set_xlabel("PPO clip coefficient")
        ax1.set_ylabel("Mean profit ($/game, 4,000 fresh deals)")
        p = sa["primary"]
        ax1.set_title(f"Part A: Clip response at lr=1.09e-4\nLow-Std = {p['mean']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}], verdict={sa['verdict']}")
        ax1.legend(frameon=False, fontsize=8.5)

        mat = np.array([row["means"] for row in sa["heatmap"]], dtype=float)
        im = ax2.imshow(mat, aspect="auto", cmap="viridis")
        ax2.set_xticks(range(len(clips)))
        ax2.set_xticklabels([f"{c:g}" for c in clips], rotation=25)
        ax2.set_yticks(range(len(sa["heatmap"])))
        ax2.set_yticklabels([f"{r['lr']:.2e}" for r in sa["heatmap"]])
        ax2.set_xlabel("PPO clip coefficient")
        ax2.set_ylabel("Learning rate")
        ax2.set_title("Clip x Learning-rate heatmap ($/game)")
        ax2.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                if not math.isnan(mat[i, j]):
                    ax2.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", color="black" if im.norm(mat[i, j]) > 0.6 else "white", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax2, label="$/game", fraction=0.046, pad=0.04)
        fig.tight_layout()
        p1 = fig_dir / "fig1_partA_clip_curve_heatmap.png"
        fig.savefig(p1, dpi=180)
        plt.close(fig)
        saved.append(str(p1))

    # Fig 2: Part B sweep vs retest
    sb = scores["B"]
    cfgs = sb["at_500"]["per_config"]
    if any(c["retest"]["n"] > 0 for c in cfgs):
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        styles = {
            ("protein", "top"): (BLUE, "o", "PROTEIN top 4"),
            ("protein", "mid"): (BLUE, "^", "PROTEIN mid 2"),
            ("random", "top"): (ORANGE, "s", "Random top 4"),
            ("random", "mid"): (ORANGE, "D", "Random mid 2"),
        }
        seen = set()
        all_vals = []
        for c in cfgs:
            if c["retest"]["n"] == 0:
                continue
            col, mk, lbl = styles[(c["tuner"], c["tier"])]
            lab = lbl if lbl not in seen else None
            seen.add(lbl)
            x = c["e1_score"]
            y = c["retest"]["mean"]
            err = (c["retest"]["ci_hi"] - y) if not math.isnan(c["retest"]["ci_hi"]) else 0.0
            ax.errorbar([x], [y], yerr=[err], fmt=mk, color=col, capsize=3, markersize=7, label=lab)
            all_vals += [x, y]
        if all_vals:
            lo, hi = min(all_vals) - 1.5, max(all_vals) + 1.5
            ax.plot([lo, hi], [lo, hi], "--", color="#777777", lw=1.1, label="y = x (no shrinkage)")
        ax.set_xlabel("Original E1 sweep score ($/game)")
        ax.set_ylabel("Fresh retest score at 500 updates ($/game)")
        p = sb["primary"]
        ax.set_title(f"Part B: Sweep vs Retest (500 upd)\nPROTEIN-Random top4 = {p['mean']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}], {sb['verdict']}")
        ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        p2 = fig_dir / "fig2_partB_sweep_vs_retest.png"
        fig.savefig(p2, dpi=180)
        plt.close(fig)
        saved.append(str(p2))

    # Fig 3: Part C momentum mechanism
    if runs_c:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
        arms = [("mom_on", BLUE, "o-", "AdamW beta1=0.9 (lr)"),
                ("mom_off_same_lr", ORANGE, "s--", "beta1=0.0 (same lr)"),
                ("mom_off_rms_matched", TEAL, "^:", "beta1=0.0 (0.229x lr)")]
        for arm, col, fmt, lbl in arms:
            xs, kls, profs = [], [], []
            for c in core.PART_C_CLIPS:
                sub = [r for r in runs_c if r["arm"] == arm and abs(r["clip"] - c) < 1e-9]
                if sub:
                    xs.append(c)
                    kls.append(sum(r["post_kl"] for r in sub) / len(sub))
                    profs.append(sum(r["profit"] for r in sub) / len(sub))
            if xs:
                ax1.plot(xs, kls, fmt, color=col, lw=2, markersize=6, label=lbl)
                ax2.plot(xs, profs, fmt, color=col, lw=2, markersize=6, label=lbl)
        for ax in (ax1, ax2):
            ax.set_xscale("log", base=2)
            ax.set_xticks(core.PART_C_CLIPS)
            ax.set_xticklabels([f"{c:g}" for c in core.PART_C_CLIPS])
            ax.set_xlabel("PPO clip coefficient")
            ax.legend(frameon=False, fontsize=8.5)
        ax1.set_yscale("log")
        ax1.set_ylabel("Mean post-update exact KL")
        ax1.set_title(f"Part C: Policy movement after full update ({scores['C']['verdict']})")
        ax2.set_ylabel("Confirm profit ($/game)")
        ax2.set_title("Part C: Confirm profit across momentum arms")
        fig.tight_layout()
        p3 = fig_dir / "fig3_partC_momentum_mechanism.png"
        fig.savefig(p3, dpi=180)
        plt.close(fig)
        saved.append(str(p3))

    # Fig 4: Part D tuner replication
    if sweeps_d:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        prot = [s for s in sweeps_d if s["tuner"] == "protein"]
        rand = [s for s in sweeps_d if s["tuner"] == "random"]
        spread = lambda x, n: [x + 0.05 * (i - (n - 1) / 2) for i in range(n)]  # keeps tied winners visible
        ax1.scatter(spread(0, len(prot)), [s["winner_clip"] for s in prot], color=BLUE, s=65, zorder=3, label="PROTEIN")
        ax1.scatter(spread(1, len(rand)), [s["winner_clip"] for s in rand], color=ORANGE, s=65, zorder=3, label="Random")
        ax1.axhline(0.05, color=VERM, ls="--", lw=1.2, label="Low-clip threshold (0.05)")
        ax1.axhline(0.2, color="#666666", ls=":", lw=1.1, label="PPO default (0.2)")
        ax1.set_yscale("log", base=2)
        ax1.set_xticks([0, 1])
        ax1.set_xticklabels(["PROTEIN (5 seeds)", "Random (5 seeds)"])
        for ax in (ax1, ax2):
            ax.set_xlim(-0.4, 1.4)
        ticks = [0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
        ax1.set_yticks(ticks)
        ax1.set_yticklabels([f"{c:g}" for c in ticks])
        ax1.set_ylabel("Winning clip coefficient")
        sd = scores["D"]
        ax1.set_title(f"Part D: Winning clip across tuner seeds\nMWU p={sd['primary']['p']:.4f}, {sd['verdict']}")
        ax1.legend(frameon=False, fontsize=8, loc="center", bbox_to_anchor=(0.5, 0.36))

        ax2.scatter(spread(0, len(prot)), [s["heldout_profit"] for s in prot], color=BLUE, s=65, zorder=3)
        ax2.scatter(spread(1, len(rand)), [s["heldout_profit"] for s in rand], color=ORANGE, s=65, zorder=3)
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["PROTEIN winners", "Random winners"])
        ax2.set_ylabel("Held-out profit ($/game)")
        hd = sd["heldout_profit_diff"]
        ax2.set_title(f"Held-out winner profit\nDiff = {hd['mean']:+.2f} [{hd['ci_lo']:+.2f}, {hd['ci_hi']:+.2f}]")
        fig.tight_layout()
        p4 = fig_dir / "fig4_partD_tuner_replication.png"
        fig.savefig(p4, dpi=180)
        plt.close(fig)
        saved.append(str(p4))

    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    data_dir = Path(a.data_dir).expanduser()
    out_dir = Path(a.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    runs_a = load_part_a(data_dir)
    runs_b = load_part_b(data_dir)
    runs_c = load_part_c(data_dir)
    sweeps_d = load_part_d(data_dir)

    scores = core.score_all(runs_a, runs_b, runs_c, sweeps_d)
    counts = dict(A=len(runs_a), B=len(runs_b), C=len(runs_c), D=len(sweeps_d))
    payload = dict(counts=counts, scores=scores)
    (out_dir / "scores.json").write_text(json.dumps(payload, indent=2, default=str))

    figs = _plot_all(scores, runs_c, sweeps_d, out_dir / "figs")
    print(json.dumps(dict(counts=counts, verdicts={k: scores[k]["verdict"] for k in ("A", "B", "C", "D")}, figs=figs), indent=2))


if __name__ == "__main__":
    main()

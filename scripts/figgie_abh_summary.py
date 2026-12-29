"""Build results/figgie_abh/summary.json, per_seed.csv and fig_figgie_abh.{pdf,png} from the ABH Stage A evals.

Pure core: t95(), paired_seed_diffs(), belief_metrics(). Every profit contrast pairs two runs at the same seed on the
same 1,000 confirm deals (600_000 + 10_000 * (seed % 100)), deal by deal; the per-seed mean difference is averaged over
seeds with a 95% t-interval (df = seeds - 1). Reference runs: base_cc h512 (Yang 2026 PPO, confirm_optA), slot_dr and
m2_dr h512 (Stage B, the policies ABH is swapped into). Belief metrics use the tick-239 beliefs recorded inside the
evaluated games (8 seeds x 1,000 deals per table), and the offline belief run (results/figgie_abh/belief/belief.json).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ("T_clean_rs", "T_eval", "T_heldout")
EXPERTS = ("hand", "cc", "pool", "dr", "flow85", "flow98", "trk")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


# ----------------------------------------------------------------------------------------------- pure core
def t95(xs):
    xs = list(xs)
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T975.get(n - 1, 1.96) * sd / math.sqrt(n), n


def paired_seed_diffs(a, b, table):
    """a, b: {seed: run}. Per-seed mean of deal-by-deal a - b on one table, after asserting identical deals."""
    out = {}
    for s in sorted(set(a) & set(b)):
        assert a[s]["deals"] == b[s]["deals"], (s, a[s]["deals"], b[s]["deals"])
        pa, pb = a[s]["profit"][table], b[s]["profit"][table]
        assert len(pa) == len(pb) == 1000 or len(pa) == len(pb)
        out[s] = sum(x - y for x, y in zip(pa, pb)) / len(pa)
    return out


def ci_row(d):
    m, h, n = t95(d.values())
    return dict(diff=round(m, 3), ci95=round(h, 3), lo=round(m - h, 3), hi=round(m + h, 3), n_seeds=n,
                per_seed={str(k): round(v, 3) for k, v in d.items()})


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def bits_gain(p, ph, y):
    """Per-deal log2 p(y) - log2 p_hand(y)."""
    i = np.arange(len(y))
    return np.log2(np.clip(p[i, y], 1e-6, 1)) - np.log2(np.clip(ph[i, y], 1e-6, 1))


def belief_metrics(p, ph, y, seeds, perm_seed=0):
    """Pure: tick-239 belief gain over the hand prior (bits, mean and seed-level 95% t-CI), ECE, accuracy, and the
    shuffled-label placebo (gain scored on permuted goals: a belief that reads the real goal must not gain here)."""
    g = bits_gain(p, ph, y)
    per_seed = {int(s): float(g[seeds == s].mean()) for s in np.unique(seeds)}
    m, h, n = t95(per_seed.values())
    yp = np.random.default_rng(perm_seed).permutation(y)
    gp = bits_gain(p, ph, yp)
    pm, ph95, _ = t95([float(gp[seeds == s].mean()) for s in np.unique(seeds)])
    out_pl = dict(placebo_shuffled_ci95=round(ph95, 4),
                  placebo_gate="PASS" if pm + ph95 <= 0 else "FAIL")   # one-sided: no gain on shuffled goals
    return dict(**out_pl, delta_bits=round(float(g.mean()), 4), delta_bits_ci95=round(h, 4), ece=round(ece(p, y), 4),
                acc=round(float((p.argmax(1) == y).mean()) * 100, 2),
                placebo_shuffled_delta_bits=round(float(bits_gain(p, ph, yp).mean()), 4), n_games=int(len(y)))


def seeds_distinct(per_seed):
    """CRO check: per-seed metrics must be logged individually. True if no two seeds share a value."""
    v = list(per_seed.values())
    return len(set(v)) == len(v)


def placebo_gate(row):
    """CRO rule: a placebo arm (expected effect exactly 0) auto-fails if its 95% CI excludes 0."""
    return "PASS" if row["lo"] <= 0 <= row["hi"] else "FAIL"


# ----------------------------------------------------------------------------------------------- shell
def load_ref(glob):
    runs = {}
    for f in sorted(ROOT.glob(glob)):
        r = json.loads(f.read_text())
        runs[r["seed"]] = dict(deals=r["deals"], profit=r["profit"])
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(ROOT / "results/figgie_abh/eval"))
    ap.add_argument("--belief", default=str(ROOT / "results/figgie_abh/belief/belief.json"))
    ap.add_argument("--pin", default=str(ROOT / "results/figgie_abh/pin.json"))
    ap.add_argument("--pin-fv", default=str(ROOT / "results/figgie_abh/pin_fv.json"))
    ap.add_argument("--out", default=str(ROOT / "results/figgie_abh"))
    ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    refs = {"base_cc": load_ref("results/t5894/confirm_optA/base_cc_h512_s*/result.json"),
            "slot_dr": load_ref("results/unseen_adapt/stageB/slot_dr_h512_s*/result.json"),
            "m2_dr": load_ref("results/unseen_adapt/stageB/m2_dr_h512_s*/result.json")}
    abh = {}
    for f in sorted(list(Path(a.eval).glob("*__*.json")) + list(Path(a.eval + "_fv").glob("*__*.json"))):
        r = json.loads(f.read_text())
        abh.setdefault(f"{r['arm']}+abh_{r['mode']}", {})[r["seed"]] = r
    pin = json.loads(Path(a.pin).read_text()) if Path(a.pin).exists() else None
    if Path(a.pin_fv).exists():
        pin = {**(pin or {}), **{k: v for k, v in json.loads(Path(a.pin_fv).read_text()).items() if isinstance(v, dict)}}
        pin["total_differences"] = sum(v["differences"] for v in pin.values() if isinstance(v, dict))
    contrasts, rows, levels = {}, [], {}
    fv = {k.split("_", 1)[1]: v for k, v in abh.items() if k.startswith("fv+")}
    abh = {k: v for k, v in abh.items() if not k.startswith("fv+")}
    for name, runs in sorted(abh.items()):
        own = name.split("+")[0]
        contrasts[name] = {}
        for t in TABLES:
            c = {f"minus_{k}": ci_row(paired_seed_diffs(runs, refs[k], t)) for k in ("base_cc", "slot_dr", "m2_dr")}
            c["minus_own_dr"] = c[f"minus_{own}"]
            contrasts[name][t] = c
        for s, r in sorted(runs.items()):
            row = dict(arm=name, seed=s)
            for t in TABLES:
                row[f"{t}_mean"] = round(float(np.mean(r["profit"][t])), 3)
                for k in ("base_cc", "slot_dr", "m2_dr"):
                    row[f"{t}_minus_{k}"] = round(paired_seed_diffs({s: r}, refs[k], t)[s], 3)
            rows.append(row)
    for k, runs in {**refs, **abh}.items():
        levels[k] = {t: dict(zip(("mean", "ci95", "n"), [round(v, 3) for v in t95(
            [float(np.mean(r["profit"][t])) for r in runs.values()])])) for t in TABLES}
    refc = {k: {t: ci_row(paired_seed_diffs(refs[k], refs["base_cc"], t)) for t in TABLES} for k in ("slot_dr", "m2_dr")}
    # no-learner swap: the fixed FairValue trader fed each belief, zero policy training
    nolearn = {}
    if fv:
        for t in [t for t in TABLES if all(t in r["profit"] for v in fv.values() for r in v.values())]:
            nolearn[t] = {}
            for m, runs in sorted(fv.items()):
                nolearn[t][f"{m}_level"] = dict(zip(("mean", "ci95", "n"), [round(v, 3) for v in t95(
                    [float(np.mean(r["profit"][t])) for r in runs.values()])]))
                if m != "expert:hand" and "expert:hand" in fv:
                    nolearn[t][f"{m}_minus_hand"] = ci_row(paired_seed_diffs(runs, fv["expert:hand"], t))
                if m in ("trk", "match") and "expert:dr" in fv:
                    nolearn[t][f"{m}_minus_dr"] = ci_row(paired_seed_diffs(runs, fv["expert:dr"], t))
            if "match" in fv and "trk" in fv:
                nolearn[t]["match_minus_trk"] = ci_row(paired_seed_diffs(fv["match"], fv["trk"], t))
    for m, runs in sorted(fv.items()):
        for s, r in sorted(runs.items()):
            row = dict(arm=f"fv+abh_{m}", seed=s)
            for t in nolearn:
                row[f"{t}_mean"] = round(float(np.mean(r["profit"][t])), 3)
                for e in ("hand", "dr"):
                    if f"expert:{e}" in fv and m != f"expert:{e}":
                        row[f"{t}_minus_fv_{e}"] = round(paired_seed_diffs({s: r}, fv[f"expert:{e}"], t)[s], 3)
            rows.append(row)
    # per-seed logging check: copied data means two seeds share a full per-deal profit vector, which is asserted never
    # to happen. Means of whole-dollar profits over 1,000 deals can tie by chance, so ties are listed, not fatal.
    dup, ties = [], []
    for name, c in list(contrasts.items()) + [("fv", nolearn)]:
        for t, v in c.items():
            for k, row in (v.items() if isinstance(v, dict) else []):
                if isinstance(row, dict) and "per_seed" in row and not seeds_distinct(row["per_seed"]):
                    ties.append(f"{name}|{t}|{k}")
    for k, runs in {**refs, **abh, **{f"fv+{m}": r for m, r in fv.items()}}.items():
        for t in [t for t in TABLES if all(t in r["profit"] for r in runs.values())]:
            if not seeds_distinct({s: tuple(r["profit"][t]) for s, r in runs.items()}):
                dup.append(f"{k}|{t}|profit_vectors")
    assert not dup, f"duplicated per-seed profit vectors: {dup}"
    # placebo arms (expected effect exactly 0): each through the CRO gate
    placebos = {}
    if pin:
        for k, v in pin.items():
            if isinstance(v, dict):
                z = {str(i): 0.0 for i in range(v["n"])} if v["differences"] == 0 else None
                row = dict(diff=0.0, ci95=0.0, lo=0.0, hi=0.0, n_deals=v["n"]) if z is not None else \
                    dict(diff=float("nan"), lo=1.0, hi=1.0, n_deals=v["n"], differences=v["differences"])
                row["gate"] = placebo_gate(row)
                placebos[f"PLACEBO=1 swap-identity {k}"] = row
    assert all(v["gate"] == "PASS" for v in placebos.values()), placebos
    # match minus single deal, same arm
    mvt = {}
    for arm in ("slot_dr", "m2_dr"):
        if f"{arm}+abh_match" in abh and f"{arm}+abh_trk" in abh:
            mvt[arm] = {t: ci_row(paired_seed_diffs(abh[f"{arm}+abh_match"], abh[f"{arm}+abh_trk"], t)) for t in TABLES}
    # in-play beliefs at tick 239
    inplay, curve = {}, {}
    for name, runs in sorted({**abh, **{f"fv+abh_{m}": r for m, r in fv.items()}}.items()):
        inplay[name] = {}
        for t in [t for t in TABLES if all(t in r["belief"] for r in runs.values())]:
            B = [(s, x) for s, r in sorted(runs.items()) for x in r["belief"][t]]
            y = np.array([x["goal"] for _, x in B])
            seeds = np.array([s for s, _ in B])
            Q = np.array([x["Q239"] for _, x in B])
            q = np.array([x["q239"] for _, x in B])
            ph = Q[:, 0]
            m = {"abh_belief": belief_metrics(q, ph, y, seeds)}
            for i, e in enumerate(EXPERTS[1:], 1):
                m[e] = belief_metrics(Q[:, i], ph, y, seeds)
            inplay[name][t] = m
            if name.endswith("abh_match"):
                k = np.arange(len(B)) % 25
                g = bits_gain(q, ph, y)
                gt = bits_gain(Q[:, 6], ph, y)
                curve.setdefault(name, {})[t] = dict(
                    match_minus_trk_by_deal_index=[round(float((g - gt)[k == i].mean()), 4) for i in range(25)],
                    match_by_deal_index=[round(float(g[k == i].mean()), 4) for i in range(25)],
                    final_weights_mean=dict(zip(EXPERTS, np.round(np.mean(
                        [x["w"] for _, x in B][24::25], 0), 4).tolist())))
    belief_off = json.loads(Path(a.belief).read_text()) if Path(a.belief).exists() else None
    summ = dict(
        what="Figgie ABH Stage A: zero-shot swap of the ABH belief (tracker = single deal, AdaShare match = 25-deal "
             "matches) into slot_dr / m2_dr h512 Stage B policies",
        ci="per-seed paired mean of deal-by-deal differences on the same 1,000 CRN confirm deals, mean over 8 seeds "
           "with 95% t-interval (df=7), $/game",
        leakage="No expert, tracker or AdaShare prior was fitted on fb.PotMM, fa.TheHoarder, FairValue, MarketMaker or the "
                "ValueMM family (asserted). fig.AdaptiveMM, the third T_heldout opponent, IS in the training pools of the "
                "tracker, both encoders and the policies, so T_heldout is 2/3 unseen opponents.",
        pin_scope="seed 301, first 100 deals per table",
        pin=pin, placebo_gate=placebos, per_seed_distinct_check=dict(
            duplicated_profit_vectors=dup, tied_per_seed_means=ties,
            note="full per-deal profit vectors asserted distinct across seeds; ties are equal 3-decimal means"), no_learner_fairvalue=nolearn,
        levels=levels, contrasts=contrasts, reference_contrasts_vs_base_cc=refc, match_minus_single=mvt,
        belief_inplay_t239=inplay, match_curve=curve,
        belief_offline={k: belief_off[k] for k in ("scores", "adashare_select", "tracker", "tracker_placebo",
                                                   "filter_beta", "fit_seat_names", "blocks", "provenance")}
        if belief_off else None, **json.loads(a.extra))
    out = Path(a.out)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(out / "per_seed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for k, c in contrasts.items():
        print(k, {t: f"vs base {v['minus_base_cc']['diff']:+.2f}±{v['minus_base_cc']['ci95']:.2f} | vs own DR "
                     f"{v['minus_own_dr']['diff']:+.2f}±{v['minus_own_dr']['ci95']:.2f}" for t, v in c.items()})
    figure(summ, out)


def figure(s, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    nl = s.get("no_learner_fairvalue") or {}
    fig, ax = plt.subplots(1, 4 if nl else 3, figsize=(17 if nl else 13, 3.8),
                           gridspec_kw=dict(width_ratios=[1.1, 1.4, 1.1, 1.1] if nl else [1.1, 1.4, 1.1]))
    x = np.arange(len(TABLES))
    # A: belief gain (offline, PPOv2 ego, 2,000 games per table)
    sc = s["belief_offline"]["scores"]
    items = [("pool", "matched-pool enc.", "#bbbbbb"), ("dr", "DR enc.", "#6baed6"), ("flow85", "flow filter .85", "#c7e9c0"),
             ("trk", "ABH tracker (1 deal)", "#08519c"), ("match", "ABH match (25 deals)", "#e6550d")]
    wd = 0.16
    for i, (k, lab, col) in enumerate(items):
        v = [sc[t][k]["t239"] for t in TABLES]
        ax[0].bar(x + (i - 2) * wd, v, wd, label=lab, color=col)
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xticks(x, TABLES)
    ax[0].set_ylabel("bits over exact hand prior, tick 239")
    ax[0].set_title("A  Goal-suit read (offline, 2,000 games/table)", loc="left")
    ax[0].set_ylim(top=1.2)
    ax[0].legend(frameon=False, fontsize=7)
    # B: profit vs base_cc
    rows = [("slot_dr", "slot_dr", "#6baed6"), ("slot_dr+abh_trk", "slot + ABH 1-deal", "#08519c"),
            ("slot_dr+abh_match", "slot + ABH match", "#e6550d"), ("m2_dr", "m2_dr", "#bdbdbd"),
            ("m2_dr+abh_trk", "m2 + ABH 1-deal", "#525252"), ("m2_dr+abh_match", "m2 + ABH match", "#fd8d3c")]
    wd = 0.13
    for i, (k, lab, col) in enumerate(rows):
        src = s["reference_contrasts_vs_base_cc"].get(k) if k in ("slot_dr", "m2_dr") else \
            {t: v["minus_base_cc"] for t, v in s["contrasts"].get(k, {}).items()}
        if not src:
            continue
        v = [src[t]["diff"] for t in TABLES]
        e = [src[t]["ci95"] for t in TABLES]
        ax[1].bar(x + (i - 2.5) * wd, v, wd, yerr=e, capsize=2, label=lab, color=col, error_kw=dict(lw=0.8))
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_xticks(x, TABLES)
    ax[1].set_ylabel("$/game minus base_cc (95% CI, 8 seeds)")
    ax[1].set_title("B  Profit vs Yang (2026) PPO, paired 1,000 CRN deals", loc="left")
    ax[1].legend(frameon=False, fontsize=7, ncol=2)
    # C: ABH minus own DR policy
    for i, (k, lab, col) in enumerate([r for r in rows if "+abh" in r[0]]):
        c = s["contrasts"].get(k)
        if not c:
            continue
        v = [c[t]["minus_own_dr"]["diff"] for t in TABLES]
        e = [c[t]["minus_own_dr"]["ci95"] for t in TABLES]
        ax[2].bar(x + (i - 1.5) * 0.2, v, 0.2, yerr=e, capsize=2, label=lab, color=col, error_kw=dict(lw=0.8))
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xticks(x, TABLES)
    ax[2].set_ylabel("$/game minus same policy with DR belief")
    ax[2].set_title("C  Belief swap effect (paired)", loc="left")
    ax[2].legend(frameon=False, fontsize=7)
    if nl:
        tabs = [t for t in TABLES if t in nl]
        xx = np.arange(len(tabs))
        for i, (m, lab, col) in enumerate([("expert:dr", "DR enc.", "#6baed6"), ("trk", "ABH 1-deal", "#08519c"),
                                           ("match", "ABH match", "#e6550d")]):
            k = f"{m}_minus_hand"
            if all(k in nl[t] for t in tabs):
                ax[3].bar(xx + (i - 1) * 0.25, [nl[t][k]["diff"] for t in tabs], 0.25,
                          yerr=[nl[t][k]["ci95"] for t in tabs], capsize=2, label=lab, color=col, error_kw=dict(lw=0.8))
        ax[3].axhline(0, color="k", lw=0.6)
        ax[3].set_xticks(xx, tabs)
        ax[3].set_ylabel("$/game minus FairValue on hand prior")
        ax[3].set_title("D  No-learner swap: fixed FairValue trader", loc="left")
        ax[3].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_figgie_abh.pdf")
    fig.savefig(out / "fig_figgie_abh.png", dpi=200)


if __name__ == "__main__":
    main()

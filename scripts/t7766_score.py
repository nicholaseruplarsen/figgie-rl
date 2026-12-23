"""T-7766 scorer (stdlib only). Reads the synced train/, eval/ and goalblind/ JSON and writes summary.json.

  python scripts/t7766_score.py --runs RUNS --predictions results/t7766/predictions.json --out results/t7766
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import placebo_gate as G  # noqa: E402
import t7766_core as C  # noqa: E402

GATE_MARGIN = 0.02
TABLES = list(C.DEALS)
# id -> (model a, model b, table, non-inferiority margin or None for superiority)
PRIMARY = {"P1": ("gated", "slot_pool", "T_clean_rs", None), "P2": ("gated", "slot_pool", "T_eval", 4.23),
           "P3": ("gated", "slot_pool", "T_heldout", 1.36)}
SECONDARY = {f"{n}_{C.LABEL[t]}": (a, b, t, None) for n, a, b in (
    ("gate", "gated", "ungated"), ("temper", "gated_temper", "gated"), ("belief", "gated", "gated_placebo"),
    ("vs_hypernet", "gated", "m2_pool")) for t in TABLES}


def evaluator():
    """sha256 over the three files that turn eval JSON into scores."""
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in
                                   ("t7766_score.py", "t7766_core.py", "placebo_gate.py"))).hexdigest()


def problems(evals, trains, blind, seeds=C.SEEDS):
    """Why the runs may not be scored (pure). Each list holds the parsed JSON files of the wanted seeds."""
    out = []
    want = {(m, s) for m in C.MODELS for s in seeds}
    if {(e["model"], e["seed"]) for e in evals} != want or len(evals) != len(want):
        out.append("eval files are not exactly the wanted model x seed cells")
    if {(t["arm"], t["seed"]) for t in trains} != {(a, s) for a in C.ARMS for s in seeds} or len(trains) != len(C.ARMS) * len(seeds):
        out.append("train files are not exactly the wanted arm x seed cells")
    if sorted(b["seed"] for b in blind) != list(seeds):
        out.append("goalblind files are not exactly the wanted seeds")
    rows = [*evals, *trains, *blind]
    if len({r["provenance"]["commit"] for r in rows}) != 1 or any(r["provenance"]["commit"] in ("", "unknown") for r in rows):
        out.append("the runs do not share one known commit")
    if any(r["smoke"] for r in rows):
        out.append("a smoke run is among them")
    if any(e["base"] != C.EVAL_BASE for e in evals):
        out.append("an eval is not on the sealed block")
    if any(e["parity"][0] != e["parity"][1] for e in evals if e["model"] in C.COMPARATORS):
        out.append("a comparator does not reproduce its earlier profits")
    if any(t["updates"] != 1000 or not t["base_frozen"] for t in trains):
        out.append("a training run is short or its base moved")
    sha = {(t["arm"], t["seed"]): t["final_sha256"] for t in trains}
    if any(e["ckpt_sha256"] != sha.get((e["model"], e["seed"])) for e in evals if e["model"] in C.ARMS):
        out.append("an eval did not use its run's final checkpoint")
    return out


def summarise(evals, trains, blind, preds, seeds=C.SEEDS):
    """Everything reported, from parsed JSON (pure)."""
    prof = {(e["model"], e["seed"]): e["profit"] for e in evals}

    def row(a, b, t, margin):
        v = C.contrast(prof, a, b, t, seeds)
        ci = C.t_interval(v, 0.95)
        return dict(a=a, b=b, table=C.LABEL[t], mean=mean(v), sd=stdev(v), ci95=ci, ci90=C.t_interval(v, 0.90), seeds=v, margin=margin,
                    verdict=C.verdict(ci, margin) if len(seeds) == 8 else "interim", reach80=C.reach(stdev(v)))
    prim, sec = ({k: row(*v) for k, v in d.items()} for d in (PRIMARY, SECONDARY))
    checks = {C.LABEL[t]: dict(values=[p for b in blind for p in b["tables"][t]["p_placebo"]], null=0.25) for t in TABLES}
    levels = {m: {C.LABEL[t]: (lambda v: dict(mean=mean(v), ci95=C.t_interval(v, 0.95), seeds=v))(
        [mean(prof[(m, s)][t]) for s in seeds]) for t in TABLES} for m in C.MODELS}
    diag = {C.LABEL[t]: {k: mean(x for b in blind for x in b["tables"][t][k]) for k in blind[0]["tables"][t]} for t in TABLES}
    return dict(primary=prim, secondary=sec, levels=levels, placebo_gate=G.gate(checks, GATE_MARGIN, len(TABLES)),
                placebo_by_seed={b["seed"]: {C.LABEL[t]: mean(b["tables"][t]["p_placebo"]) for t in TABLES} for b in blind},
                belief=diag, forecasts=C.score_predictions(preds, {k: v["mean"] for k, v in (prim | sec).items()}),
                saturation={f"{t['arm']}_s{t['seed']}": C.saturation_summary(t["evals"], t["train"]) for t in trains})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interim", action="store_true", help="the one planned look: seeds 301-304, no verdicts, interim.json")
    a = ap.parse_args()
    seeds = C.INTERIM if a.interim else C.SEEDS
    runs, out = Path(a.runs), Path(a.out)
    got = [[json.loads(p.read_text()) for p in sorted(runs.glob(g))] for g in ("eval/*.json", "train/*/result.json", "goalblind/*.json")]
    got = [[r for r in g if r["seed"] in seeds] for g in got]
    bad = problems(*got, seeds)
    if bad:
        raise SystemExit("refusing to score: " + "; ".join(bad))
    preds = json.loads(Path(a.predictions).read_text())["predictions"]
    res = dict(study=C.STUDY, evaluator=evaluator(), commit=got[0][0]["provenance"]["commit"], seeds=list(seeds), **summarise(*got, preds, seeds))
    out.mkdir(parents=True, exist_ok=True)
    (out / ("interim.json" if a.interim else "summary.json")).write_text(json.dumps(res, indent=1))
    if not a.interim:
        (out / "score.done").write_text("done\n")
    for k, v in {**res["primary"], **res["secondary"]}.items():
        print(f"{k:20s} {v['mean']:+7.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] {v['verdict']}")
    f = res["forecasts"]
    print(f"placebo gate {res['placebo_gate']['outcome']}\nIS90 {f['mean_is90']:.2f}, relative Winkler {f['relative_winkler']:.2f}, hits {f['hit_rate']:.2f}")


if __name__ == "__main__":
    main()

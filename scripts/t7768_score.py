"""T-7768 scorer (stdlib only). Reads the synced train/, eval/ and wmcheck/ JSON and writes summary.json.

  python scripts/t7768_score.py --runs RUNS --predictions results/t7768/predictions.json --out results/t7768

Slots is scored on seeds 301-308 if blocks A and C are complete, else on 301-304. Hypernet is scored on 301-304 if block B
is complete, else left out. It refuses to run without block A."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import t7766_core as P  # noqa: E402
import t7768_core as C  # noqa: E402

FILES = ("t7768_score.py", "t7768_core.py", "t7766_core.py", "placebo_gate.py")


def evaluator():
    """sha256 over the files that turn eval JSON into scores."""
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in FILES)).hexdigest()


def pick(evals, trains, checks):
    """(seeds by family, the files that are scored). Files of an incomplete block are left out whole."""
    seeds = {f: C.seed_set({(e["model"], e["seed"]) for e in evals}, f) for f in C.FAMILY}
    fam = {m: f for f, ms in C.FAMILY.items() for m in ms}
    return seeds, *([r for r in rows if r["seed"] in seeds[fam[r[k]]]] for rows, k in ((evals, "model"), (trains, "arm"), (checks, "arm")))


def problems(seeds, evals, trains, checks):
    """Why the runs may not be scored (pure)."""
    out = []
    if not seeds["slots"]:
        out.append("block A is not complete")
    cells = {f: [(m, s) for m in ms for s in seeds[f]] for f, ms in C.FAMILY.items()}
    want = sorted(cells["slots"] + cells["hyper"])
    arms = [c for c in want if c[0] in C.ARMS]
    if sorted((e["model"], e["seed"]) for e in evals) != want:
        out.append("eval files are not exactly the wanted model x seed cells")
    for name, rows in (("train", trains), ("wmcheck", checks)):
        if sorted((t["arm"], t["seed"]) for t in rows) != arms:
            out.append(f"{name} files are not exactly the wanted arm x seed cells")
    rows = [*evals, *trains, *checks]
    if len({r["provenance"]["commit"] for r in rows}) != 1 or any(r["provenance"]["commit"] in ("", "unknown") for r in rows):
        out.append("the runs do not share one known commit")
    if any(r["smoke"] for r in rows):
        out.append("a smoke run is among them")
    if any(e["base"] != C.EVAL_BASE for e in evals):
        out.append("an eval is not on the sealed block")
    if any(e["parity"][0] != e["parity"][1] for e in evals if e["model"] in ("slot_pool", "m2_pool")):
        out.append("a comparator does not reproduce its earlier profits")
    if any(t["updates"] != C.UPDATES or len(t["train"]) != C.UPDATES for t in trains):
        out.append("a training run is short")
    sha = {(t["arm"], t["seed"]): t["final_sha256"] for t in trains}
    if any(e["ckpt_sha256"] != sha.get((C.PLANS.get(e["model"], e["model"]), e["seed"])) for e in evals if e["model"] not in ("slot_pool", "m2_pool")):
        out.append("an eval did not use its run's final checkpoint")
    return out


def curves(trains, block=25):
    """Mean training profit per block of updates, one row per run, for the learning-curve panel."""
    out = {}
    for t in trains:
        rows = [r for r in t["train"] if r["profit"] is not None]
        out[f"{t['arm']}_s{t['seed']}"] = [
            [(b + 1) * block, mean(r["profit"] for r in rows if (r["update"] - 1) // block == b)] for b in range(C.UPDATES // block)]
    return out


def summarise(seeds, evals, trains, checks, preds):
    """Everything reported, from parsed JSON (pure)."""
    prof = {(e["model"], e["seed"]): e["profit"] for e in evals}
    fam = {m: f for f, ms in C.FAMILY.items() for m in ms}

    def rows(d, margin=0.0):
        return {k: C.contrast_row(prof, *v, seeds[fam[v[0]]], margin) for k, v in d.items() if seeds[fam[v[0]]]}
    prim, sec = rows(C.PRIMARY, C.BIG_GAIN), rows(C.SECONDARY)
    levels = {}
    for m in C.MODELS:
        if seeds[fam[m]]:
            by = {C.LABEL[t]: [mean(prof[(m, s)][t]) for s in seeds[fam[m]]] for t in C.TABLES}
            levels[m] = {t: dict(mean=mean(v), ci95=P.t_interval(v, 0.95), seeds=v) for t, v in by.items()}
    man = C.manipulation(trains)
    obs = {k: v["mean"] for k, v in (prim | sec).items()}
    sat = {f"{t['arm']}_s{t['seed']}": P.saturation_summary(t["evals"], t["train"]) for t in trains}
    kl50 = {f"{t['arm']}_s{t['seed']}": [[r["update"], r["bank_kl50"]] for r in t["train"] if r.get("bank_kl50") is not None] for t in trains}
    return dict(answer=C.joint(prim["P1"]["ci95"], prim["P2"]["ci95"], man["ok"]), primary=prim, secondary=sec, levels=levels, manipulation=man,
                wm_transfer={f"{c['arm']}_s{c['seed']}": {C.LABEL[t]: v for t, v in c["tables"].items()} for c in checks},
                forecasts=P.score_predictions({k: preds[k] for k in obs}, obs), unscored_forecasts=sorted(set(preds) - set(obs)),
                saturation=sat, kl_every_50=kl50, curves=curves(trains))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    seeds, *got = pick(*([json.loads(p.read_text()) for p in sorted(runs.glob(g))] for g in ("eval/*.json", "train/*/result.json", "wmcheck/*.json")))
    bad = problems(seeds, *got)
    if bad:
        raise SystemExit("refusing to score: " + "; ".join(bad))
    preds = json.loads(Path(a.predictions).read_text())["predictions"]
    res = dict(study=C.STUDY, evaluator=evaluator(), commit=got[0][0]["provenance"]["commit"], seeds={k: list(v) for k, v in seeds.items()},
               **summarise(seeds, *got, preds))
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    (out / "score.done").write_text("done\n")
    print("answer:", res["answer"], "\nseeds:", res["seeds"])
    for k, v in {**res["primary"], **res["secondary"]}.items():
        print(f"{k:22s} {v['mean']:+7.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}] {v['verdict']}")
    f = res["forecasts"]
    print(f"IS90 {f['mean_is90']:.2f}, relative Winkler {f['relative_winkler']:.2f}, hits {f['hit_rate']:.2f} of {f['n']}")


if __name__ == "__main__":
    main()

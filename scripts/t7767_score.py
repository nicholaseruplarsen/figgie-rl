"""T-7767 scorer (stdlib only). Reads the synced train/, eval/, probe/ and horizon.json and writes one summary.

  python scripts/t7767_score.py --runs RUNS --out results/t7767            interim.json, at the horizon in horizon.json
  python scripts/t7767_score.py --runs RUNS --out results/t7767 --final    final.json, at 6000 updates
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import t7767_core as C  # noqa: E402

PREDICTIONS = HERE.parent / "results/t7767/predictions.json"


def evaluator():
    """sha256 over the files that turn run JSON into scores."""
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in
                                   ("t7767_score.py", "t7767_core.py", "t7766_core.py", "placebo_gate.py"))).hexdigest()


def load(runs, H):
    """Parsed run files, with curves cut at H."""
    train = {}
    for p in sorted(runs.glob("train/*/provenance.json")):
        rows = {}
        for line in (p.parent / "train_log.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                        # the line being written when the files were copied
            if r["update"] <= H:
                rows[r["update"]] = r
        train[p.parent.name] = dict(prov=json.loads(p.read_text()), rows=[rows[k] for k in sorted(rows)])
    evals = {(e["run"], e["update"], e["kind"], e["table"]): e for e in (json.loads(p.read_text()) for p in sorted(runs.glob("eval/*.json")))}
    probes = {m: json.loads(f.read_text()) for m in C.ARMS if (f := runs / f"probe/{m}_u{H}.json").exists()}
    return train, evals, probes


def problems(train, evals, probes, contrasts, H):
    """Why the runs may not be scored (pure)."""
    out, names = [], [f"{m}_s{s}" for m in C.ARMS for s in C.SEEDS]
    if sorted(train) != sorted(names):
        return [f"runs are {sorted(train)}"]
    provs = [t["prov"] for t in train.values()] + [e["provenance"] for e in evals.values()] + [p["provenance"] for p in probes.values()]
    if len({p.get("commit") for p in provs}) != 1 or provs[0].get("commit") in (None, "", "unknown"):
        out.append("the runs do not share one known commit")
    if any(t["prov"]["smoke"] for t in train.values()) or any(x["smoke"] for x in [*evals.values(), *probes.values()]):
        out.append("a smoke run is among them")
    for n, t in train.items():
        if [r["update"] for r in t["rows"]] != list(range(1, H + 1)):
            out.append(f"{n} has a gap in its training log")
    if sorted(probes) != sorted(C.ARMS):
        out.append("a KL probe is missing")
    ups = sorted({u for ab in contrasts for u in ab})
    for n in names:
        lo = C.eval_deals(int(n[-3:]))[0]
        for u in ups:
            for t, kind in [(t, "primary") for t in C.TABLES] + ([("T_clean_rs", "placebo")] if n.startswith("oracle") else []):
                e = evals.get((n, u, kind, t))
                if not e or e["deals"] != [lo, C.N_DEALS] or len(e["profit"]) != C.N_DEALS:
                    out.append(f"{n} u{u} {kind} {t} is missing or not on the sealed deals")
                elif kind == "primary" and e["repeat"][0] != e["repeat"][1]:
                    out.append(f"{n} u{u} {t} does not repeat")
        for u in C.points_to_curve(H):
            e = evals.get((n, u, "curve", "T_clean_rs"))
            if not e or e["deals"] != list(C.CURVE_DEALS):
                out.append(f"{n} u{u} curve is missing")
    for (n, u, _, _), e in evals.items():
        arm, s = n.rsplit("_s", 1)
        want = probes.get(arm, {}).get("runs", {}).get(s, {}).get("sha", {}).get(str(u))
        if u <= H and want and e["ckpt_sha256"] != want:
            out.append(f"{n} u{u} was evaluated on other weights than the probe read")
    if any(r["self_kl"] != 0 for p in probes.values() for r in p["runs"].values()):
        out.append("KL of a policy against itself is not 0")
    return out


def summarise(train, evals, probes, contrasts, H, preds):
    """Everything reported, from parsed JSON (pure). contrasts: [(from, to)], the first one is primary."""
    lvl = lambda n, u, t, kind="primary": mean(evals[(n, u, kind, t)]["profit"])      # noqa: E731
    gains = {}
    for a, b in contrasts:
        fam = {}
        for t in C.TABLES:
            iv, sd, df = C.pooled_intervals({m: [lvl(f"{m}_s{s}", b, t) - lvl(f"{m}_s{s}", a, t) for s in C.SEEDS] for m in C.ARMS})
            for m, r in iv.items():
                fam[f"{m}_{C.LABEL[t]}"] = dict(r, arm=m, table=C.LABEL[t], pooled_sd=sd, df=df)
        for k, (p, word) in C.confirm(fam).items():
            fam[k].update(p_holm=p, verdict=word)
        gains[f"{b}-{a}"] = fam
    a, b = contrasts[0]
    prim = gains[f"{b}-{a}"]
    runs = {}
    for n, t in train.items():
        m, s = n.rsplit("_s", 1)
        kl = {(x, y): v for x, y, v in probes[m]["runs"][s]["kl"]}
        curve = {u: e["profit"] for (r, u, k, _), e in evals.items() if r == n and k == "curve"}
        runs[n] = dict(C.run_summary(kl, t["rows"], curve, H), late_kl=probes[m]["runs"][s]["late_kl"], hosts=t["prov"]["hosts"])
    arms = {}
    for m in C.ARMS:
        rs = [runs[f"{m}_s{s}"] for s in C.SEEDS]
        sat = [r["saturated_at"] for r in rs]
        arms[m] = dict(name=C.NAMES[m], kl_last=mean(r["kl_drift"][-1][1] for r in rs), saturated_at=max(sat) if all(sat) else None,
                       cross_seed_kl=probes[m].get("cross_seed_kl"),
                       log10_kl=mean(math.log10(max(r["kl_drift"][-1][1], 1e-12)) for r in rs))
    slope = {}
    for key in ("slope3_train", "slope3_curve"):
        for i in range(len(runs[f"{C.ARMS[0]}_s{C.SEEDS[0]}"][key])):
            iv, _, _ = C.pooled_intervals({m: [runs[f"{m}_s{s}"][key][i][1] for s in C.SEEDS] for m in C.ARMS})
            u = runs[f"{C.ARMS[0]}_s{C.SEEDS[0]}"][key][i][0]
            for m, r in iv.items():
                slope.setdefault(key, {}).setdefault(m, []).append([u, r["mean"], *r["ci"]])
    kls = {m: dict(observed=arms[m]["log10_kl"], hit=p["lo"] <= arms[m]["log10_kl"] <= p["hi"],
                   is90=C.interval_score(p["lo"], p["hi"], arms[m]["log10_kl"])) for m, p in preds["log10_kl"].items()} if a == C.START else None
    plac = [dict(seed=s, update=u, oracle=lvl(f"oracle_s{s}", u, "T_clean_rs"), placebo=lvl(f"oracle_s{s}", u, "T_clean_rs", "placebo"))
            for s in C.SEEDS for u in sorted({x for ab in contrasts for x in ab})]
    return dict(horizon=H, primary_contrast=[a, b], primary=prim, gains=gains, arms=arms, runs=runs, slope3=slope, oracle_placebo=plac,
                placebo_ok=all(p["oracle"] > p["placebo"] for p in plac),
                levels={u: {f"{m}_{C.LABEL[t]}": [lvl(f"{m}_s{s}", u, t) for s in C.SEEDS] for m in C.ARMS for t in C.TABLES}
                        for u in sorted({x for ab in contrasts for x in ab})},
                forecasts=C.score_predictions({k: C.scale_forecast(p, a, b) for k, p in preds["gain"].items()}, {k: v["mean"] for k, v in prim.items()}),
                kl_forecasts=kls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--predictions", default=str(PREDICTIONS))
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    H = C.UPDATES if a.final else json.loads((runs / "horizon.json").read_text())["horizon"]
    contrasts = [(C.INTERIM_MAX, H), (C.START, H)] if a.final else [(C.START, H)]
    train, evals, probes = load(runs, H)
    bad = problems(train, evals, probes, contrasts, H)
    if bad:
        raise SystemExit("refusing to score: " + "; ".join(bad[:12]))
    res = dict(study=C.STUDY, evaluator=evaluator(), commit=next(iter(train.values()))["prov"]["commit"],
               **summarise(train, evals, probes, contrasts, H, json.loads(Path(a.predictions).read_text())))
    out.mkdir(parents=True, exist_ok=True)
    stem = "final" if a.final else "interim"
    (out / f"{stem}.json").write_text(json.dumps(res))
    (out / f"{stem}.done").write_text("done\n")
    for k, v in res["primary"].items():
        print(f"{k:22s} {v['mean']:+7.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] {v['verdict']}")
    for m, v in res["arms"].items():
        print(f"{m:10s} KL {v['kl_last']:.4f} saturated at {v['saturated_at']}")
    f = res["forecasts"]
    print(f"oracle placebo ok {res['placebo_ok']}\nIS90 {f['mean_is90']:.2f}, relative Winkler {f['relative_winkler']:.2f}, hits {f['hit_rate']:.2f}")


if __name__ == "__main__":
    main()

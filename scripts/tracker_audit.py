"""Read-only audit (T-7568): imperative shell around tracker_hygiene's pure core. Writes JSON, changes nothing.

    python scripts/tracker_audit.py --db ~/tracker-data/tracker.db \
        --placebo-evals runs/causal_placebo/out/evals --cue-run ~/scratch/2026-11-22/cue_recall_run \
        --out results/audit_t7568
"""
import argparse
import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracker_hygiene import commits_matching_hashes, find_sibling_duplicates, score_predictions, width_check  # noqa

ROOT = Path(__file__).resolve().parents[1]
# T-5894 seal (results/t5894/CONFIRM_DESIGN.md rev 2), outcome (CONFIRM_RESULT.md), pilot 95% half-widths (2 seeds).
T5894 = [  # id, lo, hi, observed, pilot half-width
    ("P1", 4, 20, 9.93, 31.6), ("P2", 3, 17, 8.75, 15.7), ("P3", -4, 12, 8.26, 45.1),
    ("P4", 8, 26, 18.19, 13.5), ("P5", -4, 6, 2.81, 15.7), ("P6", 65, 93, 77.46, 27.2),
    ("P7", -5, 5, 0.80, 6.6), ("P8", 5, 22, 16.52, 10.0),
]
T5894_CONFIRM_HALF = {"P1": 2.35, "P2": 2.83, "P3": 2.09, "P4": 2.55, "P5": 2.75, "P6": 5.40, "P7": 1.29, "P8": 6.04}


def tracker_runs(db, experiment, prefix):
    c = sqlite3.connect(f"file:{Path(db).expanduser()}?mode=ro", uri=True)
    rows = c.execute(
        "select r.id, t.value, m.key, m.value from runs r join metrics m on m.run = r.id "
        "left join tags t on t.run = r.id and t.key = 'rs.name' "
        "join experiments e on e.id = r.experiment_id where e.name = ? and m.key like ?",
        (experiment, prefix + "%")).fetchall()
    runs = {}
    for rid, name, k, v in rows:
        runs.setdefault(f"{rid[:8]} {name}", {})[k] = v
    return runs


def per_run_placebo(evals_dir):
    out = {}
    for f in sorted(Path(evals_dir).glob("*.json")):
        d = json.loads(f.read_text())
        out[f.stem] = {"placebo_run/profit": d["profit"], "placebo_run/ci95": d["ci95"],
                       "placebo_run/games": d["games"]}
    return out


def cue_commit(run_dir):
    run_dir = Path(run_dir)
    hashes = json.loads((run_dir / "artifacts/code_hashes.json").read_text())
    summ = json.loads((run_dir / "artifacts/summary.json").read_text())
    stamped = datetime.strptime(summ["_provenance"]["stamped"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout  # noqa
    cands = git("rev-list", "--all").split()
    files = [f for f in hashes if not f.startswith("_")]

    def blob_sha(c, f):
        p = subprocess.run(["git", "-C", str(ROOT), "show", f"{c}:{f}"], capture_output=True)
        return hashlib.sha256(p.stdout).hexdigest() if p.returncode == 0 else None

    key = "scripts/cue_recall.py"
    cands = [c for c in cands if blob_sha(c, key) == hashes[key]]
    trees = {c: {f: blob_sha(c, f) for f in files} for c in cands}
    times = {c: float(git("log", "-1", "--format=%ct", c).strip()) for c in cands}
    r = commits_matching_hashes(hashes, trees, times, stamped)
    r["run_stamped"] = summ["_provenance"]["stamped"]
    r["code_hashes_sha256"] = hashlib.sha256((run_dir / "artifacts/code_hashes.json").read_bytes()).hexdigest()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="~/tracker-data/tracker.db")
    ap.add_argument("--placebo-evals")
    ap.add_argument("--cue-run")
    ap.add_argument("--out", default=str(ROOT / "results/audit_t7568"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    copied = tracker_runs(a.db, "tsinghua/figgie/causal", "placebo_eval/")
    dup = find_sibling_duplicates(copied, prefix="placebo_eval/")
    res = {"tracker_placebo_eval_duplicates": dup}
    if a.placebo_evals:
        per = per_run_placebo(a.placebo_evals)
        res["per_run_placebo"] = per
        res["per_run_duplicates"] = find_sibling_duplicates(per, prefix="placebo_run/profit", documented_ties={
            frozenset({"b_s1", "none_s3"}): "rounding tie: means 9.5369 vs 9.5444 over different per-game outcomes"})

    preds = [dict(id=i, lo=lo, hi=hi) for i, lo, hi, _, _ in T5894]
    sc = score_predictions(preds, {i: y for i, _, _, y, _ in T5894})
    for r, (_, lo, hi, _, ph) in zip(sc["rows"], T5894):
        r["width_check"] = width_check(lo, hi, 2 * ph)
        r["width_over_confirm_ci"] = round((hi - lo) / (2 * T5894_CONFIRM_HALF[r["id"]]), 2)
    res["t5894_scores"] = sc
    if a.cue_run:
        res["cue_recall_commit"] = cue_commit(a.cue_run)
    (out / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: (v if k != "per_run_placebo" else len(v)) for k, v in res.items()}, indent=1,
                     default=str)[:6000])


if __name__ == "__main__":
    main()

"""T-7799 scorer (stdlib only): score once, after all 48 eval files exist.

  python scripts/fcp_score.py --evals OUT --out results/t7799
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcp_core as C  # noqa: E402


def problems(evals):
    """Why the files may not be scored (pure)."""
    want = {(a, c, s) for a in C.ARMS for c in C.CONDS for s in C.SEEDS}
    out = []
    if len(evals) != len(want) or {(e["arm"], e["cond"], e["seed"]) for e in evals} != want:
        out.append("eval files are not exactly the 48 wanted cells")
    if any(e["smoke"] or e["base"] != C.EVAL_BASE or e["parity"][0] != e["parity"][1] for e in evals):
        out.append("a smoke, off-block or parity-failing file is among them")
    if any(len(e["profit"][t]) != C.DEALS[t] for e in evals for t in C.TABLES):
        out.append("a table has the wrong number of deals")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true", help="shape check on smoke evals: repeats them over all cells")
    a = ap.parse_args()
    evals = [json.loads(f.read_text()) for f in sorted(Path(a.evals).glob("*.json"))]
    if a.smoke:
        assert evals and all(e["smoke"] for e in evals), "--smoke takes smoke evals only"
        profit = {(arm, c, s): evals[i % len(evals)]["profit"] for i, (c, arm, s) in enumerate(C.cells())}
    else:
        bad = problems(evals)
        if bad:
            raise SystemExit("refusing to score: " + "; ".join(bad))
        profit = {(e["arm"], e["cond"], e["seed"]): e["profit"] for e in evals}
    res = C.score(profit)
    res["smoke"] = a.smoke
    res["evaluator"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    out = Path(a.out)
    res["forecasts"] = C.forecast_scores(res["contrasts"], json.loads((out / "predictions.json").read_text()))
    res["ckpt_sha256"] = {f"{e['cond']}|{e['arm']}|{e['seed']}": e["ckpt_sha256"] for e in evals}
    (out / "score.json").write_text(json.dumps(res, indent=1))
    for k, v in res["contrasts"].items():
        print(f"{k:40s} {v['mean']:+7.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")


if __name__ == "__main__":
    main()

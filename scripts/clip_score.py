"""Score the sealed contrasts once, after all 36 evaluations exist. Refuses to overwrite.

  python scripts/clip_score.py --runs DIR [DIR ...] --out results/clip_x_arch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clip_core as C  # noqa: E402


def load(dirs):
    """Read and check every evaluation JSON: full size, sealed deals, one commit, no run twice."""
    profit, hw, commits = {}, {}, set()
    for d in dirs:
        for f in sorted(Path(d).glob("eval/*.json")):
            r = json.loads(f.read_text())
            key = (r["arch"], r["clip"], r["seed"])
            deals = C.eval_deals(r["seed"])
            if r["smoke"] or r["deals"] != [deals[0], deals[-1]] or any(len(r["profit"][t]) != len(deals) for t in C.TABLES):
                raise SystemExit(f"{f}: not a full evaluation on the sealed deals")
            if key in profit:
                raise SystemExit(f"{f}: {key} evaluated twice")
            tr = json.loads((Path(d) / "train" / f.stem / "result.json").read_text())
            if (tr["final_sha256"] != r["ckpt_sha256"] or tr["smoke"] or tr["updates"] != C.UPDATES
                    or tr["clip"] != r["clip"] or len(tr["train"]) != C.UPDATES):
                raise SystemExit(f"{f}: training record does not match")
            profit[key], hw[f.stem] = r["profit"], {**tr["hardware"], **r["hardware"]}
            commits.add(r["provenance"]["commit"])
    if len(commits) != 1:
        raise SystemExit(f"evaluations from {len(commits)} commits: {commits}")
    return profit, hw, commits.pop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / "summary.json"
    if out.exists():
        raise SystemExit(f"already scored: {out}")
    profit, hw, commit = load(a.runs)
    res = dict(commit=commit, deals_per_seed=C.EVAL_DEALS, **C.score(profit), hardware=hw)
    res["evaluator"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    res["primary"] = {r["label"]: r["mean"] for r in res["pooled"]}      # the platform binding reads primary.Matched
    out.write_text(json.dumps(res, indent=1) + "\n")
    (Path(a.out) / "scored.done").write_text("scored\n")
    for r in res["pooled"] + res["cells"]:
        print(f"{r.get('arch','pooled'):10s} {r['label']:8s} {r['mean']:+7.2f} ±{r['half']:5.2f}  p_holm {r['p_holm']:.3f}  {r['verdict']}")


if __name__ == "__main__":
    main()

"""Score T-7833: python scripts/t7833_score.py OUT [OUT2 ...] > results/t7833/summary.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import t7833_core as C  # noqa: E402

profit, commits = {}, set()
for out in sys.argv[1:]:
    for f in Path(out).glob("eval/*.json"):
        d = json.loads(f.read_text())
        if d["smoke"]:
            raise SystemExit(f"refusing to score a smoke eval: {f}")
        profit[d["name"], d["seed"]] = d["profit"]
        commits.add(d["provenance"]["commit"])
if len(commits) != 1:
    raise SystemExit(f"refusing to score: evals from {len(commits)} commits")
for s in C.C_SEEDS:
    f = ROOT / f"results/clip_x_arch/eval/{C.BASELINE}_s{s}.json"
    profit[C.BASELINE, s] = json.loads(f.read_text())["profit"]
print(json.dumps(dict(commit=commits.pop(), **C.score(profit)), indent=1))

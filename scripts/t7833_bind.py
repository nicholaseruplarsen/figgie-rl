"""T-7833 primary number for the platform registration: arm - baseline on Unseen, paired seeds.

python scripts/t7833_bind.py [--smoke --arm sp_league] RESULT.json OUT [OUT2 ...]   (writes RESULT.json and RESULT.done)
--smoke only proves the format: smoke evals use other deals than the baseline, so its number means nothing.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import t7833_core as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--arm", default="sp")
ap.add_argument("result", type=Path)
ap.add_argument("out", nargs="+", type=Path)
a = ap.parse_args()

evals = {d["seed"]: d for out in a.out for f in out.glob(f"eval/{a.arm}_s*.json") for d in [json.loads(f.read_text())]}
seeds = sorted(evals)
if not seeds or (not a.smoke and seeds != list(C.SP_SEEDS)):
    raise SystemExit(f"refusing: seeds {seeds}")
if any(d["smoke"] != a.smoke for d in evals.values()) or len({d["provenance"]["commit"] for d in evals.values()}) != 1:
    raise SystemExit("refusing: smoke flag or commit differs between evals")
diffs = [C.mean(evals[s]["profit"]["T_heldout"])
         - C.mean(json.loads((ROOT / f"results/clip_x_arch/eval/{C.BASELINE}_s{s - 100}.json").read_text())["profit"]["T_heldout"])
         for s in seeds]
test = {} if len(diffs) < 2 else C.t_interval(diffs)
a.result.write_text(json.dumps(dict(commit=evals[seeds[0]]["provenance"]["commit"], diff=C.mean(diffs),
                                    half=test.get("half"), p=test.get("p"), arm=a.arm, seeds=seeds, smoke=a.smoke)))
a.result.with_suffix(".done").write_text("done\n")

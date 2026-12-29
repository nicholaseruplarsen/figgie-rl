"""Pin: ABH featurizer in expert:dr mode, through figgie_abh_eval's worker, must reproduce the saved Stage B profits of
slot_dr / m2_dr (result.json, written by neon_e2b_train_eval on the same host) deal by deal. Prints the difference count.

  python scripts/figgie_abh_pin.py --bundle out/belief/bundle.pt --stageB stageB --deals 100 --workers 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import figgie_abh_eval as E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--stageB", required=True)
    ap.add_argument("--deals", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="out/pin.json")
    ap.add_argument("--fv", action="store_true")
    ap.add_argument("--skip-dr", action="store_true")
    a = ap.parse_args()
    bundle = str(Path(a.bundle).resolve())
    rep = {}
    for run in () if a.skip_dr else ("slot_dr_h512_s301", "m2_dr_h512_s301"):
        d = Path(a.stageB) / run
        ref = json.loads((d / "result.json").read_text())
        seed = ref["seed"]
        deals = E.eval_deals(seed, a.deals)
        assert deals[0] == ref["deals"][0]
        for t in E.TABLES:
            got = [r["profit"] for r in E.eval_table(str(d / "final.pt"), f"abh_slot:{bundle}|expert:dr", "expert:dr",
                                                     t, deals, a.workers, 1.0, None)]
            want = ref["profit"][t][:a.deals]
            ndiff = sum(abs(x - y) > 1e-9 for x, y in zip(got, want))
            rep[f"{run}|{t}"] = dict(n=len(got), differences=ndiff)
            print(run, t, "deals", len(got), "differences", ndiff, flush=True)
    # no-learner pin: BeliefFairValue fed its own hand prior must replay the plain FairValue trader exactly
    if a.fv:
        deals = E.eval_deals(301, a.deals)
        for t in E.TABLES:
            ref = [r["profit"] for r in E.eval_table("FairValue", "", "expert:hand", t, deals, a.workers, 1.0, None)]
            got = [r["profit"] for r in E.eval_table("fv", f"abh_slot:{bundle}|expert:hand", "expert:hand", t, deals,
                                                     a.workers, 1.0, None)]
            ndiff = sum(abs(x - y) > 1e-9 for x, y in zip(got, ref))
            rep[f"fv_hand_vs_FairValue_s301|{t}"] = dict(n=len(got), differences=ndiff)
            print("fv expert:hand vs FairValue", t, "deals", len(got), "differences", ndiff, flush=True)
    rep["total_differences"] = sum(v["differences"] for v in rep.values() if isinstance(v, dict))
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print("TOTAL differences", rep["total_differences"])


if __name__ == "__main__":
    main()

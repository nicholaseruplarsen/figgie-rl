"""Evaluate the 48 T-7799 checkpoints on the sealed block. Runs on a compute box, never wsl2.

  python scripts/fcp_eval.py --runs RUNS --out OUT --procs 8

RUNS holds {matched,dr,fcp}/{slot_dr,m2_dr}_h512_s{301..308}/{final.pt,result.json}. A checkpoint is evaluated only
when its recipe matches and its first 50 stored T_clean_rs profits reproduce under this code. No profit is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import fcp_core as C  # noqa: E402


def main():
    import torch

    import neon_e2b_train_eval as N
    from provenance import provenance
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--shard", default="0/1", help="i/n: this process's share of the 48 checkpoints")
    ap.add_argument("--smoke", action="store_true", help="parity, then 4 development deals per table")
    ap.add_argument("--ready", action="store_true", help="skip checkpoints whose training has not finished yet")
    ap.add_argument("--reverse", action="store_true", help="take this shard's checkpoints from the end")
    a = ap.parse_args()
    runs, out = Path(a.runs).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    ref, refused = str(ROOT / "checkpoints/ppo_v2.pt"), 0
    for cond, arm, seed in C.cells(a.shard)[::-1 if a.reverse else 1]:
        name = f"{cond}_{arm}_s{seed}"
        d, f = runs / cond / f"{arm}_h512_s{seed}", out / f"{name}.json"
        if f.exists() or ((a.smoke or a.ready) and not (d / "result.json").exists()):
            continue
        try:
            res = json.loads((d / "result.json").read_text())
            ck = torch.load(d / "final.pt", map_location="cpu", weights_only=False)
            bad = [] if a.smoke else C.recipe_problems(res, arm, cond, seed)
            if (ck.get("arm"), ck.get("seed")) != (arm, seed):
                bad.append("checkpoint stamp differs from its folder")
            lo = res["deals"][0]
            n = min(50, len(res["profit"]["T_clean_rs"]))
            again = N.eval_ckpt_on_table(str(d / "final.pt"), "T_clean_rs", ref, list(range(lo, lo + n)), a.procs)
            parity = int(sum(x == y for x, y in zip(again.tolist(), res["profit"]["T_clean_rs"])))
            if parity != n:
                bad.append(f"parity {parity}/{n}")
            if bad:
                refused += 1
                print(f"REFUSED {name}: {'; '.join(bad)}", flush=True)
                continue
            prof = {t: N.eval_ckpt_on_table(str(d / "final.pt"), t, ref,
                                            list(range(500_000, 500_004)) if a.smoke else list(C.deals(seed, t)),
                                            a.procs).tolist() for t in C.TABLES}
            f.write_text(json.dumps(dict(
                arm=arm, cond=cond, seed=seed, smoke=a.smoke, base=C.EVAL_BASE, parity=[parity, n], profit=prof,
                train=res["provenance"], p_sp=res["p_sp"], heur_pool=res["heur_pool"],
                ckpt_sha256=hashlib.sha256((d / "final.pt").read_bytes()).hexdigest(),
                eval_torch=torch.__version__, eval_provenance=provenance())))
            print(f"wrote {name} (parity {parity}/{n})", flush=True)
        except Exception as e:  # one broken cell must not stop the rest of the shard
            refused += 1
            print(f"FAILED {name}: {e!r}", flush=True)
    raise SystemExit(1 if refused else 0)


if __name__ == "__main__":
    main()

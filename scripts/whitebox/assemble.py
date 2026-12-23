"""Merge the per-analysis metric files into results/t5894/whitebox/whitebox_metrics.json.

  ~/.venvs/figgie-cpu/bin/python3 scripts/whitebox/assemble.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_core as W  # noqa: E402

PARTS = {"decompose": "metrics_decompose.json", "ablate": "metrics_ablate.json", "distill": "metrics_distill.json",
         "repro_check": "repro_check.json"}


def trace_summary(t: dict) -> dict:
    keep = ("profit", "goal_name", "sizes", "final_hand", "seats", "ego", "ego_trades")
    return dict(deal=t["deal"], candidates=t["candidates"][:5],
                **{k: {f: t[k][f] for f in keep if f in t[k]} for k in ("m2", "slot_pool", "mean_hyp_w", "oracle")})


def main():
    out = {"code_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         cwd=W.ROOT).stdout.strip(),
           "sealed_commit": "8f4acea", "gameplay_env": "torch 2.6.0 CPU (~/.venvs/iig-cpu), bit-exact with sealed runs",
           "eval_deals": "600000 + 10000*(seed % 100) + i (sealed confirm block, first n)",
           "fit_deals": "900000 + 10000*(seed % 100) + i (disjoint from eval)",
           "scope": {
               "run": "lean Option 1 (Jarvis go-ahead via Geoff, 2026-12-05): one process at a time on wsl2, systemd scope "
                      "MemoryMax=2500M, MemorySwapMax=0, nice 19, 1 thread",
               "live_ablations": "h512 seeds 301/303/305/307, 200 paired sealed deals per seed and condition; T_clean_rs: "
                                 "mean_hyp_w, no_hyp_w, mean_hyp_c, mean_hyper, mgraft:plain, mgraft:sym; T_eval and "
                                 "T_heldout: mean_hyp_w, no_hyp_w. Across-seed CI: t, df = 3, on per-seed paired means",
               "deferred": "rank/slot/neuron ladder, no_hyp_c, no_hyper, h128 live ablations, T_eval graft (2 of 4 "
                           "seeds ran before Compute asked to stop wsl2 runs; discarded)",
               "offline": "decompose: 5 runs (h512 x4 + h128 s307), 20000 sampled states from 300 fit deals each; "
                          "distill: 4 h512 seeds, train/val on fit deals i<225, test 12000 states from i>=225"}}
    for k, f in PARTS.items():
        p = W.OUT / f
        out[k] = json.loads(p.read_text()) if p.exists() else None
    tp = W.OUT / "trace.json"
    out["trace"] = trace_summary(json.loads(tp.read_text())) if tp.exists() else None
    (W.OUT / "whitebox_metrics.json").write_text(json.dumps(out, indent=1))
    print("wrote", W.OUT / "whitebox_metrics.json", {k: v is not None for k, v in out.items()})


if __name__ == "__main__":
    main()

"""Exploratory 200-deal magnitude pilot for Neon-E1 (disjoint seeds 190_000..190_199).

Measures anchor $/game gains at (I=0, t=0), (I=1.0, t=0), (I=2.0, t=0), (I=2.0, t=120)
for Bayesian, AdaptiveMM, and zero-shot PPOv2 on T_eval and T_heldout BEFORE sealing
confirmatory 5/50/95% quantile predictions on 200k-223k (Feynman review #1).

Never used to resolve any sealed prediction (tagged exploratory=True).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from figgie.rl.neon_belief import NoisyChannelProvider, play_one_crn  # noqa: E402

POINTS = [
    ("base_I0", 0.0, 0),
    ("mid_I1_t0", 1.0, 0),
    ("oracle_I2_t0", 2.0, 0),
    ("oracle_I2_t120", 2.0, 120),
]
ACTORS = ["Bayesian", "AdaptiveMM", "PPOv2"]
PILOT_TABLES = ["T_eval", "T_heldout"]


def _worker(job):
    actor, table, mi, trev, deal_seed, ckpt = job
    return play_one_crn(
        actor,
        lambda d, s: NoisyChannelProvider(mi, trev, d, s),
        table,
        deal_seed,
        ppo_ckpt=ckpt,
    )


def boot_ci90(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return [round(float(np.quantile(m, 0.05)), 2), round(float(np.quantile(m, 0.95)), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=190_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/ppo_v2.pt"))
    ap.add_argument("--out", default=str(ROOT / "runs/neon_pilot"))
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    deals = list(range(a.seed_offset, a.seed_offset + a.games))

    # Optional rsrun logging
    rs = None
    if os.environ.get("FIGGIE_RSRUN") == "1":
        sys.path.insert(0, "/home/nicholas/trackinizer-platform/packages/rsrun")
        try:
            import rsrun

            rs = rsrun.init(
                "tsinghua/figgie-neon/voi-law",
                os.environ.get("FIGGIE_RUN_NAME", "neon-e1-pilot-200deals"),
                config=dict(
                    games=a.games,
                    seed_offset=a.seed_offset,
                    exploratory=True,
                    tables=",".join(PILOT_TABLES),
                    actors=",".join(ACTORS),
                ),
                seed=a.seed_offset,
                out=out_dir / "rsrun",
                repo=str(ROOT),
                tags={"rs.title": "Neon-E1 exploratory 200-deal VoI magnitude pilot (seeds 190k)"},
                links={"post": os.environ.get("FIGGIE_KB_POST", "tsinghua/figgie-neon/e1-voi-and-chasm")},
            )
        except Exception as e:
            print(f"[pilot] rsrun unavailable: {e}", file=sys.stderr, flush=True)

    results: dict[str, dict] = {}
    with Pool(a.workers) as pool:
        for table in PILOT_TABLES:
            results[table] = {}
            for actor in ACTORS:
                per_pt: dict[str, np.ndarray] = {}
                for label, mi, trev in POINTS:
                    jobs = [(actor, table, mi, trev, d, a.ckpt) for d in deals]
                    rows = pool.map(_worker, jobs)
                    per_pt[label] = np.array([r["profit"] for r in rows], dtype=np.float64)
                base = per_pt["base_I0"]
                summary = {
                    "base_profit": round(float(base.mean()), 2),
                    "base_ci90": boot_ci90(base),
                }
                for step_i, (label, mi, trev) in enumerate(POINTS):
                    diff = per_pt[label] - base
                    summary[label] = dict(
                        mi=mi,
                        t_rev=trev,
                        profit=round(float(per_pt[label].mean()), 2),
                        gain=round(float(diff.mean()), 2),
                        gain_ci90=boot_ci90(diff),
                    )
                    if rs is not None and trev == 0:
                        rs.log(
                            {f"eval/{table}_{actor}_gain": round(float(diff.mean()), 3)},
                            step=int(round(mi * 100)),
                        )
                results[table][actor] = summary
                print(
                    f"{table:10s} {actor:10s} base={summary['base_profit']:+6.2f} | "
                    f"I1={summary['mid_I1_t0']['gain']:+6.2f} {summary['mid_I1_t0']['gain_ci90']} | "
                    f"I2t0={summary['oracle_I2_t0']['gain']:+6.2f} {summary['oracle_I2_t0']['gain_ci90']} | "
                    f"I2t120={summary['oracle_I2_t120']['gain']:+6.2f} {summary['oracle_I2_t120']['gain_ci90']}",
                    flush=True,
                )

    from provenance import provenance

    out = dict(
        exploratory=True,
        games=a.games,
        seed_offset=a.seed_offset,
        seconds=round(time.time() - t0, 1),
        results=results,
        _provenance=provenance(script="scripts/neon_voi_pilot.py"),
    )
    summary_path = out_dir / "pilot_summary.json"
    summary_path.write_text(json.dumps(out, indent=2))
    if rs is not None:
        rs.artifact(summary_path)
        rs.finish(summary={"exploratory": True, "t_eval_ppo_oracle_gain": results["T_eval"]["PPOv2"]["oracle_I2_t0"]["gain"]})
    print(f"Wrote {summary_path} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()

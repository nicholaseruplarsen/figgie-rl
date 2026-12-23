"""Thin imperative shell for T-7607 (Figgie PPO clip study).

Prints and asserts every sealed E1 setting + reserved deal block before launch.
All runs are resumable and bounded to <= 2 concurrent runs (6 CPU threads <= 8 cap).

Usage:
    python scripts/t7607_run.py smoke --out out/t7607_smoke
    python scripts/t7607_run.py run --block A1 --out out/t7607 --workers 2
    python scripts/t7607_run.py run-d --sweeps all --out out/t7607
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import deal_blocks  # noqa: E402
import t7607_core as core  # noqa: E402

BC_PATH = ROOT / "checkpoints" / "bc_none.pt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deal_rows() -> list[dict[str, Any]]:
    return deal_blocks.parse((ROOT / "docs" / "TEST_BLOCKS.md").read_text())


def assert_sealed(spec: dict[str, Any], deal_rows: list[dict[str, Any]], *, smoke: bool = False) -> None:
    if not BC_PATH.exists():
        raise SystemExit(f"FATAL: missing init checkpoint {BC_PATH}")
    actual_sha = sha256_file(BC_PATH)
    cfg = dict(spec, bc_sha256=actual_sha)
    print(json.dumps(dict(sealed_manifest=cfg), sort_keys=True), flush=True)
    errs = core.verify_sealed_manifest(cfg, deal_rows, study=core.STUDY_ID, smoke=smoke)
    if errs:
        raise SystemExit("FATAL: sealed manifest assertion failed:\n  " + "\n  ".join(errs))


def build_train_cmd(spec: dict[str, Any], run_dir: Path) -> list[str]:
    cmd = [
        sys.executable, "-m", "figgie.rl.train", "ppo",
        "--arch", str(spec["arch"]),
        "--flow",
        "--window", str(spec["window"]),
        "--seed", str(spec["seed"]),
        "--device", "cpu",
        "--init", str(BC_PATH),
        "--updates", str(spec["updates"]),
        "--envs", str(spec["envs"]),
        "--steps", str(spec["steps"]),
        "--chunk", str(spec["chunk"]),
        "--accum", str(spec["accum"]),
        "--epochs", str(spec["epochs"]),
        "--gamma", str(spec["gamma"]),
        "--p-sp", str(spec["p_sp"]),
        "--beta", str(spec["beta"]),
        "--lift-alpha", str(spec["lift_alpha"]),
        "--warmup", str(spec["warmup"]),
        "--snap-every", str(spec["snap_every"]),
        "--opt", str(spec["opt"]),
        "--adam-beta1", f"{spec['adam_beta1']:.6g}",
        "--lr", f"{spec['lr']:.8g}",
        "--clip", f"{spec['clip']:.8g}",
        "--ent", f"{spec['ent']:.8g}",
        "--lam", f"{spec['lam']:.8g}",
        "--vf", f"{spec['vf']:.8g}",
        "--max-grad-norm", f"{spec['max_grad_norm']:.8g}",
        "--procs", str(spec["procs"]),
        "--threads", str(spec["threads"]),
        "--mp-start", str(spec["mp_start"]),
        "--out", str(run_dir),
    ]
    if spec.get("log_post_update"):
        cmd.append("--log-post-update")
    if spec.get("save_at"):
        cmd += ["--save-at", str(spec["save_at"])]
    return cmd


def build_eval_cmd(ckpt: Path, games: int, game_offset: int, out_json: Path) -> list[str]:
    return [
        sys.executable, str(ROOT / "scripts" / "pilot_eval.py"),
        "--ckpt", str(ckpt),
        "--games", str(games),
        "--game-offset", str(game_offset),
        "--out", str(out_json),
    ]


def is_run_complete(spec: dict[str, Any], run_dir: Path) -> bool:
    if not (run_dir / "final.pt").exists() or not (run_dir / "eval.json").exists():
        return False
    if spec.get("save_at"):
        for u in [x.strip() for x in str(spec["save_at"]).split(",") if x.strip()]:
            if not (run_dir / f"ckpt_u{u}.pt").exists() or not (run_dir / f"eval_u{u}.json").exists():
                return False
    return True


def execute_run(spec: dict[str, Any], out_root: Path, deal_rows: list[dict[str, Any]], *, smoke: bool = False) -> dict[str, Any]:
    run_dir = out_root / spec["block"] / spec["run_id"]
    if is_run_complete(spec, run_dir):
        ev = json.loads((run_dir / "eval.json").read_text())
        return dict(run_id=spec["run_id"], status="skipped", profit=ev["profit"])

    assert_sealed(spec, deal_rows, smoke=smoke)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True))

    t0 = time.time()
    if not (run_dir / "final.pt").exists():
        tcmd = build_train_cmd(spec, run_dir)
        with open(run_dir / "train.stdout.log", "w") as lf:
            subprocess.run(tcmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True)

    # Evaluate final.pt
    if not (run_dir / "eval.json").exists():
        ecmd = build_eval_cmd(run_dir / "final.pt", int(spec["games"]), int(spec["game_offset"]), run_dir / "eval.json")
        with open(run_dir / "eval.stdout.log", "w") as lf:
            subprocess.run(ecmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True)

    # Evaluate any mid-run checkpoints (e.g. ckpt_u500.pt for Part B)
    if spec.get("save_at"):
        for u in [x.strip() for x in str(spec["save_at"]).split(",") if x.strip()]:
            eout = run_dir / f"eval_u{u}.json"
            if not eout.exists():
                ecmd = build_eval_cmd(run_dir / f"ckpt_u{u}.pt", int(spec["games"]), int(spec["game_offset"]), eout)
                with open(run_dir / f"eval_u{u}.stdout.log", "w") as lf:
                    subprocess.run(ecmd, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True)

    ev = json.loads((run_dir / "eval.json").read_text())
    return dict(run_id=spec["run_id"], status="done", wall_s=round(time.time() - t0, 1), profit=ev["profit"])


def run_block(specs: list[dict[str, Any]], out_root: Path, workers: int, *, smoke: bool = False) -> None:
    if workers < 1 or workers > 2:
        raise SystemExit(f"FATAL: --workers must be 1 or 2 (tsinghua-gpu <= 8 thread cap), got {workers}")
    deal_rows = load_deal_rows()
    # Validate all specs upfront before starting any work
    for sp in specs:
        assert_sealed(sp, deal_rows, smoke=smoke)
    print(f"T-7607: running {len(specs)} runs with workers={workers} into {out_root}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(execute_run, sp, out_root, deal_rows, smoke=smoke): sp["run_id"] for sp in specs}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            done += 1
            print(f"[{done}/{len(specs)}] {json.dumps(res)}", flush=True)


def run_part_d_sweep(sweep: dict[str, Any], out_root: Path, deal_rows: list[dict[str, Any]]) -> dict[str, Any]:
    sweep_dir = out_root / "D" / sweep["sweep_id"]
    sweep_dir.mkdir(parents=True, exist_ok=True)
    trials_path = sweep_dir / "trials.jsonl"

    # Replay completed trials for resumability
    done_by_id: dict[int, dict[str, Any]] = {}
    if trials_path.exists():
        for line in trials_path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") == "tell":
                done_by_id[int(r["id"])] = r

    tuner = core.make_tuner(sweep["tuner"], seed=int(sweep["tuner_seed"]), costs=[float(sweep["cost_steps"])])
    n_trials = int(sweep["n_trials"])
    batch = int(sweep["batch"])

    while len(tuner.trials) < n_trials:
        k = min(batch, n_trials - len(tuner.trials))
        proposed = tuner.ask(k)
        to_run = []
        for t in proposed:
            tid = int(t["id"])
            if tid in done_by_id:
                tuner.tell(t, done_by_id[tid]["score"], done_by_id[tid]["cost_steps"])
            else:
                to_run.append(t)

        if not to_run:
            continue

        def _run_one_trial(t: dict[str, Any]) -> tuple[dict[str, Any], float]:
            tid = int(t["id"])
            p = t["params"]
            sp = core._base_run(
                run_id=f"trial_{tid:03d}",
                part="D",
                block=f"D/{sweep['sweep_id']}",
                seed=int(sweep["train_seed"]),
                updates=int(sweep["updates"]),
                clip=p["clip_coef"],
                lr=p["learning_rate"],
                ent=p["ent_coef"],
                lam=p["gae_lambda"],
                vf=p["vf_coef"],
                max_grad_norm=p["max_grad_norm"],
                adam_beta1=0.9,
                log_post_update=False,
                save_at="",
                game_offset=int(sweep["internal_game_offset"]),
                meta=dict(sweep_id=sweep["sweep_id"], trial_id=tid),
            )
            assert_sealed(sp, deal_rows, smoke=False)
            tdir = sweep_dir / f"trial_{tid:03d}"
            tdir.mkdir(parents=True, exist_ok=True)
            if not (tdir / "final.pt").exists():
                with open(tdir / "train.stdout.log", "w") as lf:
                    subprocess.run(build_train_cmd(sp, tdir), cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True)
            if not (tdir / "eval.json").exists():
                with open(tdir / "eval.stdout.log", "w") as lf:
                    subprocess.run(
                        build_eval_cmd(tdir / "final.pt", int(sweep["games"]), int(sweep["internal_game_offset"]), tdir / "eval.json"),
                        cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True,
                    )
            ev = json.loads((tdir / "eval.json").read_text())
            return t, float(ev["profit"])

        with ThreadPoolExecutor(max_workers=min(2, len(to_run))) as ex:
            results = list(ex.map(_run_one_trial, to_run))
        with open(trials_path, "a") as tf:
            for t, score in results:
                tuner.tell(t, score, sweep["cost_steps"])
                rec = dict(kind="tell", id=t["id"], score=score, cost_steps=sweep["cost_steps"],
                           params=t["params"], exponents=t["exponents"])
                tf.write(json.dumps(rec) + "\n")
                tf.flush()

    # Evaluate winning trial on held-out confirm block (2220000..2223999)
    scored = [t for t in tuner.trials if t["score"] is not None]
    best = max(scored, key=lambda t: t["score"])
    best_dir = sweep_dir / f"trial_{int(best['id']):03d}"
    heldout_json = sweep_dir / "winner_heldout_eval.json"
    if not heldout_json.exists():
        # Verify held-out deal block
        prob = deal_blocks.confirm_problem(
            deal_rows, core.STUDY_ID, int(sweep["heldout_game_offset"]),
            int(sweep["heldout_game_offset"]) + int(sweep["games"]) - 1,
        )
        if prob is not None:
            raise SystemExit(f"FATAL: held-out deal block gate failed: {prob}")
        with open(sweep_dir / "winner_heldout_eval.stdout.log", "w") as lf:
            subprocess.run(
                build_eval_cmd(best_dir / "final.pt", int(sweep["games"]), int(sweep["heldout_game_offset"]), heldout_json),
                cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT, check=True,
            )
    ho = json.loads(heldout_json.read_text())
    summary = dict(
        sweep_id=sweep["sweep_id"],
        tuner=sweep["tuner"],
        tuner_seed=sweep["tuner_seed"],
        train_seed=sweep["train_seed"],
        winner_id=best["id"],
        winner_internal_score=best["score"],
        winner_clip=best["params"]["clip_coef"],
        winner_params=best["params"],
        heldout_profit=ho["profit"],
        heldout_ci95=ho["ci95"],
    )
    (sweep_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--out", required=True)
    p_smoke.add_argument("--workers", type=int, default=2)

    p_run = sub.add_parser("run")
    p_run.add_argument("--block", choices=["A1", "A2", "B", "C", "ABC"], required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--workers", type=int, default=2)

    p_d = sub.add_parser("run-d")
    p_d.add_argument("--sweeps", default="all", help="all, protein, random, or comma-separated indices 0..7")
    p_d.add_argument("--out", required=True)

    a = ap.parse_args()
    out_root = Path(a.out)

    if a.cmd == "smoke":
        run_block(core.smoke_specs(), out_root, workers=a.workers, smoke=True)
    elif a.cmd == "run":
        all_specs = core.part_a_specs() + core.part_b_specs() + core.part_c_specs()
        if a.block == "ABC":
            # Order: A1 -> C -> A2 -> B (fastest decisive signals first)
            order = {"A1": 0, "C": 1, "A2": 2, "B": 3}
            specs = sorted(all_specs, key=lambda s: order[s["block"]])
        else:
            specs = [s for s in all_specs if s["block"] == a.block]
        run_block(specs, out_root, workers=a.workers, smoke=False)
    elif a.cmd == "run-d":
        deal_rows = load_deal_rows()
        sweeps = core.part_d_sweep_specs()
        if a.sweeps == "protein":
            sweeps = [s for s in sweeps if s["tuner"] == "protein"]
        elif a.sweeps == "random":
            sweeps = [s for s in sweeps if s["tuner"] == "random"]
        elif a.sweeps != "all":
            idxs = {int(x) for x in a.sweeps.split(",")}
            sweeps = [sweeps[i] for i in sorted(idxs)]
        for sw in sweeps:
            res = run_part_d_sweep(sw, out_root, deal_rows)
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

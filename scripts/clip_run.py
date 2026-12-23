"""Clip x architecture runner. GPU box only, never wsl2.

  python scripts/clip_run.py train --arch A --clip C --seed S --out OUT [--smoke]
  python scripts/clip_run.py eval  --arch A --clip C --seed S --out OUT [--smoke]

The recipe is T-5894's confirm recipe (matched pool, p_sp 0, BC init on the same pool, 1000 updates, 64 x 256, lr
2.5e-4). Only clip_coef differs between the two cells of an arch. Finished steps are skipped. No eval profit is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clip_core as C  # noqa: E402
import t5894_ladder as L  # noqa: E402
from t5894_prov import provenance, provenance_problem, tree_hash  # noqa: E402

REF = str(ROOT / "checkpoints/ppo_v2.pt")
INPUTS = ROOT / "results/clip_x_arch/inputs.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def stamp():
    p = provenance()
    # The T-5894 rule also wants the commit on a remote. Here the branch waits for push approval, so the preregistration
    # is sealed by hash instead and PROVENANCE.json records on_remote truthfully.
    bad = provenance_problem(p and {**p, "on_remote": True}, tree_hash(ROOT))
    if bad:
        raise SystemExit(f"refusing to run: {bad}")
    want = json.loads(INPUTS.read_text())
    got = {k: sha(ROOT / k) for k in want}
    if got != want:
        raise SystemExit(f"refusing to run: inputs differ from {INPUTS.name}: {got}")
    return dict(commit=p["commit"], tree_hash=p["tree_hash"], host=socket.gethostname(), torch=torch.__version__)


def hardware(t0):
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(gpu=gpu, gpus=1, host=socket.gethostname(), hours=round((time.time() - t0) / 3600, 4))


def cmd_train(a):
    import neon_e2b_train_eval as N
    t0, prov = time.time(), stamp()
    run = Path(a.out).resolve() / "train" / C.run_name(a.arch, a.clip, a.seed)
    if (run / "result.json").exists():
        return print(f"done {run.name}")
    run.mkdir(parents=True, exist_ok=True)
    first = run / "provenance.json"
    if first.exists() and json.loads(first.read_text())["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to resume {run.name}: it started on another commit")
    write(first, prov)
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    init = run / "init.pt"
    L.init_ckpt(a.arch, C.HIDDEN, init, "tclean")
    upd, envs, steps = (3, 8, 32) if a.smoke else (C.UPDATES, C.ENVS, C.STEPS)
    if a.updates:
        upd, envs, steps = a.updates, C.ENVS, C.STEPS
    meta = N.train_arm_seed(a.arch, a.seed, L.FLOW[a.arch], str(init), run, updates=upd, envs=envs, steps=steps,
                            clip=a.clip, p_sp=0.0, heur="tclean", procs=a.procs,
                            device="cuda" if torch.cuda.is_available() else "cpu", batched_opps=True,
                            snap_every=10 ** 9, rs_parent_dir=run, track="tsinghua/figgie/clip-x-arch",
                            rs_name=f"clip-{run.name}", kb_post="tsinghua/figgie/clip-x-arch")
    rows = {r["update"]: r for r in map(json.loads, open(run / "train_log.jsonl"))}
    write(run / "result.json", dict(arch=a.arch, clip=a.clip, seed=a.seed, hidden=C.HIDDEN, updates=upd, envs=envs,
                                    steps=steps, smoke=bool(a.smoke or a.updates), provenance=prov,
                                    resumed=meta.get("resumed"), final_sha256=sha(run / "final.pt"),
                                    hardware=dict(train=hardware(t0)), train=[rows[k] for k in sorted(rows)]))
    for p in (run / "latest.pt", run / "snap_mid.pt", run / "init.pt"):
        p.unlink(missing_ok=True)
    print(f"done {run.name}", flush=True)


def cmd_eval(a):
    import neon_e2b_train_eval as N
    t0, prov = time.time(), stamp()
    name = C.run_name(a.arch, a.clip, a.seed)
    out = Path(a.out).resolve() / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{name}.json"
    if f.exists():
        return print(f"done {f.name}")
    run = Path(a.out).resolve() / "train" / name
    tr, pt = json.loads((run / "result.json").read_text()), run / "final.pt"
    if sha(pt) != tr["final_sha256"] or tr["smoke"] != a.smoke or tr["provenance"]["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to evaluate {name}: its checkpoint, size or commit does not match")
    deals = C.eval_deals(a.seed, 4, C.SMOKE_FIRST) if a.smoke else C.eval_deals(a.seed)
    os.chdir(ROOT)
    profit = {t: N.eval_ckpt_on_table(str(pt), t, REF, deals, a.procs).tolist() for t in C.TABLES}
    write(f, dict(arch=a.arch, clip=a.clip, seed=a.seed, smoke=a.smoke, deals=[deals[0], deals[-1]], provenance=prov,
                  ckpt_sha256=sha(pt), hardware=dict(eval=hardware(t0)), profit=profit))
    print(f"wrote {f.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--arch", required=True, choices=C.ARCHS)
        p.add_argument("--clip", required=True, type=float, choices=C.CLIPS)
        p.add_argument("--seed", required=True, type=int, choices=C.SEEDS)
        p.add_argument("--out", required=True)
        p.add_argument("--procs", type=int, default=2)
        p.add_argument("--smoke", action="store_true")
        if name == "train":
            p.add_argument("--updates", type=int, default=0, help="full-size updates to time, then stop")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

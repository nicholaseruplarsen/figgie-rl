"""T-7833 runner. GPU box only for real runs, never wsl2.

  python scripts/t7833_run.py train-sp --name ARM  --seed S --out OUT [--smoke | --updates N]
  python scripts/t7833_run.py train-c  --name CELL --seed S --out OUT [--smoke | --updates N]
  python scripts/t7833_run.py eval     --name N    --seed S --out OUT [--smoke]

--updates times N full-size updates (not evaluable as a study run). Finished steps are skipped and interrupted
training resumes. Live metrics go to OUT/train/<run>/rsrun_*/ (rsrun run dir). No eval profit is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7833_core as C  # noqa: E402
from t5894_prov import provenance, provenance_problem, tree_hash  # noqa: E402

REF = str(ROOT / "checkpoints/ppo_v2.pt")
INPUTS = ROOT / "results/t7833/inputs.json"
TRACK_PROJECT, POST = "tsinghua/figgie/t7833", "tsinghua/figgie/t7833"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def stamp(smoke):
    """The commit a run belongs to. Real runs need a clean commit and the sealed inputs."""
    p = provenance()
    if p is None:                             # a git checkout rather than a synced tree
        git = lambda *a: subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()  # noqa: E731
        p = dict(commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "-uno")),
                 tree_hash=tree_hash(ROOT))
    # the branch is not pushed yet, so the preregistration is sealed by hash instead of by a remote commit
    bad = provenance_problem({**p, "on_remote": True}, tree_hash(ROOT))
    if not smoke:
        want = json.loads(INPUTS.read_text())
        got = {k: sha(ROOT / k) for k in want}
        bad = bad or (got != want and f"inputs differ from {INPUTS.name}: {got}")
        if bad:
            raise SystemExit(f"refusing to run: {bad}")
    return dict(commit=p["commit"], tree_hash=p["tree_hash"], host=socket.gethostname())


def hardware(t0):
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return dict(gpu=gpu, gpus=1, host=socket.gethostname(), hours=round((time.time() - t0) / 3600, 4))


def open_run(a):
    run = Path(a.out).resolve() / "train" / f"{a.name}_s{a.seed}"
    if (run / "result.json").exists():
        return run, None
    prov = stamp(a.smoke)
    run.mkdir(parents=True, exist_ok=True)
    first = run / "provenance.json"
    if first.exists() and json.loads(first.read_text())["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to resume {run.name}: it started on another commit")
    write(first, prov)
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    if a.smoke:
        os.environ["COMPUTE_EXPLORATORY"] = "1"          # the tracker writer refuses a dirty tree otherwise
    return run, prov


def close_run(a, run, prov, t0, **extra):
    write(run / "result.json", dict(name=a.name, seed=a.seed, smoke=bool(a.smoke or a.updates), provenance=prov,
                                    final_sha256=sha(run / "final.pt"), hardware=dict(train=hardware(t0)), **extra))
    for p in ("latest.pt", "latest.pkl", "snap_mid.pt", "init.pt"):
        (run / p).unlink(missing_ok=True)
    print(f"done {run.name}", flush=True)


def cmd_train_sp(a):
    import jax
    import numpy as np
    import torch

    from figgie.selfplay import jax_ppo as J, jax_run
    from neon_e1_voi import _init_rsrun

    t0 = time.time()
    run, prov = open_run(a)
    if prov is None:
        return print(f"done {run.name}")
    arm = dict(C.SP_ARMS[a.name])
    init = arm.pop("init")
    upd, envs, hidden, save_every = C.SP_UPDATES, C.SP_ENVS, 512, 25
    if a.smoke:
        upd, envs, save_every = 1, 8, 1
    upd = a.updates or upd
    cfg = J.Config(envs=envs, hidden=hidden, **arm)
    if init == "bc":
        from figgie.rl.policy import load_net
        net = load_net(ROOT / f"checkpoints/t5894/bc_h{hidden}_tclean.pt")
        # the BC file has no belief head: it keeps a fresh one of this seed
        w = dict(J.init_params(a.seed, hidden), **{f"ac.{k}": v for k, v in jax_run.from_torch(net.state_dict()).items()})
    else:
        w = J.init_params(a.seed, hidden)

    latest, first, pool = run / "latest.pkl", 0, []
    if latest.exists():
        with open(latest, "rb") as f:
            ck = pickle.load(f)
        w, opt_state, carry, key, pool, first = (jax.tree.map(jax.numpy.asarray, ck[k]) if k not in ("pool", "upd")
                                                 else ck[k] for k in ("w", "opt_state", "carry", "key", "pool", "upd"))
        print(f"[resume] {run.name} at update {first}", flush=True)
    else:
        key, sub = jax.random.split(jax.random.PRNGKey(a.seed))
        opt_state, carry = J.optimizer(cfg).init(w), jax_run.init(sub, envs, hidden)
        pool = [jax.tree.map(np.asarray, w)] if cfg.league_frac else []

    rs = _init_rsrun(TRACK_PROJECT, f"t7833-{a.name}-s{a.seed}",
                     dict(cfg._asdict(), arm=a.name, seed=a.seed, init=init, updates=upd, engine="jax"),
                     run / f"rsrun_{a.name}_s{a.seed}", seed=a.seed, ticket=os.environ.get("COMPUTE_JOB"),
                     tags={"rs.title": f"Figgie self-play: {a.name} (seed {a.seed})"}, links={"post": POST})
    log = open(run / "train_log.jsonl", "a")
    for u in range(first + 1, upd + 1):
        t = time.time()
        snap = None
        if pool:                                                  # FSP: uniform over past selves, same after resume
            snap = jax.tree.map(jax.numpy.asarray, pool[np.random.default_rng((a.seed, u)).integers(len(pool))])
        w, opt_state, carry, key, stats = J.update(w, opt_state, carry, key, cfg, snapshot=snap)
        row = {k: float(v) for k, v in stats.items()}
        if cfg.league_frac and u % cfg.snap_every == 0:
            pool = (pool + [jax.tree.map(np.asarray, w)])[-cfg.pool_size:]
        row["agent_steps_per_s"] = envs * J.GAME_STEPS / (time.time() - t)
        log.write(json.dumps(dict(update=u, **row)) + "\n")
        log.flush()
        if rs is not None:
            rs.log({f"train/{k}": v for k, v in row.items()}, step=u)
        if u % save_every == 0 or u == upd:
            with open(str(latest) + ".tmp", "wb") as f:
                pickle.dump(dict(jax.tree.map(np.asarray, dict(w=w, opt_state=opt_state, carry=carry, key=key)),
                                 pool=pool, upd=u), f)
            os.replace(str(latest) + ".tmp", latest)
            print(f"  [{run.name}] upd {u}/{upd} {row['agent_steps_per_s']:.0f} steps/s ent={row['entropy']:.3f}", flush=True)
    log.close()
    torch.save(J.to_checkpoint(w, hidden), run / "final.pt")
    if rs is not None:
        rs.finish(summary=dict(final_update=upd, ckpt_path=str(run / "final.pt")))
    close_run(a, run, prov, t0, updates=upd, envs=envs, hidden=hidden, jax=jax.__version__,
              device=jax.devices()[0].device_kind)


def cmd_train_c(a):
    import neon_e2b_train_eval as N
    import t5894_ladder as L
    import torch

    t0 = time.time()
    run, prov = open_run(a)
    if prov is None:
        return print(f"done {run.name}")
    hidden, clip = C.C_NAMES[a.name]
    upd, envs, steps = (2, 8, 64) if a.smoke else (C.C_UPDATES, C.C_ENVS, C.C_STEPS)
    upd = a.updates or upd
    bc = L.bc_path(hidden, "tclean")
    if not bc.exists():
        raise SystemExit(f"missing {bc}: run scripts/t5894_ladder.py bc --hidden {hidden} --heur-pool tclean once")
    L.init_ckpt("base_cc", hidden, run / "init.pt", "tclean")
    N.train_arm_seed("base_cc", a.seed, L.FLOW["base_cc"], str(run / "init.pt"), run, updates=upd, envs=envs,
                     steps=steps, clip=clip, p_sp=0.0, heur="tclean", engine="c",
                     device="cuda" if torch.cuda.is_available() else "cpu", snap_every=10 ** 9, rs_parent_dir=run,
                     track=TRACK_PROJECT, rs_name=f"t7833-{a.name}-s{a.seed}", kb_post=POST)
    close_run(a, run, prov, t0, updates=upd, envs=envs, steps=steps, hidden=hidden, clip=clip, engine="c",
              bc_sha256=sha(bc))


def cmd_eval(a):
    t0, prov = time.time(), stamp(a.smoke)
    out = Path(a.out).resolve() / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.name}_s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    from figgie.c_eval import eval_table
    run = Path(a.out).resolve() / "train" / f"{a.name}_s{a.seed}"
    tr, pt = json.loads((run / "result.json").read_text()), run / "final.pt"
    if sha(pt) != tr["final_sha256"] or tr["smoke"] != a.smoke or tr["provenance"]["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to evaluate {run.name}: its checkpoint, size or commit does not match")
    seed = a.seed - 100 if a.name in C.SP_ARMS else a.seed
    deals = C.eval_deals(seed, 40, 2_900_000) if a.smoke else C.eval_deals(seed)
    os.chdir(ROOT)
    profit = {t: eval_table(str(pt), REF, t, deals, workers=a.procs).tolist() for t in C.TABLES}
    write(f, dict(name=a.name, seed=a.seed, smoke=a.smoke, deals=[deals[0], deals[-1]], provenance=prov,
                  ckpt_sha256=sha(pt), hardware=dict(eval=hardware(t0)), profit=profit))
    print(f"wrote {f.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, fn, names, seeds in (("train-sp", cmd_train_sp, list(C.SP_ARMS), C.SP_SEEDS),
                                  ("train-c", cmd_train_c, list(C.C_NAMES), C.C_SEEDS),
                                  ("eval", cmd_eval, list(C.SP_ARMS) + list(C.C_NAMES), C.SP_SEEDS + C.C_SEEDS)):
        p = sub.add_parser(cmd)
        p.set_defaults(fn=fn, updates=0)
        p.add_argument("--name", required=True, choices=names)
        p.add_argument("--seed", required=True, type=int, choices=seeds)
        p.add_argument("--out", required=True)
        p.add_argument("--smoke", action="store_true")
        if cmd == "eval":
            p.add_argument("--procs", type=int, default=4)
        else:
            p.add_argument("--updates", type=int, default=0, help="full-size updates to time, then stop")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

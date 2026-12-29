"""E3-Kyle training. GPU box only, never wsl2.

  python scripts/e3_kyle_run.py --name sp_kyle --seed 601 --out OUT [--updates N | --resume]

sp_kyle   the Oracle and noise tables of figgie/selfplay/kyle.py, 8192 tables = 16384 learner seats per update
sp_ctrl   the unmodified self-play arm "sp" of T-7833, 4096 tables = 16384 learner seats, for a control on the same
          deal streams

There is no evaluation here, not even at update 0: t7833_run.py's in-training dev_eval plays the evaluation bots, so
this runner never calls it, and stops if a module that holds evaluation bots gets loaded. T-7833's own files are
sealed by hash (results/t7833/inputs.json), which is why this is a separate script. stamp() checks those hashes.
Weights are saved as .npz at updates 0, 200 and 500, plus final.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7833_core as C  # noqa: E402

ARMS = {"sp_kyle": 2, "sp_ctrl": 1}                    # tables per T-7833 table
SEEDS = C.SP_SEEDS                                     # the seed fixes the initial belief head, as in sp_s601..606
TRAIN_KEY = 7_600_000                                  # deal stream of seed s: PRNGKey(TRAIN_KEY + s)
EXPORTS, SAVE_EVERY = (0, 200, 500), 25
EVAL_MODULES = ("figgie.c_eval", "figgie.c_env", "figgie.c_engine", "figgie.agents.registry", "neon_")


def arm_config(name):
    """The T-7833 "sp" recipe; only the number of tables differs, so that learner seats per update do not."""
    from figgie.selfplay.jax_ppo import Config

    arm = {k: v for k, v in C.SP_ARMS["sp"].items() if k != "init"}
    return Config(envs=C.SP_ENVS * ARMS[name], hidden=512, **arm)


def eval_modules_loaded(names):
    return sorted(n for n in names if n.startswith(EVAL_MODULES))


def initial_weights(seed, hidden):
    """The behavior-cloned policy with a fresh belief head: what t7833_run.py gives arm "sp" at this seed."""
    from figgie.rl.policy import load_net
    from figgie.selfplay import jax_run, kyle

    net = load_net(ROOT / f"checkpoints/t5894/bc_h{hidden}_tclean.pt")
    return dict(kyle.init_params(seed, hidden),
                **{f"ac.{k}": v for k, v in jax_run.from_torch(net.state_dict()).items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=list(ARMS))
    ap.add_argument("--seed", required=True, type=int, choices=SEEDS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=C.SP_UPDATES, help="fewer than 500 marks the run as not a study run")
    ap.add_argument("--resume", action="store_true", help="continue this run after a lost box; else --out must be fresh")
    a = ap.parse_args()

    import jax
    import numpy as np
    import torch

    from figgie.selfplay import jax_ppo as J, jax_run, kyle
    from t7833_run import hardware, sha, stamp, write

    t0, prov = time.time(), stamp(False)
    run = Path(a.out).resolve() / "train" / f"{a.name}_s{a.seed}"
    latest = run / "latest.pkl"
    if run.exists() != a.resume or (a.resume and not latest.exists()):
        raise SystemExit(f"refusing: {run} exists={run.exists()}, --resume={a.resume}")
    if a.resume and json.loads((run / "provenance.json").read_text())["commit"] != prov["commit"]:
        raise SystemExit("refusing to resume: the run started on another commit")
    (run / "exports").mkdir(parents=True, exist_ok=True)
    write(run / "provenance.json", prov)
    os.chdir(ROOT)

    cfg = arm_config(a.name)
    w, first = initial_weights(a.seed, cfg.hidden), 0
    if a.resume:
        with open(latest, "rb") as f:
            ck = pickle.load(f)
        w, opt_state, carry, key = (jax.tree.map(jax.numpy.asarray, ck[k]) for k in ("w", "opt_state", "carry", "key"))
        first = ck["upd"]
    else:
        key, sub = jax.random.split(jax.random.PRNGKey(TRAIN_KEY + a.seed))
        opt_state, carry = J.optimizer(cfg).init(w), jax_run.init(sub, cfg.envs, cfg.hidden)

    def export(w, u):
        host = {k: np.asarray(v) for k, v in w.items()}
        if not all(np.isfinite(v).all() for v in host.values()):
            raise RuntimeError(f"nonfinite weights at update {u}")
        path = run / "exports" / f"{a.name}_s{a.seed}_u{u:04d}.npz"
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **host)
        os.replace(tmp, path)

    if first == 0:
        export(w, 0)
    fns = kyle.compiled(cfg) if a.name == "sp_kyle" else None
    with open(run / "train_log.jsonl", "a") as log:
        for u in range(first + 1, a.updates + 1):
            if fns:
                w, opt_state, carry, key, stats = kyle.update(w, opt_state, carry, key, cfg, fns)
            else:
                w, opt_state, carry, key, stats = J.update(w, opt_state, carry, key, cfg)
            row = {k: float(v) for k, v in stats.items()}
            if not all(math.isfinite(v) for v in row.values()) or row.get("illegal") or \
                    row.get("settlement_residual", 0) >= 0.01:
                raise RuntimeError(f"bad update {u}: {row}")
            row["belief_gain_in_dist_bits"] = (row["counting_goal_nll"] - row["goal_nll"]) / math.log(2)
            log.write(json.dumps(dict(update=u, elapsed_s=round(time.time() - t0, 1), **row)) + "\n")
            log.flush()
            if u in EXPORTS:
                export(w, u)
            if u % SAVE_EVERY == 0 or u == a.updates:
                if bad := eval_modules_loaded(sys.modules):
                    raise RuntimeError(f"evaluation bots were loaded during training: {bad}")
                with open(str(latest) + ".tmp", "wb") as f:
                    pickle.dump(dict(jax.tree.map(np.asarray, dict(w=w, opt_state=opt_state, carry=carry, key=key)),
                                     upd=u), f)
                os.replace(str(latest) + ".tmp", latest)
                print(f"  [{run.name}] upd {u}/{a.updates} collect {row['collect_s']:.2f}s learn {row['learn_s']:.2f}s "
                      f"ent {row['entropy']:.3f}", flush=True)

    torch.save(J.to_checkpoint(w, cfg.hidden), run / "final.pt")
    weights = hashlib.sha256(b"".join(np.asarray(w[k]).tobytes() for k in sorted(w))).hexdigest()
    write(run / "result.json", dict(
        name=a.name, seed=a.seed, study_run=a.updates == C.SP_UPDATES, updates=a.updates, config=cfg._asdict(),
        train_key=TRAIN_KEY + a.seed, learner_seats_per_update=C.SP_ENVS * 4, provenance=prov,
        final_sha256=sha(run / "final.pt"), final_weights_sha256=weights,
        exports={p.name: sha(p) for p in sorted((run / "exports").glob("*.npz"))}, hardware=dict(train=hardware(t0))))
    latest.unlink()
    print(f"done {run.name}", flush=True)


if __name__ == "__main__":
    main()

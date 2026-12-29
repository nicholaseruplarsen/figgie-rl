"""Pin of the two code paths this branch touches: the PPO trainer (Python env) and jax_run.collect.

  python scripts/tests/pin_train.py OUT.json      # run on old code, then on new, and compare the two files
"""
import hashlib, json, os, sys, tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def trainer():
    import neon_e2b_train_eval as N
    torch.set_num_threads(1)
    out = {}
    with tempfile.TemporaryDirectory() as d:
        N.train_arm_seed("base_cc", 501, True, str(ROOT / "checkpoints/ppo_v2.pt"), Path(d), updates=2, envs=4,
                         steps=128, procs=2, clip=0.0125, p_sp=0.0, heur="tclean", batched_opps=True,
                         snap_every=10 ** 9)
        for r in map(json.loads, open(Path(d) / "train_log.jsonl")):
            out[f"row{r['update']}"] = {k: v for k, v in r.items() if k not in ("sec", "time", "elapsed")}
        sd = torch.load(Path(d) / "final.pt", weights_only=True)["state_dict"]
        out["weights"] = {k: h(v.numpy()) for k, v in sd.items()}
    return out


def jaxrun(raw):
    import jax
    from figgie.selfplay import jax_run
    from figgie.selfplay.c_torch import Policy
    torch.manual_seed(0)
    w = jax_run.from_torch(Policy().state_dict())
    c, d = jax_run.collect(w, jax_run.init(jax.random.PRNGKey(3), 8), 1000)
    np.save(raw, np.asarray(d["obs"]))
    return {k: h(np.asarray(v)) for k, v in sorted(d.items())}


if __name__ == "__main__":
    out = str(Path(sys.argv[1]).resolve())
    os.chdir(ROOT)
    json.dump(dict(trainer=trainer(), jax_run=jaxrun(out + ".obs.npy")), open(out, "w"), indent=1)

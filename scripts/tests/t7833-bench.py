"""Old vs new speed on one machine (never wsl2): PPO trainer (Python env vs C engine) and table eval.

  python scripts/tests/t7833-bench.py OUT.json
Also counts the deals on which the two evaluators differ (must be 0 on the bot-only tables).
"""
import json, os, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
REF = str(ROOT / "checkpoints/ppo_v2.pt")


def trainer(engine):
    import neon_e2b_train_eval as N
    with tempfile.TemporaryDirectory() as d:
        N.train_arm_seed("base_cc", 501, True, REF, Path(d), updates=4, envs=64, steps=256, procs=4, clip=0.0125,
                         p_sp=0.0, heur="tclean", batched_opps=True, snap_every=10 ** 9, engine=engine,
                         device="cuda" if torch.cuda.is_available() else "cpu")
        secs = [json.loads(l)["sec"] for l in open(Path(d) / "train_log.jsonl")]
    return float(np.mean(secs[1:]))


def main():
    import neon_e2b_train_eval as N
    from figgie.c_eval import eval_table
    os.chdir(ROOT)
    out = dict(cpus=len(os.sched_getaffinity(0)), sec_per_update=dict(old=trainer("py"), new=trainer("c")), eval={})
    deals = list(range(2_900_000, 2_900_040)) if "--quick" in sys.argv else list(range(3_100_000, 3_100_200))
    for t in ("T_clean_rs", "T_eval", "T_heldout"):
        a = time.time()
        old = N.eval_ckpt_on_table(REF, t, REF, deals, 4)
        b = time.time()
        new = eval_table(REF, REF, t, deals, workers=4, chunk=50)
        out["eval"][t] = dict(deals=len(deals), old_s=b - a, new_s=time.time() - b,
                              differing_deals=int((np.asarray(old) != new).sum()))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()

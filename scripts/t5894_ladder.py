"""T-5894 width ladder on full Figgie: base_cc, raw_exog, slot_exog and M2 (hypernetwork belief head) at hidden
128, 256, 512, 1024.

  bc     --hidden W                 behavioural cloning from Bayesian at width W (same recipe as bc_v2)
  run    --arm A --hidden W --seed S PPO from bc_hW (pool opponents batched on the GPU), then CRN evaluation
  queue  --jobs FILE --slots K      run the job lines of FILE, K at a time on this process's GPU, skipping done ones

Every run writes RUN_DIR/result.json and RUN_DIR/done. Arms start from the same BC net: raw_exog widens its input
with zero weights (pad_input), M2 adds a zero-initialised hypernetwork head, so every arm starts as the BC policy.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ENC_DIR = "encoders/neon_e2a"
M2_IDX = list(range(45, 57)) + list(range(65, 69))
FLOW = {"base_cc": True, "raw_exog": f"neon_raw_exog:{ENC_DIR}/teval_quotes_trades.pt",
        "slot_exog": f"neon_slot:{ENC_DIR}/teval_quotes_trades.pt", "m2": f"neon_slot:{ENC_DIR}/teval_quotes_trades.pt"}
# deal blocks disjoint from Neon-E1/E2a/E2b (190k-410.8k): pilot evaluation 500k, confirmatory 600k
EVAL_BASE = {"pilot": 500_000, "confirm": 600_000}


def commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").exists() else "unknown"


def cmd_bc(a):
    from figgie.rl import train as T
    out = ROOT / f"checkpoints/t5894/bc_h{a.hidden}.pt"
    if out.exists():
        print(f"exists {out}")
        return
    ns = argparse.Namespace(seed=0, episodes=500, epochs=10, lr=1e-3, lift_weight=15.0, batch=1, flow=True,
                            recall=False, encoder=None, feat=None, arch="gru", window=128, hidden=a.hidden,
                            device="cuda" if torch.cuda.is_available() else "cpu", out=str(out))
    T.bc(ns)


def init_ckpt(arm, hidden, path):
    from figgie.rl.features import obs_dim
    from figgie.rl.policy import ActorCritic, load_net, save
    from figgie.rl.train import pad_input
    bc = ROOT / f"checkpoints/t5894/bc_h{hidden}.pt"
    for _ in range(720):                    # the other GPU's queue may still be cloning this width
        if bc.exists():
            break
        time.sleep(10)
    net = load_net(bc)
    if arm == "raw_exog":
        net = pad_input(net, obs_dim(FLOW[arm]))
    if arm == "m2":
        m2 = ActorCritic(**dict(net.config, hyper=M2_IDX))
        missing, unexpected = m2.load_state_dict(net.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("hyp") for k in missing), (missing, unexpected)
        net = m2
    save(net, str(path))


def cmd_run(a):
    import neon_e2b_train_eval as N
    run_dir = Path(a.out) / f"{a.arm}_h{a.hidden}_s{a.seed}"
    if (run_dir / "done").exists():
        print(f"done {run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    init = run_dir / "init.pt"
    if not init.exists():
        init_ckpt(a.arm, a.hidden, init)
    # same dynamics either way (tests/test_remote_opp.py), so take the faster path: batched only pays from h512
    batched = a.batched == "on" or (a.batched == "auto" and a.hidden >= 512)
    t0 = time.time()
    meta = N.train_arm_seed(a.arm, a.seed, FLOW[a.arm], str(init), run_dir,
                            updates=a.updates, envs=a.envs, steps=a.steps, procs=a.procs,
                            device="cuda" if torch.cuda.is_available() else "cpu", batched_opps=batched)
    t_train = time.time() - t0
    base = EVAL_BASE[a.block] + 10_000 * (a.seed % 100)
    deals = list(range(base, base + a.eval_deals))
    ev = {t: N.eval_ckpt_on_table(str(run_dir / "final.pt"), t, str(ROOT / "checkpoints/ppo_v2.pt"), deals, a.eval_procs)
          for t in ("T_eval", "T_heldout")}
    curve = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]
    res = dict(arm=a.arm, hidden=a.hidden, seed=a.seed, block=a.block, updates=a.updates, envs=a.envs, steps=a.steps,
               deals=[deals[0], deals[-1]], profit={t: v.tolist() for t, v in ev.items()},
               mean={t: float(v.mean()) for t, v in ev.items()},
               curve_profit=[r["profit"] for r in curve], curve_sec=[r["sec"] for r in curve],
               train_s=t_train, batched_opps=batched, eval_s=time.time() - t0 - t_train, resumed=meta.get("resumed"),
               provenance=dict(commit=commit(), host=socket.gethostname(), gpu=os.environ.get("PHYS_GPU"),
                               job=os.environ.get("T5894_JOB"), torch=torch.__version__))
    (run_dir / "result.json").write_text(json.dumps(res))
    for p in ("latest.pt",):
        (run_dir / p).unlink(missing_ok=True)        # keep final.pt and init.pt only (quota)
    (run_dir / "done").write_text("ok\n")
    print(json.dumps(dict(arm=a.arm, hidden=a.hidden, seed=a.seed, **{k: round(v, 2) for k, v in res["mean"].items()},
                          train_h=round(t_train / 3600, 2))), flush=True)


def cmd_queue(a):
    """Run job lines (argument strings for `run` or `bc`) K at a time; each job is its own process."""
    lines = [l.split("#")[0].strip() for l in open(a.jobs)]
    jobs = [l for l in lines if l]
    running, i = [], 0
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    while i < len(jobs) or running:
        running = [(p, j) for p, j in running if p.poll() is None]
        while i < len(jobs) and len(running) < a.slots:
            j = jobs[i]
            i += 1
            name = j.replace("--", "").replace(" ", "_")
            p = subprocess.Popen([sys.executable, __file__] + j.split(), stdout=open(log_dir / f"{name}.log", "a"),
                                 stderr=subprocess.STDOUT)
            running.append((p, j))
            print(f"start {j}", flush=True)
            if j.startswith("bc"):              # BC checkpoints gate the runs after them
                p.wait()
        time.sleep(10)
    print("queue done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bc")
    b.add_argument("--hidden", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=list(FLOW), required=True)
    r.add_argument("--hidden", type=int, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--updates", type=int, default=2000)
    r.add_argument("--envs", type=int, default=64)
    r.add_argument("--steps", type=int, default=256)
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--eval-deals", type=int, default=1000)
    r.add_argument("--eval-procs", type=int, default=8)
    r.add_argument("--batched", choices=["auto", "on", "off"], default="auto")
    r.add_argument("--block", choices=list(EVAL_BASE), default="pilot")
    r.add_argument("--out", default=str(ROOT / "results/t5894/ladder"))
    q = sub.add_parser("queue")
    q.add_argument("--jobs", required=True)
    q.add_argument("--slots", type=int, default=4)
    q.add_argument("--log-dir", default=str(ROOT / "results/t5894/logs"))
    a = ap.parse_args()
    {"bc": cmd_bc, "run": cmd_run, "queue": cmd_queue}[a.cmd](a)


if __name__ == "__main__":
    main()

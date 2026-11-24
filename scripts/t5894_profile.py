"""T-5894 profile: where one PPO update's time goes on full Figgie, per arm and hidden width.

For each config it times env stepping (worker processes, opponents included), the rollout policy forward and
the PPO forward/backward, while nvidia-smi samples the card's power and utilization every 200 ms.
The pool is pre-filled with snapshots of the learner so self-play opponents run at the learner's width,
as they do after warmup. Random init (no BC) since only timing matters here.

usage: CUDA_VISIBLE_DEVICES=N PHYS_GPU=N python scripts/t5894_profile.py --out results/t5894/profile.json
"""
from __future__ import annotations

import argparse
import atexit
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from figgie.rl.features import obs_dim  # noqa: E402
from figgie.rl.policy import ActorCritic  # noqa: E402
from figgie.rl.train import Pool  # noqa: E402
from figgie.rl.vec import OppServer, VecEnv  # noqa: E402

ENC = "encoders/neon_e2a/teval_quotes_trades.pt"
M2_IDX = list(range(45, 57)) + list(range(65, 69))      # the 16 belief/valuation slots of the slot_exog obs
ARMS = {
    "base_cc": dict(flow=True),
    "raw_exog": dict(flow=f"neon_raw_exog:{ENC}"),
    "slot_exog": dict(flow=f"neon_slot:{ENC}"),
    "m2": dict(flow=f"neon_slot:{ENC}", hyper=M2_IDX),
}


def summarize(samples, t0, t1):
    """Mean power and utilization of the nvidia-smi samples inside [t0, t1] (pure)."""
    xs = [(p, u) for t, p, u in samples if t0 <= t <= t1]
    if not xs:
        return None, None
    a = np.array(xs)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def read_smi(path):
    out = []
    for line in open(path):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                out.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                pass
    return out


def profile(arm, hidden, envs, procs, steps, updates, dev, chunk=32, accum=4, epochs=4, remote=False):
    spec = ARMS[arm]
    flow = spec["flow"]
    d = obs_dim(flow)
    net = ActorCritic("gru", obs_dim=d, hidden=hidden, feat=flow if isinstance(flow, str) else None,
                      hyper=spec.get("hyper")).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2.5e-4, eps=1e-5)
    pool = Pool(p_sp=0.3, net_config=net.config)
    for _ in range(8):
        pool.add(net)
    venv = VecEnv(envs, procs, 7, dict(beta=0.5, gamma=0.995, lift_alpha=0.1, flow=flow),
                  dict(p_sp=0.3, net_config=net.config), start="spawn",
                  opp_server=OppServer(net.config, dev, seed=7) if remote else None)
    Xc, Mc = venv.reset()
    B, T = envs, steps
    h = net.init_state(B, dev)
    start = torch.ones(B, device=dev)
    rows = []
    for upd in range(updates):
        tm = dict(env=0.0, pol=0.0)
        Xs = torch.zeros(T, B, d, device=dev)
        Ms = torch.zeros(T, B, 257, dtype=torch.bool, device=dev)
        As = torch.zeros(T, B, dtype=torch.long, device=dev)
        LPs, Vs, Rs, Ds = (torch.zeros(T, B, device=dev) for _ in range(4))
        Hs = {}
        venv.sync(pool)
        net.eval()
        t_roll = time.time()
        with torch.no_grad():
            for t in range(T):
                a0 = time.time()
                X, M = torch.from_numpy(Xc).to(dev), torch.from_numpy(Mc).to(dev)
                h = h * (1 - start).unsqueeze(-1)
                Ds[t] = start
                if t % chunk == 0:
                    Hs[t] = h
                logits, v, h = net.step(X, h, M)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                Xs[t], Ms[t], As[t], LPs[t], Vs[t] = X, M, a, dist.log_prob(a), v
                acts = a.cpu().numpy()
                a1 = time.time()
                Xc, Mc, R, Dn, _ = venv.step(acts)
                a2 = time.time()
                Rs[t] = torch.from_numpy(R).to(dev)
                start = torch.from_numpy(Dn.astype(np.float32)).to(dev)
                tm["pol"] += a1 - a0
                tm["env"] += a2 - a1
        t_ppo = time.time()
        adv = torch.randn(T, B, device=dev)
        ret = adv + Vs
        net.train()
        chunks = list(range(0, T, chunk))
        for _ in range(epochs):
            random.shuffle(chunks)
            for k, c0 in enumerate(chunks):
                sl = slice(c0, c0 + chunk)
                logits, v, _ = net.unroll(Xs[sl], Hs[c0], Ms[sl], Ds[sl])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = (dist.log_prob(As[sl]) - LPs[sl]).exp()
                ad = adv[sl]
                loss = -torch.min(ratio * ad, ratio.clamp(0.8, 1.2) * ad).mean() + 0.25 * (v - ret[sl]).pow(2).mean() \
                    - 0.01 * dist.entropy().mean()
                (loss / accum).backward()
                if (k + 1) % accum == 0 or k == len(chunks) - 1:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    opt.zero_grad()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_end = time.time()
        rows.append(dict(update=upd, roll_s=t_ppo - t_roll, env_s=tm["env"], pol_s=tm["pol"], ppo_s=t_end - t_ppo,
                         t_roll=t_roll, t_ppo=t_ppo, t_end=t_end))
    venv.close()
    del net, opt, pool
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(arm=arm, hidden=hidden, envs=envs, procs=procs, steps=steps, params=n_params, remote=remote, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--widths", default="128,256,512,1024")
    ap.add_argument("--arms", default="base_cc,raw_exog,slot_exog,m2")
    ap.add_argument("--layouts", default="32x8,256x32", help="envs x procs")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--updates", type=int, default=2, help="the first is warm-up and is dropped")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--remote", action="store_true", help="pool opponents batched in the learner (OppServer)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.chdir(ROOT)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    smi_path = out.with_suffix(".smi.csv")
    gpu = os.environ.get("PHYS_GPU")
    smi = None
    if dev.type == "cuda" and gpu is not None:
        smi = subprocess.Popen(["bash", "-c", f"nvidia-smi -i {gpu} --query-gpu=power.draw,utilization.gpu "
                                f"--format=csv,noheader,nounits -lms 200 | while read l; do echo \"$(date +%s.%N), $l\"; done"],
                               stdout=open(smi_path, "w"), start_new_session=True)
        atexit.register(lambda: smi.poll() is None and os.killpg(smi.pid, 15))
        import signal

        def _stop(*_):
            raise SystemExit(1)           # runs the atexit hook, so a killed job leaves no sampler behind
        signal.signal(signal.SIGHUP, _stop)
        signal.signal(signal.SIGTERM, _stop)
    widths = [int(w) for w in a.widths.split(",")]
    layouts = [tuple(int(v) for v in l.split("x")) for l in a.layouts.split(",")]
    if a.smoke:
        widths, layouts, a.steps, a.updates = widths[:1], [(4, 2)], 8, 1
    res = dict(device=str(dev), gpu=gpu, torch=torch.__version__, configs=[])
    for envs, procs in layouts:
        for arm in a.arms.split(","):
            for w in widths:
                r = profile(arm, w, envs, procs, a.steps, a.updates, dev, remote=a.remote)
                res["configs"].append(r)
                last = r["rows"][-1]
                print(json.dumps(dict(arm=arm, hidden=w, envs=envs, params=r["params"],
                                      **{k: round(v, 2) for k, v in last.items() if k.endswith("_s")})), flush=True)
                json.dump(res, open(out, "w"), indent=1)
    if smi is not None:
        time.sleep(1)
        os.killpg(smi.pid, 15)          # the whole nvidia-smi pipeline, so no sampler outlives the job
        samples = read_smi(smi_path)
        for r in res["configs"]:
            for row in r["rows"]:
                row["roll_w"], row["roll_util"] = summarize(samples, row["t_roll"], row["t_ppo"])
                row["ppo_w"], row["ppo_util"] = summarize(samples, row["t_ppo"], row["t_end"])
        idle = [p for _, p, u in samples[:5]]
        res["first_samples_w"] = idle
    json.dump(res, open(out, "w"), indent=1)
    (out.parent / "profile.done").write_text("ok\n")


if __name__ == "__main__":
    main()

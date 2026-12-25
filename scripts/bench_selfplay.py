"""End-to-end pure self-play steps/s: C env + PyTorch forward vs jitted JAX, same network and per-step work.

    python -m scripts.bench_selfplay --backend torch|jax --device cuda|cpu [--envs 1024 4096] [--compile] [--tf32]

Both backends multiply in full float32 unless --tf32 lets the GPU use reduced-precision matmuls.
A step is one seat's turn in one game: observe, forward (GRU policy, value, deck belief), sample, apply.
Each collect() is 128 steps of every game with the deck labels; the timed window covers at least one full game.
"""
import argparse
import json
import os
import statistics
import time


def measure(run, sync, per_collect, repeats=3, collects=8):
    run()                                               # compile and warm up
    sync()
    rates = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(collects):
            run()
        sync()
        rates.append(per_collect * collects / (time.perf_counter() - t))
    return statistics.median(rates), min(rates), max(rates)


def bench_torch(a, envs):
    import torch

    from figgie.selfplay.c_torch import Policy, Rollout

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("high" if a.tf32 else "highest")
    policy = Policy()
    r = Rollout(policy, envs, a.steps, device=a.device, threads=a.threads)
    if a.compile:
        r.policy = torch.compile(r.policy)
    sync = torch.cuda.synchronize if a.device == "cuda" else (lambda: None)
    return measure(r.collect, sync, envs * a.steps)


def bench_jax(a, envs):
    import jax

    from figgie.selfplay import jax_run
    from figgie.selfplay.c_torch import Policy

    jax.config.update("jax_default_matmul_precision", None if a.tf32 else "highest")
    w = jax_run.from_torch(Policy().state_dict())
    carry = jax_run.init(jax.random.PRNGKey(0), envs)
    box = {"c": carry, "d": None}

    def run():
        box["c"], box["d"] = jax_run.collect(w, box["c"], a.steps)

    return measure(run, lambda: jax.block_until_ready(box), envs * a.steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("torch", "jax"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--envs", type=int, nargs="+", default=[1024, 4096, 16384])
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--compile", action="store_true", help="torch.compile the policy")
    p.add_argument("--tf32", action="store_true", help="allow reduced-precision GPU matmuls (JAX's own default)")
    a = p.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if a.backend == "jax":
        os.environ["JAX_PLATFORMS"] = a.device
    for envs in a.envs:
        med, lo, hi = (bench_torch if a.backend == "torch" else bench_jax)(a, envs)
        print(json.dumps(dict(backend=a.backend, device=a.device, compile=a.compile, tf32=a.tf32, envs=envs, steps=a.steps,
                              threads=a.threads, sps=round(med), min=round(lo), max=round(hi),
                              load=round(os.getloadavg()[0], 1))), flush=True)


if __name__ == "__main__":
    main()

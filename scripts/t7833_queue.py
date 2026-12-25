"""T-7833 queue on a shared GPU box: the study's runs, seed by seed, several per card.

  python scripts/t7833_queue.py OUT          (CUDA_VISIBLE_DEVICES lists the cards the job was given, at most 2)

Each run is `t7833_job.sh OUT sp|c NAME SEED`, which skips finished steps and resumes training, so the queue can be
stopped and started again. It starts one run per tick while the limits below hold, and never again on a card once a
process from outside the queue has been seen there.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

import t7833_core as C  # noqa: E402


def jobs():
    """(kind, name, seed), one whole seed block after another (pure)."""
    out = []
    for sp, c in zip(C.SP_SEEDS, C.C_SEEDS):
        out += [("sp", a, sp) for a in C.SP_ARMS] + [("c", n, c) for n in C.C_NAMES]
    return out


def pick_card(kind, cards, running, load, lim):
    """The card for the next run of this kind, or None (pure).

    cards: {id: dict(free_gb, foreign)}; running: [(kind, card)]; lim: the limits namespace."""
    n = len(running) + 1
    if load >= lim.max_load or n * lim.cores > lim.max_cores or n * lim.ram > lim.max_ram:
        return None
    need = (lim.vram_sp if kind == "sp" else lim.vram_c) + lim.keep_free
    fits = [(sum(c == k for _, c in running), k) for k, v in cards.items()
            if not v["foreign"] and v["free_gb"] >= need]
    fits = [(n_on, k) for n_on, k in fits if n_on < lim.per_card]
    return min(fits)[1] if fits else None


def ours(pid, me):
    """Whether pid descends from the queue."""
    while pid > 1:
        if pid == me:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            return False
    return False


def smi(*args):
    return [[x.strip() for x in line.split(",")] for line in
            subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True).splitlines()]


def look(ids, seen_foreign):
    uuid = {i: smi("-i", i, "--query-gpu=uuid")[0][0] for i in ids}
    apps = smi("--query-compute-apps=gpu_uuid,pid")
    for i in ids:
        if any(u == uuid[i] and not ours(int(p), os.getpid()) for u, p in apps):
            if i not in seen_foreign:
                print(f"card {i}: a process from outside the queue; starting nothing more there", flush=True)
            seen_foreign.add(i)
    return {i: dict(free_gb=float(smi("-i", i, "--query-gpu=memory.free")[0][0]) / 1024, foreign=i in seen_foreign)
            for i in ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    for flag, default in (("per-card", 3), ("vram-sp", 14.0), ("vram-c", 4.0), ("keep-free", 10.0), ("cores", 6),
                          ("max-cores", 32), ("ram", 8.0), ("max-ram", 100.0), ("max-load", 80.0), ("tick", 60)):
        ap.add_argument(f"--{flag}", type=type(default), default=default)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[:2]
    queue, running, seen, tries, failed = jobs(), {}, set(), {}, []
    while queue or running:
        for job, (proc, card, log) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[job]
            log.close()
            print(f"{'done' if proc.returncode == 0 else f'FAILED {proc.returncode}'} {job}", flush=True)
            if proc.returncode:
                if tries[job] < 2:
                    queue.insert(0, job)
                else:
                    failed.append(job)
        if queue:
            cards = look(ids, seen)
            kind, name, seed = job = queue[0]
            card = pick_card(kind, cards, [(j[0], v[1]) for j, v in running.items()], os.getloadavg()[0], a)
            if card is not None:
                queue.pop(0)
                if (out / "eval" / f"{name}_s{seed}.json").exists():
                    continue
                tries[job] = tries.get(job, 0) + 1
                log = open(out / "logs" / f"{name}_s{seed}.log", "a")
                proc = subprocess.Popen(["nice", "-n", "10", "bash", str(ROOT / "scripts/t7833_job.sh"), str(out),
                                         kind, name, str(seed)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=card),
                                        stdout=log, stderr=subprocess.STDOUT)
                running[job] = (proc, card, log)
                print(f"start {job} on card {card}", flush=True)
            elif not running and all(v["foreign"] for v in cards.values()):
                raise SystemExit("every card has another group's job: stopping, run again later")
        time.sleep(a.tick)
    if failed:
        raise SystemExit(f"failed twice: {failed}")
    (out / "done").touch()


if __name__ == "__main__":
    main()

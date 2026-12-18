"""Cue recall, version 2: exact leak checks, then a placebo gate with a harm margin (results/cue_recall_v2/PREREG.md).

Version 1 (scripts/cue_recall.py on branch judea/recall-cue, dc4dc72) adds a cue to the decision-0 input of recorded
games and asks whether a core can read it back later. It was ruled invalid because the memoryless core read 27.0%
[25.4, 28.65] at decision 1. That verdict stands.

  leak   For the original 2,000 games and the fresh ones: every input after decision 0 is byte-identical with and
         without the cue, and so is the memoryless core's state at every probed decision after 0. Identical states
         can't carry the cue, so this is an exact test with no false alarms.
  probe  Every saved net is probed on fresh games. Verdicts follow the prereg.

  python scripts/cue_recall_v2.py leak  --runs runs/memory --workers 3 --out out/leak.json
  python scripts/cue_recall_v2.py probe --runs runs/memory --workers 3 --leak out/leak.json --out out/probe.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import placebo_gate as P  # noqa: E402

AT = (0, 1, 60, 120, 239)
LATE = (60, 120, 239)
OLD = dict(first=0, games=2000, cue_seed=0)                  # version 1's games and cue
FRESH = dict(first=1_000_000, games=10_000, cue_seed=7585)   # engine seeds 1,050,000-1,059,999
SEEDS = (0, 1, 2)
MEMORY = ("mingru", "gru")
CHANCE, MARGIN, SHOWN = 25.0, 3.0, 40.0


# ---- pure core ----

def add_cue(X, seed):
    """X [G, T, D] -> (cued copy, cue per game). Same recipe as version 1: one fixed direction per cue value, scaled
    to the mean decision-0 input norm, added at decision 0 only."""
    rng = np.random.default_rng(seed)
    cue = rng.integers(0, 4, size=len(X))
    U = rng.standard_normal((4, X.shape[-1])).astype(np.float32)
    U *= float(np.linalg.norm(X[:, 0], axis=1).mean()) / np.linalg.norm(U, axis=1, keepdims=True)
    Xc = X.copy()
    Xc[:, 0] += U[cue]
    return Xc, cue


def same_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def leak_report(X, Xc, state, at=AT):
    """state(X, t) -> the memoryless core's state at decision t. The cue must show at 0 and nowhere later."""
    late = [t for t in at if t >= 1]
    out = dict(games=len(X), inputs_after_0_identical=same_bytes(X[:, 1:], Xc[:, 1:]),
               every_game_cued_at_0=bool((X[:, 0] != Xc[:, 0]).any(axis=1).all()),
               none_state_identical={str(t): same_bytes(state(X, t), state(Xc, t)) for t in late})
    out["clean"] = bool(out["inputs_after_0_identical"] and out["every_game_cued_at_0"]
                        and all(out["none_state_identical"].values()))
    return out


def verdicts(correct, leak_clean):
    """correct: {"none/s0": {t: [0 or 100 per game]}, ...} -> placebo gate, positive control and one verdict per cell."""
    need = {f"{a}/s{s}" for a in ("none",) + MEMORY for s in SEEDS}
    if not need <= set(correct):
        raise ValueError(f"missing nets: {sorted(need - set(correct))}")
    checks = {f"none/s{s}@{t}": dict(values=correct[f"none/s{s}"][t], null=CHANCE)
              for s in SEEDS for t in AT if t >= 1}
    g = P.gate(checks, MARGIN, planned=len(SEEDS) * (len(AT) - 1))
    shown = {n: float(np.mean(correct[n][0])) for n in sorted(need)}
    control = all(v > SHOWN for v in shown.values())
    outcome = "fail" if not (leak_clean and control) else g["outcome"]
    k = len(MEMORY) * len(LATE) * len(SEEDS)
    cells = {}
    for a in MEMORY:
        for t in LATE:
            ci = [P.interval(correct[f"{a}/s{s}"][t], CHANCE, k) for s in SEEDS]
            v = ("carries the cue" if all(lo > MARGIN for lo, _ in ci) else
                 "does not carry the cue" if all(hi < MARGIN for _, hi in ci) else "unresolved")
            cells[f"{a}@{t}"] = dict(acc=[float(np.mean(correct[f"{a}/s{s}"][t])) for s in SEEDS],
                                     ci=[[lo + CHANCE, hi + CHANCE] for lo, hi in ci], verdict=P.bind(v, outcome))
    return dict(gate=outcome, placebo=g, leak_clean=bool(leak_clean), positive_control=dict(ok=control, acc=shown),
                cells=cells)


# ---- shell ----

def record(ckpt, first, games, workers):
    from multiprocessing import Pool
    from common_probe import record_chunk
    with Pool(workers) as pool:
        out = pool.map(record_chunk, [(ckpt, list(range(first + w, first + games, workers))) for w in range(workers)])
    got = sorted((g for c in out for g in c), key=lambda g: g[0])
    if [g[0] for g in got] != list(range(first, first + games)) or {len(g[2]) for g in got} != {max(AT) + 1}:
        raise SystemExit("recorded games are missing or differ in length")
    return np.stack([g[2] for g in got])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["leak", "probe"])
    ap.add_argument("--runs", default="runs/memory")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--leak", help="output of the leak step (probe only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists, the sealed evaluation runs once")
    import torch
    from common_probe import last_hidden
    from figgie.rl.policy import ActorCritic, load_net
    from provenance import provenance
    torch.set_num_threads(a.workers)
    t0, runs = time.time(), Path(a.runs)
    none0 = load_net(str(runs / "none_s0/final.pt"))
    if a.cmd == "leak":
        res = {}
        for name, b in (("original", OLD), ("fresh", FRESH)):
            X = record(str(runs / "none_s0/final.pt"), b["first"], b["games"], a.workers)
            Xc, _ = add_cue(X, b["cue_seed"])
            res[name] = leak_report(X, Xc, lambda x, t: last_hidden(none0, x[:, :t + 1]))
            print(name, res[name], flush=True)
        res["clean"] = all(res[n]["clean"] for n in ("original", "fresh"))
    else:
        from controlled_probe_v2 import correct, probe
        leak = json.loads(Path(a.leak).read_text())
        X = record(str(runs / "none_s0/final.pt"), FRESH["first"], FRESH["games"], a.workers)
        Xc, cue = add_cue(X, FRESH["cue_seed"])
        nets = {f"{arch}/s{s}": load_net(str(runs / f"{arch}_s{s}/final.pt")) for arch in ("none",) + MEMORY for s in SEEDS}
        for arch in MEMORY:
            for s in SEEDS:
                torch.manual_seed(s)
                nets[f"{arch}/random{s}"] = ActorCritic(arch, obs_dim=X.shape[-1], window=128).eval()
        got = {}
        for n, net in nets.items():
            got[n] = {t: (100 * correct(probe(last_hidden(net, Xc[:, :t + 1]), cue), cue)).tolist() for t in AT}
            print(n, {t: round(float(np.mean(v)), 1) for t, v in got[n].items()}, flush=True)
        res = verdicts(got, leak["clean"])
        res["random_init_acc"] = {n: {t: float(np.mean(v)) for t, v in d.items()} for n, d in got.items() if "random" in n}
    res.update(seconds=round(time.time() - t0, 1), _provenance=provenance(script="scripts/cue_recall_v2.py"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(a.out, res.get("clean", res.get("gate")), res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()

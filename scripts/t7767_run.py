"""T-7767 runner: train four arms to saturation and measure them from saved snapshots. Compute box only, never wsl2.

  python scripts/t7767_run.py train --arm oracle --seed 401 --out OUT
  python scripts/t7767_run.py follow --out OUT --procs 12 --by 2026-12-23T06:00     evaluate beside or after training
  python scripts/t7767_run.py follow --out OUT --procs 12 --final                   the analysis at 6000 updates

Training only writes a weight snapshot every 250 updates. Everything else is computed from those files, so a killed command
is simply run again. latest.pt holds weights, Adam state and RNG every 50 updates. No evaluation profit is printed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7767_core as C  # noqa: E402
from t7766_run import REF, play_recorded, sha, stamp, write  # noqa: E402

MANIFEST = ROOT / "results/t7767/manifest.json"
SMOKE_ARGS = dict(updates=4, envs=8, steps=32)


def check_inputs():
    for f, h in json.loads(MANIFEST.read_text())["files"].items():
        if not (ROOT / f).exists() or sha(ROOT / f) != h["sha256"]:
            raise SystemExit(f"refusing to run: {f} is missing or is not the file in the manifest")


def snap(run, u):
    return run / f"snaps/u{u}.pt"


def clean_log(path, upto):
    """Drop a torn last line and the updates a resume will repeat. Returns the kept rows."""
    rows = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r["update"] <= upto:
            rows[r["update"]] = r
    keep = [rows[k] for k in sorted(rows)]
    if path.exists():
        tmp = Path(f"{path}.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        tmp.replace(path)
    return keep


def cmd_train(a):
    import neon_e2b_train_eval as N
    import t5894_ladder as L
    prov = stamp()
    check_inputs()
    run = Path(a.out).resolve() / "train" / f"{a.arm}_s{a.seed}"
    if (run / "result.json").exists():
        return print(f"done {run.name}")
    (run / "snaps").mkdir(parents=True, exist_ok=True)
    first = run / "provenance.json"
    old = json.loads(first.read_text()) if first.exists() else None
    if old and old["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to resume {run.name}: it started on another commit")
    size = SMOKE_ARGS if a.smoke else dict(updates=a.smoke_updates or C.UPDATES, envs=64, steps=256)
    every = 2 if a.smoke else C.EVERY
    write(first, dict(prov, smoke=bool(a.smoke or a.smoke_updates), hosts=(old or {}).get("hosts", []) + [prov["host"]], **size))
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    init = run / "init.pt"
    if not init.exists():
        torch.manual_seed(a.seed)
        L.init_ckpt(a.arm, C.HIDDEN, init, "tclean")
    latest = run / "latest.pt"
    clean_log(run / "train_log.jsonl", int(torch.load(latest, map_location="cpu", weights_only=False)["update"]) if latest.exists() else 0)

    def hook(net, upd, row):
        if upd % every:
            return
        f = snap(run, upd)
        torch.save(dict(config=net.config, state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()}), f"{f}.tmp")
        os.replace(f"{f}.tmp", f)
    meta = N.train_arm_seed(a.arm, a.seed, L.FLOW[a.arm], str(init), run, p_sp=0.0, procs=a.procs, heur="tclean", batched_opps=True,
                            device="cuda" if torch.cuda.is_available() else "cpu", snap_every=10 ** 9, on_update=hook,
                            fresh_on_resume=True, rs_parent_dir=run, track="tsinghua/figgie/t7767",
                            rs_name=f"t7767-{a.arm}-s{a.seed}", kb_post="tsinghua/figgie/saturation-kl-drift", **size)
    write(run / "result.json", dict(arm=a.arm, seed=a.seed, resumed_count=meta["resumed_count"], final_sha256=sha(run / "final.pt")))
    print(f"done {run.name}", flush=True)


# ---------------------------------------------------------------- follower
def progress(run):
    """Latest update with a snapshot, or 0."""
    return max([int(p.stem[1:]) for p in (run / "snaps").glob("u*.pt")], default=0)


def eval_file(out, prov, run, upd, kind, table, deals, procs, smoke):
    """One checkpoint on one table. Never repeats finished work."""
    import neon_e2b_train_eval as N
    f = out / "eval" / f"{run.name}_u{upd}_{kind}_{table}.json"
    if f.exists():
        return False
    trained = json.loads((run / "provenance.json").read_text())
    if trained["commit"] != prov["commit"] or trained["smoke"] != smoke:
        raise SystemExit(f"refusing to evaluate {run.name}: another commit or size")
    ck, t0 = snap(run, upd), time.time()
    use = ck
    if kind == "placebo":                      # the same network, shown one random suit per game instead of the goal
        d = torch.load(ck, map_location="cpu", weights_only=True)
        if d["config"]["feat"] != "oracle":
            raise SystemExit("the placebo is only defined for the oracle")
        d["config"]["feat"] = "oracle_placebo"
        use = out / "eval" / f".{run.name}_u{upd}_placebo.pt"
        torch.save(d, use)
    random.seed(deals[0])                      # workers fork, so the placebo's suits are reproducible for a given procs
    prof = N.eval_ckpt_on_table(str(use), table, REF, deals, procs).tolist()
    res = dict(run=run.name, arm=trained_arm(run), seed=int(run.name[-3:]), update=upd, kind=kind, table=table, deals=[deals[0], len(deals)],
               smoke=smoke, ckpt_sha256=sha(ck), provenance=prov, procs=procs, seconds=round(time.time() - t0, 1), profit=prof)
    if kind == "primary":                      # A/A control: the same checkpoint on the same deals must repeat exactly
        k = min(8, len(deals))
        again = N.eval_ckpt_on_table(str(use), table, REF, deals[:k], min(k, procs)).tolist()
        res["repeat"] = [sum(x == y for x, y in zip(again, prof)), k]
    if use != ck:
        use.unlink()
    write(f, res)
    print(f"wrote {f.name} {res['seconds']}s", flush=True)
    return True


def trained_arm(run):
    return run.name.rsplit("_s", 1)[0]


def record_bank(ckpt, deals, table="T_clean_rs"):
    """Every state and mask that this greedy policy meets on the bank deals: tensors [T, games, .]."""
    from figgie.rl.policy import load_net
    xs, ms = [], []
    for _, rows in play_recorded(load_net(ckpt), table, deals, lambda o, x, m: (x.copy(), m.copy())):
        xs.append(np.stack([r[0] for r in rows]))
        ms.append(np.stack([r[1] for r in rows]))
    T = min(map(len, xs))
    return torch.from_numpy(np.stack([x[:T] for x in xs], 1)), torch.from_numpy(np.stack([m[:T] for m in ms], 1))


@torch.no_grad()
def log_probs(ckpt, bank):
    from figgie.rl.policy import load_net
    net, (x, m) = load_net(ckpt), bank
    lg = net.unroll(x, net.init_state(x.shape[1], "cpu"), m, torch.zeros(x.shape[:2]))[0]
    return torch.log_softmax(lg.double(), -1)


def mean_kl(p, q):
    """Mean over decisions of KL(p || q), from log-probabilities. An illegal move has probability 0 in both."""
    return float((p.exp() * (p - q)).sum(-1).mean())


def probe(out, prov, seeds, arm, upto, every, smoke):
    """KL between the snapshots of one arm on fixed states, the other seed as a yardstick, and a bank from the last policy."""
    f = out / "probe" / f"{arm}_u{upto}.json"
    if f.exists():
        return
    torch.set_num_threads(1)
    lo, n = (C.SMOKE_DEALS, 2) if smoke else C.BANK_DEALS
    deals, us = range(lo, lo + n), list(range(0, upto + 1, every))
    runs = {s: out / "train" / f"{arm}_s{s}" for s in seeds}
    banks = {s: record_bank(snap(r, 0), deals) for s, r in runs.items()}
    if len({b[0].numpy().tobytes() for b in banks.values()}) != 1:
        raise SystemExit(f"INVALID {arm}: the seeds do not start from the same policy")
    bank = banks[seeds[0]]
    lp = {s: {u: log_probs(snap(r, u), bank) for u in us} for s, r in runs.items()}
    res = dict(arm=arm, upto=upto, smoke=smoke, provenance=prov, bank=dict(deals=[lo, n], decisions=int(bank[0].shape[0]) * n), runs={})
    for s, r in runs.items():
        late = record_bank(snap(r, upto), deals)
        lq = {u: log_probs(snap(r, u), late) for u in us[-3:]}
        res["runs"][str(s)] = dict(
            kl=[[a, b, mean_kl(lp[s][a], lp[s][b])] for a in us for b in us if a > b],
            late_kl=[[upto, u, mean_kl(lq[upto], lq[u])] for u in us[-3:-1]],
            self_kl=mean_kl(lp[s][upto], log_probs(snap(r, upto), bank)),
            bank_entropy=[[u, float(-(lp[s][u].exp() * lp[s][u].clamp_min(-50)).sum(-1).mean())] for u in us],
            sha={str(u): sha(snap(r, u)) for u in us})
    if len(seeds) > 1:
        a, b = seeds[:2]
        res["cross_seed_kl"] = [[u, mean_kl(lp[a][u], lp[b][u])] for u in us]
    write(f, res)
    print(f"wrote {f.name}", flush=True)


def cmd_follow(a):
    prov = stamp()
    check_inputs()
    out = Path(a.out).resolve()
    for d in ("eval", "probe"):
        (out / d).mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    seeds = [C.SEEDS[0]] if a.smoke else list(C.SEEDS)
    runs = [out / "train" / f"{m}_s{s}" for m in C.ARMS for s in seeds]
    every, start, cap = (2, 2, 4) if a.smoke else (C.EVERY, C.START, C.UPDATES if a.final else C.INTERIM_MAX)
    n_curve, hfile = (4, out / "horizon_smoke.json") if a.smoke else (C.CURVE_DEALS[1], out / "horizon.json")
    lo = C.SMOKE_DEALS if a.smoke else C.CURVE_DEALS[0]
    by = dt.datetime.fromisoformat(a.by).replace(tzinfo=dt.timezone.utc) if a.by else None

    def primary(run, u):
        deals = list(range(C.SMOKE_DEALS, C.SMOKE_DEALS + 4)) if a.smoke else C.eval_deals(int(run.name[-3:]))
        did = [eval_file(out, prov, run, u, "primary", t, deals, a.procs, a.smoke) for t in C.TABLES]
        if trained_arm(run) == "oracle":
            did.append(eval_file(out, prov, run, u, "placebo", "T_clean_rs", deals, a.procs, a.smoke))
        return any(did)
    while True:
        got = [progress(r) for r in runs]
        if a.final:
            H = cap if min(got) >= cap else 0
        elif hfile.exists():
            H = json.loads(hfile.read_text())["horizon"]
        else:
            H = cap if min(got) >= cap else 0
            now = dt.datetime.now(dt.timezone.utc)
            if not H and by and now >= by and C.horizon(got) >= C.INTERIM_MIN:
                H = C.horizon(got)
            if H:
                write(hfile, dict(horizon=H, progress=got, at=now.isoformat(), provenance=prov))
        if H:                                   # the sealed comparison first, then the curves
            for u in sorted({start, C.INTERIM_MAX, H} if a.final else {start, H}):
                for r in runs:
                    primary(r, u)
            for m in C.ARMS:
                probe(out, prov, seeds, m, H, every, a.smoke)
        busy = False
        for r, g in zip(runs, got):
            if g >= start and not H:
                busy |= primary(r, start)
        if not busy:
            todo = [(u, r) for r, g in zip(runs, got) for u in range(0, min(g, H or cap) + 1, every)]
            for u, r in sorted(todo, key=lambda x: (x[0], x[1].name)):
                if eval_file(out, prov, r, u, "curve", "T_clean_rs", list(range(lo, lo + n_curve)), a.procs, a.smoke):
                    busy = True
                    if not H:
                        break                   # look again whether something more urgent is ready
            if H:
                print(f"follow done at {H}", flush=True)
                return
        if not busy:
            time.sleep(60)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--arm", required=True, choices=C.ARMS)
    p.add_argument("--seed", type=int, required=True, choices=C.SEEDS)
    p.add_argument("--smoke-updates", type=int, default=0, help="full-size updates to time, then stop")
    p.set_defaults(fn=cmd_train)
    q = sub.add_parser("follow")
    q.add_argument("--by", help="UTC time after which the largest common snapshot becomes the interim horizon")
    q.add_argument("--final", action="store_true")
    q.set_defaults(fn=cmd_follow)
    for x in (p, q):
        x.add_argument("--out", required=True)
        x.add_argument("--procs", type=int, default=1)
        x.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

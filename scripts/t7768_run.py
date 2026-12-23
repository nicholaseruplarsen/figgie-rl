"""T-7768 runner: world-model-augmented Slots and Hypernet. Compute box only, never wsl2.

  python scripts/t7768_run.py train --arm slots_wm --seed 301 --out OUT [--smoke | --smoke-updates N]
  python scripts/t7768_run.py eval --model slots_wm --seed 301 --bases CKPTS --out OUT
  python scripts/t7768_run.py wmcheck --arm slots_wm --seed 301 --out OUT

CKPTS holds {slot_pool,m2_pool}_h512_s{seed}/final.pt. checkpoints/t5894/bc_h512_tclean.pt must exist. All are checked by
sha256. Finished steps are skipped, so a preempted command is simply run again. No eval profit is printed."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7766_run as R  # noqa: E402
import t7768_core as C  # noqa: E402

BC_SHA = "7e568c7f24e87f9c08dcce1069b98583183737a6ded7c8dc810bbf67dbf1f17b"


def make_init(arm, seed, path):
    """The comparator's own initial weights plus a fresh world model."""
    import t5894_ladder as L
    from figgie.rl.policy import load_net, save
    from figgie.rl.world_model import WorldModelActorCritic
    if R.sha(L.bc_path(C.HIDDEN, "tclean")) != BC_SHA:
        raise SystemExit("refusing to run: the BC initialisation is not the comparators' one")
    L.init_ckpt(C.ARMS[arm][0], C.HIDDEN, path, "tclean")
    torch.manual_seed(seed)
    save(WorldModelActorCritic.from_base(load_net(path)), str(path))
    return L.FLOW[C.ARMS[arm][0]]


def cmd_train(a):
    import neon_e2b_train_eval as N
    from figgie.rl.world_model import AuxLoss
    prov = R.stamp()
    run = Path(a.out).resolve() / "train" / f"{a.arm}_s{a.seed}"
    if (run / "result.json").exists():
        return print(f"done {run.name}")
    run.mkdir(parents=True, exist_ok=True)
    first = run / "provenance.json"
    if first.exists() and json.loads(first.read_text())["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to resume {run.name}: it started on another commit")
    R.write(first, prov)
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    init = run / "init.pt"
    flow = make_init(a.arm, a.seed, init)
    upd, envs, steps, every, bank, crn = (4, 8, 32, 2, 2, 4) if a.smoke else (C.UPDATES, C.ENVS, C.STEPS, R.C.EVERY, R.C.BANK_DEALS[1], R.C.CRN_DEALS[1])
    if a.smoke_updates:
        upd = a.smoke_updates
    hook = R.Saturation(init, run, a.procs, bank, crn, every)
    # every argument the comparators were trained with, plus the hook and the auxiliary loss
    meta = N.train_arm_seed(a.arm, a.seed, flow, str(init), run, updates=upd, envs=envs, steps=steps, p_sp=0.0, procs=a.procs,
                            device="cuda" if torch.cuda.is_available() else "cpu", heur="tclean", batched_opps=True, on_update=hook,
                            aux=AuxLoss(a.seed, C.COEF, C.ARMS[a.arm][1]), rs_parent_dir=run, track="tsinghua/figgie/t7768",
                            rs_name=f"t7768-{a.arm}-s{a.seed}", kb_post="tsinghua/figgie/world-model-ood")
    rows = {r["update"]: r for r in map(json.loads, open(run / "train_log.jsonl"))}      # a resume may repeat updates
    evals = [json.loads(p.read_text()) for p in (run / "sat").glob("eval_u*.json")]
    R.write(run / "result.json", dict(arm=a.arm, seed=a.seed, smoke=bool(a.smoke or a.smoke_updates), updates=upd, envs=envs, steps=steps,
                                      provenance=prov, seconds=meta["seconds"], resumed=meta["resumed"], final_sha256=R.sha(run / "final.pt"),
                                      train=[rows[k] for k in sorted(rows)], evals=sorted(evals, key=lambda e: e["update"])))
    for p in [run / "latest.pt", run / "snap_mid.pt", *(run / "sat").glob("logp_*.pt")]:
        p.unlink(missing_ok=True)
    print(f"done {run.name} {meta['seconds']}s", flush=True)


def trained(out, arm, seed, smoke, prov):
    run = Path(out).resolve() / "train" / f"{arm}_s{seed}"
    tr, pt = json.loads((run / "result.json").read_text()), run / "final.pt"
    if R.sha(pt) != tr["final_sha256"] or tr["smoke"] != smoke or tr["provenance"]["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to evaluate {run.name}: its checkpoint, size or commit does not match")
    return pt


def cmd_eval(a):
    import neon_e2b_train_eval as N
    from figgie.rl.policy import load_net, save
    from figgie.rl.world_model import PLAN
    prov = R.stamp()
    out = Path(a.out).resolve() / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.model}_s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    os.chdir(ROOT)
    res = dict(model=a.model, seed=a.seed, smoke=a.smoke, provenance=prov)
    if a.model in ("slot_pool", "m2_pool"):
        pt = R.base_path(a.bases, a.model, a.seed)
        m = json.loads(R.MANIFEST.read_text())["checkpoints"][pt.parent.name]
        lo, n = m["parity_deals"]
        again = N.eval_ckpt_on_table(str(pt), "T_clean_rs", R.REF, list(range(lo, lo + n)), a.procs).tolist()
        res["parity"] = [sum(x == y for x, y in zip(again, m["parity_T_clean_rs"])), n]
    else:
        pt = trained(a.out, C.PLANS.get(a.model, a.model), a.seed, a.smoke, prov)
    res["ckpt_sha256"], play = R.sha(pt), pt
    if a.model in C.PLANS:
        net = load_net(pt)
        net.config["plan"] = res["plan"] = PLAN
        play = out / f"{a.model}_s{a.seed}.pt"
        save(net, str(play))
    base = C.SMOKE_BASE - 10_000 * (a.seed % 100) if a.smoke else C.EVAL_BASE
    res.update(base=base, profit={
        t: N.eval_ckpt_on_table(str(play), t, R.REF, C.eval_deals(a.seed, t, base)[:4 if a.smoke else None], a.procs).tolist() for t in C.TABLES})
    if play != pt:
        play.unlink()
    R.write(f, res)
    print(f"wrote {f.name}" + (f" parity {res['parity']}" if "parity" in res else ""), flush=True)


@torch.no_grad()
def horizon_skill(net, games):
    """Skill of the trained world model over predicting no change, by horizon: 1 - sum (y - yhat)^2 / sum y^2 in
    normalised units. games: [(x [T, D], mask [T, A])] of the net's own greedy play."""
    from figgie.rl.world_model import MARKET_IDX, make_targets
    K, G = net.wm.horizon, dict(quotes=slice(0, 32), prints=slice(32, 40), flow=slice(40, 52))
    assert len(MARKET_IDX) == 52
    err, tot = {g: torch.zeros(K) for g in G}, {g: torch.zeros(K) for g in G}
    le = lt = 0.0
    for x, m in games:
        x, m = torch.from_numpy(x).unsqueeze(1), torch.from_numpy(m).unsqueeze(1)
        T = len(x)
        a = net.unroll(x, net.init_state(1), m, torch.zeros(T, 1))[0].argmax(-1)
        z = net.last_z
        tg = make_targets(x, z, torch.zeros(T, 1), torch.zeros(T, 1), K)
        po, _, pl = net.wm(z[:, 0], a[:, 0])
        ok = tg["ok_obs"][:, 0].unsqueeze(-1)
        y = tg["obs"][:, 0] / net.wm.obs_sd
        for g, sl in G.items():
            err[g] += ((y - po)[..., sl] ** 2 * ok).sum((0, 2))
            tot[g] += (y[..., sl] ** 2 * ok).sum((0, 2))
        ok, y = tg["ok_lat"][:, 0], tg["lat"][:, 0] / net.wm.lat_sd
        le, lt = le + float(((y - pl)[ok] ** 2).sum()), lt + float((y[ok] ** 2).sum())
    return dict(**{g: (1 - err[g] / tot[g].clamp_min(1e-9)).tolist() for g in G}, latent=1 - le / max(lt, 1e-9))


def cmd_wmcheck(a):
    """Does the dynamics model itself carry over to opponents it never saw? Development deals, no profit recorded."""
    from figgie.rl.policy import load_net
    prov = R.stamp()
    out = Path(a.out).resolve() / "wmcheck"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.arm}_s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    os.chdir(ROOT)
    torch.set_num_threads(1)
    net = load_net(trained(a.out, a.arm, a.seed, a.smoke, prov))
    lo, n = (C.SMOKE_BASE, 2) if a.smoke else (C.WMCHECK_DEALS[0] + 1000 * (a.seed % 100 - 1), C.WMCHECK_DEALS[1])
    res = {}
    for t in C.TABLES:
        games = [tuple(np.stack(v) for v in zip(*rows)) for _, rows in
                 R.play_recorded(net, t, range(lo, lo + n), lambda o, x, m: (x.copy(), m.copy()))]
        res[t] = horizon_skill(net, games)
    R.write(f, dict(arm=a.arm, seed=a.seed, smoke=a.smoke, deals=[lo, n], provenance=prov, tables=res))
    print(f"wrote {f.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval), ("wmcheck", cmd_wmcheck)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--seed", type=int, required=True, choices=C.SEEDS)
        p.add_argument("--out", required=True)
        p.add_argument("--procs", type=int, default=1)
        p.add_argument("--smoke", action="store_true", help="tiny sizes on the smoke deals")
        if name == "eval":
            p.add_argument("--model", required=True, choices=C.MODELS)
            p.add_argument("--bases", required=True)
        else:
            p.add_argument("--arm", required=True, choices=list(C.ARMS))
        if name == "train":
            p.add_argument("--smoke-updates", type=int, default=0, help="full-size updates to time, then stop")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

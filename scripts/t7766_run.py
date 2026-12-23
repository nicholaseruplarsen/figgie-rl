"""T-7766 runner: frozen Valuation Slots + gated residual belief head. Compute box only, never wsl2.

  python scripts/t7766_run.py train --arm gated --seed 301 --bases CKPTS --out OUT [--smoke]
  python scripts/t7766_run.py eval --model gated --seed 301 --bases CKPTS --out OUT
  python scripts/t7766_run.py goalblind --seed 301 --bases CKPTS --out OUT

CKPTS holds {slot_pool,m2_pool}_h512_s{seed}/final.pt. Their sha256 must match results/t7766/manifest.json. Finished
steps are skipped, so a preempted command is simply run again. No eval profit is printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7766_core as C  # noqa: E402
from t5894_prov import provenance, provenance_problem, tree_hash  # noqa: E402

REF = str(ROOT / "checkpoints/ppo_v2.pt")
MANIFEST = ROOT / "results/t7766/manifest.json"
GATE_DEALS = (2_520_250, 750)      # AMENDMENT_1: fresh deals after the first gate's 250. Replaces C.GOALBLIND_DEALS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, obj):
    """Atomic, so a killed run never leaves half a result that a rerun would skip."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def stamp():
    p = provenance()
    bad = provenance_problem(p, tree_hash(ROOT))
    if bad:
        raise SystemExit(f"refusing to run: {bad}")
    return dict(commit=p["commit"], tree_hash=p["tree_hash"], host=socket.gethostname(), torch=torch.__version__)


def base_path(bases, model, seed):
    """The verified comparator checkpoint."""
    m = json.loads(MANIFEST.read_text())
    if sha(ROOT / C.POOL_ENC) != m["encoder_sha256"]:
        raise SystemExit("refusing to run: the belief encoder is not the one in the manifest")
    p = Path(bases).resolve() / f"{model}_h512_s{seed}" / "final.pt"
    if sha(p) != m["checkpoints"][p.parent.name]["sha256"]:
        raise SystemExit(f"refusing to run: {p} is not the checkpoint in the manifest")
    return p


def make_init(arm, seed, bases, path):
    from figgie.rl.features import obs_dim
    from figgie.rl.neon_e2b_feats import SLOT_IDX
    from figgie.rl.policy import FrozenSlotsGatedHypernet, load_net, save
    feat, gate, where = C.ARMS[arm]
    idx = SLOT_IDX if where == "base" else list(range(85, 101))
    base = load_net(base_path(bases, "slot_pool", seed))
    save(FrozenSlotsGatedHypernet.from_base(base, idx, gate, feat=feat, obs_dim=obs_dim(feat)), str(path))


def play_recorded(net, table, deals, watch):
    """Greedy net as EGO on each deal. watch(obs, features, mask) runs at every EGO decision. Yields (goal, [watch])."""
    from figgie.actions import legal_mask
    from figgie.agents.registry import make as make_agent
    from figgie.engine import play
    from figgie.rl.neon_belief import load_ppo_cached
    from figgie.rl.policy import PolicyAgent
    from neon_e2b_train_eval import seat_table

    class Rec(PolicyAgent):
        def reset(self, obs):
            super().reset(obs)
            f, self.rows, rows = self.feat, [], []
            self.rows = rows

            def seen(o):
                x = f(o)
                rows.append(watch(o, x, legal_mask(o)))
                return x
            self.feat = seen
    for g in deals:
        seats, agents = seat_table(table, g), []
        for i, n in enumerate(seats):
            if n == "EGO":
                agents.append(Rec(net, deterministic=True, seed=g * 10 + i))
            elif n == "PPO_REF":
                agents.append(PolicyAgent(load_ppo_cached(REF), deterministic=False, seed=g * 10 + i))
            else:
                agents.append(make_agent(n, seed=g * 10 + i))
        res = play(agents, seed=1_000_000 + g)
        yield int(res.game.goal), agents[seats.index("EGO")].rows


class Saturation:
    """on_update hook: KL drift on a fixed state bank every 50 updates, a greedy CRN eval every C.EVERY updates."""

    def __init__(self, init, run_dir, procs, n_bank, n_crn, every):
        from figgie.rl.policy import load_net
        self.dir, self.procs, self.n_crn, self.every = run_dir, procs, n_crn, every
        net, xs, ms = load_net(init), [], []
        torch.set_num_threads(1)
        lo = C.BANK_DEALS[0]
        for _, rows in play_recorded(net, "T_clean_rs", range(lo, lo + n_bank), lambda o, x, m: (x.copy(), m.copy())):
            xs.append(np.stack([r[0] for r in rows]))
            ms.append(np.stack([r[1] for r in rows]))
        T = min(len(x) for x in xs)
        self.x = torch.from_numpy(np.stack([x[:T] for x in xs], 1))            # [T, deals, D]
        self.m = torch.from_numpy(np.stack([m[:T] for m in ms], 1))
        (run_dir / "sat").mkdir(exist_ok=True)

    @torch.no_grad()
    def logp(self, net):
        dev = next(net.parameters()).device
        x, m = self.x.to(dev), self.m.to(dev)
        B = x.shape[1]
        lg = net.unroll(x, net.init_state(B, dev), m, torch.zeros(x.shape[:2], device=dev))[0]
        return torch.log_softmax(lg, -1).cpu()

    def drift(self, lp, upd, gap):
        prev = self.dir / f"sat/logp_u{upd - gap}.pt"
        if upd < gap or not prev.exists():
            return None
        q = torch.load(prev, map_location="cpu", weights_only=True)
        return float((lp.exp() * (lp - q)).sum(-1).mean())

    def __call__(self, net, upd, row):
        import neon_e2b_train_eval as N
        from figgie.rl.policy import save
        short = max(1, self.every // 5)
        if upd % short:
            return
        lp = self.logp(net)
        torch.save(lp, self.dir / f"sat/logp_u{upd}.pt")
        if row is not None:
            row["bank_kl50"], row["bank_ent"] = self.drift(lp, upd, short), float(-(lp.exp() * lp.clamp_min(-50)).sum(-1).mean())
        if upd % self.every:
            (self.dir / f"sat/logp_u{upd - short}.pt").unlink(missing_ok=True) if (upd - short) % self.every else None
            return
        ck = self.dir / f"sat/net_u{upd}.pt"
        torch.save(dict(config=net.config, state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()}), ck)
        lo = C.CRN_DEALS[0]
        prof = N.eval_ckpt_on_table(str(ck), "T_clean_rs", REF, list(range(lo, lo + self.n_crn)), self.procs)
        ck.unlink()
        r = row or {}
        write(self.dir / f"sat/eval_u{upd}.json", dict(update=upd, kl=self.drift(lp, upd, self.every), deals=prof.tolist(),
                                                       ent=r.get("ent"), vf=r.get("vf"), ev=r.get("ev")))


def cmd_train(a):
    import neon_e2b_train_eval as N
    prov = stamp()
    run = Path(a.out).resolve() / "train" / f"{a.arm}_s{a.seed}"
    if (run / "result.json").exists():
        return print(f"done {run.name}")
    run.mkdir(parents=True, exist_ok=True)
    first = run / "provenance.json"
    if first.exists() and json.loads(first.read_text())["commit"] != prov["commit"]:
        raise SystemExit(f"refusing to resume {run.name}: it started on another commit")
    write(first, prov)
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    init = run / "init.pt"
    make_init(a.arm, a.seed, a.bases, init)
    upd, envs, steps, every, bank, crn = (4, 8, 32, 2, 2, 4) if a.smoke else (1000, 64, 256, C.EVERY, *[d[1] for d in (C.BANK_DEALS, C.CRN_DEALS)])
    if a.smoke_updates:
        upd, envs, steps = a.smoke_updates, 64, 256
    hook = Saturation(init, run, a.procs, bank, crn, every)
    meta = N.train_arm_seed(a.arm, a.seed, C.ARMS[a.arm][0], str(init), run, updates=upd, envs=envs, steps=steps, p_sp=0.0,
                            procs=a.procs, device="cuda" if torch.cuda.is_available() else "cpu", heur="tclean",
                            snap_every=10 ** 9, on_update=hook, rs_parent_dir=run, track="tsinghua/figgie/t7766",
                            rs_name=f"t7766-{a.arm}-s{a.seed}", kb_post="tsinghua/figgie/frozen-slots-gated-hypernet")
    from figgie.rl.policy import load_net
    b, f = load_net(base_path(a.bases, "slot_pool", a.seed)).state_dict(), load_net(run / "final.pt").state_dict()
    if not all(torch.equal(v, f[k]) for k, v in b.items()):
        raise SystemExit(f"INVALID {run.name}: a frozen base weight moved")
    rows = {r["update"]: r for r in map(json.loads, open(run / "train_log.jsonl"))}      # a resume may repeat updates
    evals = [json.loads(p.read_text()) for p in (run / "sat").glob("eval_u*.json")]
    write(run / "result.json", dict(arm=a.arm, seed=a.seed, smoke=bool(a.smoke or a.smoke_updates), updates=upd, envs=envs, steps=steps, base_frozen=True,
                                    provenance=prov, seconds=meta["seconds"], resumed=meta["resumed"], final_sha256=sha(run / "final.pt"),
                                    train=[rows[k] for k in sorted(rows)], evals=sorted(evals, key=lambda e: e["update"])))
    for p in [run / "latest.pt", run / "snap_mid.pt", *(run / "sat").glob("logp_*.pt")]:
        p.unlink(missing_ok=True)
    print(f"done {run.name} {meta['seconds']}s", flush=True)


def cmd_eval(a):
    import neon_e2b_train_eval as N
    prov = stamp()
    out = Path(a.out).resolve() / "eval"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.model}_s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    os.chdir(ROOT)
    res = dict(model=a.model, seed=a.seed, smoke=a.smoke, provenance=prov)
    if a.model in C.COMPARATORS:
        pt = base_path(a.bases, a.model, a.seed)
        m = json.loads(MANIFEST.read_text())["checkpoints"][pt.parent.name]
        lo, n = m["parity_deals"]
        again = N.eval_ckpt_on_table(str(pt), "T_clean_rs", REF, list(range(lo, lo + n)), a.procs).tolist()
        res["parity"] = [sum(x == y for x, y in zip(again, m["parity_T_clean_rs"])), n]
    else:
        run = Path(a.out).resolve() / "train" / f"{a.model}_s{a.seed}"
        tr, pt = json.loads((run / "result.json").read_text()), run / "final.pt"
        if sha(pt) != tr["final_sha256"] or tr["smoke"] != a.smoke or tr["provenance"]["commit"] != prov["commit"]:
            raise SystemExit(f"refusing to evaluate {run.name}: its checkpoint, size or commit does not match")
    base = C.SMOKE_BASE - 10_000 * (a.seed % 100) if a.smoke else C.EVAL_BASE
    res.update(ckpt_sha256=sha(pt), base=base, profit={
        t: N.eval_ckpt_on_table(str(pt), t, REF, C.eval_deals(a.seed, t, base)[:4 if a.smoke else None], a.procs).tolist()
        for t in C.DEALS})
    write(f, res)
    print(f"wrote {f.name}" + (f" parity {res['parity']}" if "parity" in res else ""), flush=True)


def cmd_goalblind(a):
    """Placebo gate and gate diagnostics: the base policy plays while three beliefs watch the same games."""
    from figgie.rl.features import make_featurizer
    from figgie.rl.policy import entropy_gate, load_net
    prov = stamp()
    out = Path(a.out).resolve() / "goalblind"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"s{a.seed}.json"
    if f.exists():
        return print(f"done {f.name}")
    os.chdir(ROOT)
    torch.set_num_threads(1)
    net = load_net(base_path(a.bases, "slot_pool", a.seed))
    lo, n = C.SMOKE_BASE if a.smoke else GATE_DEALS[0] + 1000 * (a.seed % 100 - 1), 3 if a.smoke else GATE_DEALS[1]
    kinds, res = {k: C.ARMS[a_][0] for k, a_ in (("placebo", "gated_placebo"), ("temper", "gated_temper"))}, {}
    for table in C.DEALS:
        state, rows = {}, []

        def watch(o, x, m):
            if id(o) != state.get("id"):
                state.update(id=id(o), f={k: make_featurizer(v)(o) for k, v in kinds.items()})
            y = {k: g(o) for k, g in state["f"].items()}
            if any(not np.array_equal(v[:85], x) for v in y.values()):
                raise SystemExit("INVALID: a two-belief featurizer changed the base policy's own 85 dims")
            return dict(enc=x[45:49].copy(), hand=np.exp(state["f"]["temper"]._log_p_hand.numpy()),
                        **{k: v[85:89].copy() for k, v in y.items()})
        for goal, seen in play_recorded(net, table, range(lo, lo + n), watch):
            p = {k: np.stack([s[k] for s in seen]) for k in ("enc", "hand", "placebo", "temper")}
            state.clear()
            rows.append(dict(gate=float(entropy_gate(torch.from_numpy(p["enc"])).mean()),
                             **{f"p_{k}": float(v[:, goal].mean()) for k, v in p.items()},
                             **{f"bits_{k}": float(np.log2(np.clip(v[:, goal], 1e-6, 1)).mean()) for k, v in p.items()}))
        res[table] = {k: [r[k] for r in rows] for k in rows[0]}
    write(f, dict(seed=a.seed, smoke=a.smoke, deals=[lo, n], provenance=prov, tables=res))
    print(f"wrote {f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("train", cmd_train), ("eval", cmd_eval), ("goalblind", cmd_goalblind)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--seed", type=int, required=True, choices=C.SEEDS)
        p.add_argument("--bases", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--procs", type=int, default=1)
        p.add_argument("--smoke", action="store_true", help="tiny sizes on the smoke deals")
        if name == "train":
            p.add_argument("--arm", required=True, choices=list(C.ARMS))
            p.add_argument("--smoke-updates", type=int, default=0, help="full-size updates to time, then stop")
        if name == "eval":
            p.add_argument("--model", required=True, choices=C.MODELS)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

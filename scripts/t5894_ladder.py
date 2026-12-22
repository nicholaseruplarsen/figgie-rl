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
        "slot_exog": f"neon_slot:{ENC_DIR}/teval_quotes_trades.pt", "m2": f"neon_slot:{ENC_DIR}/teval_quotes_trades.pt",
        # ceiling and floor (Feynman review 2026-11-24): the true goal suit one-hot, and a random suit per game
        "oracle": "oracle", "oracle_placebo": "oracle_placebo",
        # learned 128->16 linear bottleneck on the raw exogenous hidden state (Demis's control for slot vs raw dims)
        "raw_bneck16": f"neon_raw_exog:{ENC_DIR}/teval_quotes_trades.pt"}
# T-5894 matched-pool pilot (Geoff 2026-11-30): every exogenous arm reads the encoder trained on T_clean games
# (scripts/t5894_tclean_diag.py, compute-01 job cfc566c7), not the T_eval one, which is out of distribution there.
TCLEAN_ENC = "results/t5894/tclean_diag/encoders/tclean_quotes_trades.pt"
FLOW.update({"raw_exog_tclean": f"neon_raw_exog:{TCLEAN_ENC}", "raw_bneck16_tclean": f"neon_raw_exog:{TCLEAN_ENC}",
             "slot_tclean": f"neon_slot:{TCLEAN_ENC}", "m2_tclean": f"neon_slot:{TCLEAN_ENC}"})
# The matched-pool encoder (scripts/t5894_pool_enc.py): trained on 70% T_clean + 30% PFSP games, the pilot's pool.
POOL_ENC = "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"
FLOW.update({"raw_exog_pool": f"neon_raw_exog:{POOL_ENC}", "raw_bneck16_pool": f"neon_raw_exog:{POOL_ENC}",
             "slot_pool": f"neon_slot:{POOL_ENC}", "m2_pool": f"neon_slot:{POOL_ENC}"})
BNECK = {"raw_bneck16": [85, 213, 16], "raw_bneck16_tclean": [85, 213, 16], "raw_bneck16_pool": [85, 213, 16]}
# Unseen-opponent track (scripts/unseen_adapt.py): the domain-randomized encoder, trained on a broad heuristic pool that
# excludes every T_heldout agent and the whole ValueMM quoter family (PotMM, HandMM, FlowMM, ...), plus FairValue and
# MarketMaker so T_eval stays unseen too. The chosen Stage A encoder is copied to DR_ENC.
DR_ENC = "results/unseen_adapt/encoders/dr.pt"
FLOW.update({"slot_dr": f"neon_slot:{DR_ENC}", "m2_dr": f"neon_slot:{DR_ENC}"})
M2_ARMS = ("m2", "m2_tclean", "m2_pool", "m2_dr")
TABLES = ("T_eval", "T_heldout", "T_clean", "T_clean_rs")  # T_clean has no quoter that leaks hands, T_clean_rs is
# T_clean with the opponents shuffled over seats per deal (same deals), so no fixed seat order to read (Geoff 11-30)
TRACK = "tsinghua/figgie/t5894-ladder"
# deal blocks disjoint from Neon-E1/E2a/E2b (190k-410.8k): pilot evaluation 500k, confirmatory 600k
EVAL_BASE = {"pilot": 500_000, "confirm": 600_000}


from t5894_prov import provenance, provenance_problem, tree_hash  # noqa: E402


def commit():
    p = provenance()
    return p["commit"] if p else "unknown"


def bc_path(hidden, heur=None):
    return ROOT / f"checkpoints/t5894/bc_h{hidden}{'_' + heur if heur else ''}.pt"


def cmd_bc(a):
    from figgie.rl import train as T
    out = bc_path(a.hidden, a.heur_pool)
    if out.exists():
        print(f"exists {out}")
        return
    ns = argparse.Namespace(seed=0, episodes=500, epochs=10, lr=1e-3, lift_weight=15.0, batch=1, flow=True,
                            recall=False, encoder=None, feat=None, arch="gru", window=128, hidden=a.hidden,
                            device="cuda" if torch.cuda.is_available() else "cpu", out=str(out),
                            heur=a.heur_pool)
    T.bc(ns)


def cmd_bceval(a):
    """The BC init's own profit on every table and the run's deals, so RL gains can be told from BC start (Geoff)."""
    check_confirm(a)
    import neon_e2b_train_eval as N
    out = Path(a.out) / f"bc_h{a.hidden}{'_' + a.heur_pool if a.heur_pool else ''}_s{a.seed}.json"
    if out.exists():
        print(f"exists {out}")
        return
    deals = eval_deals(a.block, a.seed, a.eval_deals, a.eval_base)
    ev = {t: N.eval_ckpt_on_table(str(bc_path(a.hidden, a.heur_pool)), t, str(ROOT / "checkpoints/ppo_v2.pt"), deals,
                                  a.eval_procs) for t in TABLES}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(hidden=a.hidden, seed=a.seed, heur_pool=a.heur_pool, block=a.block,
                                   deals=[deals[0], deals[-1]], profit={t: v.tolist() for t, v in ev.items()},
                                   mean={t: float(v.mean()) for t, v in ev.items()}, provenance=provenance())))
    print(json.dumps({t: round(float(v.mean()), 2) for t, v in ev.items()}), flush=True)


def init_ckpt(arm, hidden, path, heur=None):
    from figgie.rl.features import obs_dim
    from figgie.rl.policy import ActorCritic, load_net, save
    from figgie.rl.train import pad_input
    bc = bc_path(hidden, heur)
    for _ in range(720):                    # the other GPU's queue may still be cloning this width
        if bc.exists():
            break
        time.sleep(10)
    net = load_net(bc)
    net = pad_input(net, obs_dim(FLOW[arm]))        # no-op for the 85-d arms
    if arm in BNECK:
        lo, hi, k = BNECK[arm]
        bn = ActorCritic(**dict(net.config, bneck=BNECK[arm]))
        sd = net.state_dict()
        w = sd["enc.0.weight"]                      # pad_input left the 128 raw dims at zero weight
        sd["enc.0.weight"] = torch.cat([w[:, :lo], torch.zeros(w.shape[0], k), w[:, hi:]], 1)
        sd["bneck_proj.weight"] = bn.bneck_proj.weight.data
        bn.load_state_dict(sd)
        net = bn
    if arm in M2_ARMS:
        m2 = ActorCritic(**dict(net.config, hyper=M2_IDX))
        missing, unexpected = m2.load_state_dict(net.state_dict(), strict=False)
        assert not unexpected and all(k.startswith("hyp") for k in missing), (missing, unexpected)
        net = m2
    save(net, str(path))


def cmd_run(a):
    check_confirm(a)
    import neon_e2b_train_eval as N
    run_dir = Path(a.out) / f"{a.arm}_h{a.hidden}_s{a.seed}"
    if (run_dir / "done").exists():
        print(f"done {run_dir}")
        return
    prov0 = provenance()                     # the code this process trains with; later syncs must not relabel it
    bad = provenance_problem(prov0, tree_hash(ROOT))
    if bad and not a.allow_unpushed:
        raise SystemExit(f"refusing to start {run_dir.name}: {bad}")
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    os.environ["FIGGIE_RSRUN"] = "1"
    init = run_dir / "init.pt"
    if not init.exists():
        init_ckpt(a.arm, a.hidden, init, a.init_pool or a.heur_pool)
    # same dynamics either way (tests/test_remote_opp.py), so take the faster path: batched only pays from h512
    batched = a.batched == "on" or (a.batched == "auto" and a.hidden >= 512)
    t0 = time.time()
    meta = N.train_arm_seed(a.arm, a.seed, FLOW[a.arm], str(init), run_dir,
                            updates=a.updates, envs=a.envs, steps=a.steps, procs=a.procs,
                            device="cuda" if torch.cuda.is_available() else "cpu", batched_opps=batched, heur=a.heur_pool, p_sp=a.p_sp,
                            rs_parent_dir=run_dir, track=TRACK, rs_name=f"t5894-{a.arm}-h{a.hidden}-s{a.seed}", kb_post="tsinghua/figgie-neon/t5894-ladder")
    t_train = time.time() - t0
    deals = eval_deals(a.block, a.seed, a.eval_deals, a.eval_base)
    ev = {t: N.eval_ckpt_on_table(str(run_dir / "final.pt"), t, str(ROOT / "checkpoints/ppo_v2.pt"), deals, a.eval_procs)
          for t in TABLES}
    curve = [json.loads(l) for l in open(run_dir / "train_log.jsonl")]
    res = dict(arm=a.arm, hidden=a.hidden, seed=a.seed, block=a.block, study=a.study, updates=a.updates, envs=a.envs, steps=a.steps,
               deals=[deals[0], deals[-1]], profit={t: v.tolist() for t, v in ev.items()},
               mean={t: float(v.mean()) for t, v in ev.items()},
               curve_profit=[r["profit"] for r in curve], curve_sec=[r["sec"] for r in curve],
               train_s=t_train, batched_opps=batched, heur_pool=a.heur_pool, init_pool=a.init_pool or a.heur_pool, p_sp=a.p_sp, eval_s=time.time() - t0 - t_train, resumed=meta.get("resumed"),
               provenance=dict(commit=(prov0 or {}).get("commit", "unknown"), eval_sync_commit=commit(),
                               host=socket.gethostname(), gpu=os.environ.get("PHYS_GPU"),
                               job=os.environ.get("T5894_JOB"), torch=torch.__version__))
    (run_dir / "result.json").write_text(json.dumps(res))
    log_eval(run_dir, res)
    for p in ("latest.pt",):
        (run_dir / p).unlink(missing_ok=True)        # keep final.pt and init.pt only (quota)
    (run_dir / "done").write_text("ok\n")
    print(json.dumps(dict(arm=a.arm, hidden=a.hidden, seed=a.seed, **{k: round(v, 2) for k, v in res["mean"].items()},
                          train_h=round(t_train / 3600, 2))), flush=True)


def eval_deals(block, seed, n, base=None):
    base = (EVAL_BASE[block] if base is None else base) + 10_000 * (seed % 100)
    return list(range(base, base + n))


def check_confirm(a):
    """A confirm run needs a block its study reserved and no other study opened (docs/TEST_BLOCKS.md)."""
    from deal_blocks import REGISTER, confirm_problem, parse
    if a.block != "confirm":
        return
    deals = eval_deals(a.block, a.seed, a.eval_deals, a.eval_base)
    bad = confirm_problem(parse(REGISTER.read_text()), a.study, deals[0], deals[-1])
    if bad:
        raise SystemExit(f"refusing --block confirm: {bad}")


def log_eval(run_dir, res):
    """One rsrun record per seed with its own eval numbers (never pooled), for rs-ingest on wsl2."""
    from neon_e1_voi import _init_rsrun
    os.environ["FIGGIE_RSRUN"] = "1"
    rs = _init_rsrun(TRACK, f"t5894-{res['arm']}-h{res['hidden']}-s{res['seed']}-eval",
                     dict(arm=res["arm"], hidden=res["hidden"], seed=res["seed"], block=res["block"],
                          updates=res["updates"], deals=res["deals"], commit=res["provenance"]["commit"]),
                     run_dir / "rsrun_eval", seed=res["seed"], ticket="T-5894",
                     tags={"rs.title": f"T-5894 eval {res['arm']} h{res['hidden']} s{res['seed']}"})
    if rs is None:
        return
    pin_commit(rs, res["provenance"]["commit"], res["provenance"].get("note"))
    for t, v in res["mean"].items():
        rs.log({f"eval/{t}_profit": v}, step=res["updates"])
    rs.finish(summary={f"eval/{t}_profit": v for t, v in res["mean"].items()})


def pin_commit(rs, sha, note=None):
    """rsrun stamps whatever PROVENANCE.json says now. Pin the record to the commit the run trained with."""
    if hasattr(rs, "meta"):
        code = dict(rs.meta.get("code", {}))
        if not (code.get("commit", "").startswith(sha) or sha.startswith(code.get("commit", "-"))):
            code = {k: v for k, v in code.items() if k not in ("tree_hash", "synced")}   # those describe the newer sync
        rs.meta["code"] = dict(code, commit=sha)
        if note:
            rs.meta["tags"]["t5894.provenance_note"] = note
        rs._write()


def resolve_commit(recorded, trained):
    """(commit to record, note or None) given the result's commit and the training record's (pure)."""
    if not trained or trained.startswith(recorded) or recorded.startswith(trained):
        return recorded, None
    why = {("4055f9e", "5bdd4c2"): "5bdd4c2 only adds the raw_bneck16 bottleneck path and does not touch this arm."}
    return trained, (f"trained at {trained[:7]}, stamped {recorded[:7]} because the code was re-synced mid-run. "
                     + why.get((trained[:7], recorded[:7]), "Check the diff before pooling."))


def cmd_fixprov(a):
    """Pin every finished run's result.json and tracker records to its true training commit, and write backfill
    tracker records for runs that trained before rsrun logging was on (seeds' own metrics, never aggregates)."""
    for f in sorted(Path(a.out).glob("*/done")):
        d = f.parent
        res = json.loads((d / "result.json").read_text())
        tr = d / f"rsrun_{res['arm']}_s{res['seed']}" / "run.json"
        trained = json.loads(tr.read_text())["code"]["commit"] if tr.exists() else None
        sha, note = resolve_commit(res["provenance"]["commit"], trained)
        changed = sha != res["provenance"]["commit"]
        if changed:
            res["provenance"].update(commit=sha, stamped_commit=res["provenance"]["commit"], note=note)
            (d / "result.json").write_text(json.dumps(res))
        ev = d / "rsrun_eval" / "run.json"
        if ev.exists():
            m = json.loads(ev.read_text())
            if m["code"].get("commit") != sha or m["config"].get("commit") != sha:
                m["code"]["commit"], m["config"]["commit"] = sha, sha
                if note:
                    m["tags"]["t5894.provenance_note"] = note
                ev.write_text(json.dumps(m, indent=1) + "\n")
                changed = True
        else:
            backfill_records(d, res)
            changed = True
        if changed:
            print(f"{d.name}: {sha[:7]}" + (" (backfilled records)" if not ev.exists() else ""), flush=True)


def backfill_records(d, res):
    from neon_e1_voi import _init_rsrun
    os.environ["FIGGIE_RSRUN"] = "1"
    sha = res["provenance"]["commit"]
    name = f"t5894-{res['arm']}-h{res['hidden']}-s{res['seed']}"
    rs = _init_rsrun(TRACK, name, dict(arm=res["arm"], hidden=res["hidden"], seed=res["seed"], updates=res["updates"],
                                       envs=res["envs"], steps=res["steps"], commit=sha),
                     d / f"rsrun_{res['arm']}_s{res['seed']}", seed=res["seed"], ticket="T-5894",
                     tags={"rs.title": f"T-5894 PPO {res['arm']} h{res['hidden']} (seed {res['seed']})"})
    rs.meta["backfill"] = True
    pin_commit(rs, sha, "backfilled from train_log.jsonl: this pilot run trained before rsrun logging was enabled")
    for i, r in enumerate(json.loads(l) for l in open(d / "train_log.jsonl")):
        rs.log({f"train/{k}": v for k, v in r.items() if k not in ("update", "sec") and isinstance(v, (int, float))},
               step=r.get("update", i + 1))
    rs.finish(summary={"final_update": res["updates"]})
    log_eval(d, res)
    m = json.loads((d / "rsrun_eval" / "run.json").read_text())
    m["backfill"] = True
    (d / "rsrun_eval" / "run.json").write_text(json.dumps(m, indent=1) + "\n")


def cmd_eval(a):
    """Add any missing TABLES to finished runs' result.json (same deals, final.pt)."""
    import neon_e2b_train_eval as N
    os.chdir(ROOT)
    for f in sorted(Path(a.out).glob("*/result.json")):
        res = json.loads(f.read_text())
        miss = [t for t in TABLES if t not in res["profit"]]
        if not miss:
            continue
        deals = list(range(res["deals"][0], res["deals"][1] + 1))
        for t in miss:
            v = N.eval_ckpt_on_table(str(f.parent / "final.pt"), t, str(ROOT / "checkpoints/ppo_v2.pt"), deals,
                                     a.eval_procs)
            res["profit"][t], res["mean"][t] = v.tolist(), float(v.mean())
        res.setdefault("backfilled_tables", {}).update({t: commit() for t in miss})
        f.write_text(json.dumps(res))
        print(f"{f.parent.name}: added {miss}", flush=True)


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
    b.add_argument("--heur-pool", choices=["tclean"], default=None)
    be = sub.add_parser("bceval")
    be.add_argument("--hidden", type=int, required=True)
    be.add_argument("--seed", type=int, required=True)
    be.add_argument("--heur-pool", choices=["tclean"], default=None)
    be.add_argument("--block", choices=list(EVAL_BASE), default="pilot")
    be.add_argument("--study", help="ticket that owns the confirm block in docs/TEST_BLOCKS.md")
    be.add_argument("--eval-base", type=int, help="first deal of the block minus 10000 (default 500000 or 600000)")
    be.add_argument("--eval-deals", type=int, default=1000)
    be.add_argument("--eval-procs", type=int, default=8)
    be.add_argument("--out", default=str(ROOT / "results/t5894/ladder"))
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
    r.add_argument("--study", help="ticket that owns the confirm block in docs/TEST_BLOCKS.md")
    r.add_argument("--eval-base", type=int, help="first deal of the block minus 10000 (default 500000 or 600000)")
    r.add_argument("--out", default=str(ROOT / "results/t5894/ladder"))
    r.add_argument("--allow-unpushed", action="store_true", help="smoke tests only")
    r.add_argument("--heur-pool", choices=["tclean", "dr"], default=None, help="heuristic training seats (and BC init)")
    r.add_argument("--init-pool", choices=["tclean"], default=None,
                   help="BC init pool when it differs from --heur-pool (T-7585 dr runs start from the tclean BC net)")
    r.add_argument("--p-sp", type=float, default=0.3, help="PFSP self-play seat share (0 = heuristic pool only)")
    fx = sub.add_parser("fixprov")
    fx.add_argument("--out", default=str(ROOT / "results/t5894/ladder"))
    e = sub.add_parser("eval")
    e.add_argument("--out", default=str(ROOT / "results/t5894/ladder"))
    e.add_argument("--eval-procs", type=int, default=8)
    q = sub.add_parser("queue")
    q.add_argument("--jobs", required=True)
    q.add_argument("--slots", type=int, default=4)
    q.add_argument("--log-dir", default=str(ROOT / "results/t5894/logs"))
    a = ap.parse_args()
    {"bc": cmd_bc, "bceval": cmd_bceval, "run": cmd_run, "queue": cmd_queue, "eval": cmd_eval, "fixprov": cmd_fixprov}[a.cmd](a)


if __name__ == "__main__":
    main()

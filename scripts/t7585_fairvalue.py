"""T-7585 C1: the FairValue trader with slot_pool's encoder, no learning. Seal: results/t7585/C1_PREREG.md.

  python scripts/t7585_fairvalue.py play --procs 8                     box only: FairValue, five beliefs, seeds 301-308
  python scripts/t7585_fairvalue.py rl --conf CKPTS --procs 8          box only: the saved h128 policies, same deals
  python scripts/t7585_fairvalue.py score [--rl results/t7585/fresh]   reads files, plays nothing

Beliefs: plain (FairValue as it ships), hand (FairValue inside the encoder wrapper, must equal plain), pool (the
encoder's goal probabilities, updated every tick by slot_pool's own featurizer), oracle (the true goal) and wrong (a
fixed wrong suit). Every mode plays the same deals, seats and opponent seeds. play and rl print no profit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import t7585_score as S  # noqa: E402

TABLE = "T_clean_rs"
MODES = ("plain", "hand", "pool", "oracle", "wrong")
ARMS = ("base_cc", "slot_pool", "m2_pool")
SEEDS = tuple(range(301, 309))
ENC = ROOT / "results/t5894/pool_enc/encoders/pool_quotes_trades.pt"
SEAL = {"C1a": (2.5, -0.5, 6.0), "C1b": (21.0, 17.0, 25.0), "C1c": (27.0, 22.5, 31.5), "C1d": (5.0, 1.0, 9.0)}


# ------------------------------------------------------------------ pure core
def wrong_suit(goal, g):
    return (goal + 1 + random.Random(g * 31 + 7).randrange(3)) % 4


def one_hot(s):
    return [1.0 if i == s else 0.0 for i in range(4)]


def rl_jobs():
    return {("conf", a, 128, s, "final"): (TABLE,) for a in ARMS for s in SEEDS}


def fv_problems(d, seed, enc_sha):
    """Why a FairValue file may not be scored."""
    want = dict(seed=seed, table=TABLE, block="fresh7585", deals=S.fresh_deals(seed), enc_sha256=enc_sha, edge=2.0)
    bad = [f"{k}: {d.get(k)!r}, sealed {v!r}" for k, v in want.items() if d.get(k) != v]
    if not (d.get("provenance") or {}).get("commit"):
        bad.append("commit: not recorded")
    bad += S.check_profit(d, want["deals"], MODES)
    if not bad and d["profit"]["plain"] != d["profit"]["hand"]:
        bad.append("pin: the wrapped hand prior does not play exactly like plain FairValue")
    return bad


def contrasts(fv, rl=None):
    """fv: {seed: {mode: mean}}, rl: {(arm, seed): mean}. Returns {id: per-seed values}."""
    def f(m, s):
        return fv[s][m]
    c = {"C1a": [f("pool", s) - f("hand", s) for s in SEEDS],
         "oracle_minus_hand": [f("oracle", s) - f("hand", s) for s in SEEDS],
         "wrong_minus_hand": [f("wrong", s) - f("hand", s) for s in SEEDS]}
    if rl:
        c["C1b"] = [rl["slot_pool", s] - f("pool", s) for s in SEEDS]
        c["C1c"] = [rl["m2_pool", s] - f("pool", s) for s in SEEDS]
        c["C1d"] = [(rl["slot_pool", s] - rl["base_cc", s]) - (f("pool", s) - f("hand", s)) for s in SEEDS]
    return c


def gate(c):
    """The trader must gain from the truth and lose from a wrong suit, or the run is invalid."""
    return S.interval(c["oracle_minus_hand"], 0.95)[0] > 0 and S.interval(c["wrong_minus_hand"], 0.95)[1] < 0


def rows(c):
    out = []
    for k, xs in c.items():
        m = mean(xs)
        r = dict(id=k, obs=m, ci90=S.interval(xs, 0.90), ci95=S.interval(xs, 0.95), per_seed=xs)
        if k in SEAL:
            med, lo, hi = SEAL[k]
            r.update(median=med, seal=[lo, hi], hit=lo <= m <= hi, winkler=S.winkler(lo, hi, m), abs_err=abs(m - med))
        out.append(r)
    return out


# ------------------------------------------------------------------ shell
class BeliefFairValue:
    """FairValue whose value per suit is 10 times the belief. The featurizer runs in every wrapped mode."""

    def __init__(self, mode, goal, g, seed):
        from figgie.agents.cs224r import FairValue
        self.fv, self.mode, self.goal, self.g = FairValue(edge=2.0, seed=seed), mode, goal, g
        self.name, self.hist = f"FairValue:{mode}", []

    def reset(self, obs):
        from figgie.rl.neon_e2b_feats import SlotExogFeaturizer
        self.fv.reset(obs)
        self.feat = SlotExogFeaturizer(obs, path=str(ENC)) if self.mode in ("hand", "pool") else None
        if self.mode in ("oracle", "wrong"):
            self.set(one_hot(self.goal if self.mode == "oracle" else wrong_suit(self.goal, self.g)))

    def set(self, p):
        self.fv.p, self.fv.v = list(p), [10.0 * float(x) for x in p]

    def act(self, obs):
        if self.feat is not None:
            self.feat(obs)
            self.hist.append(self.feat.cur_p)
            if self.mode == "pool":
                self.set(self.feat.cur_p)
        return self.fv.act(obs)


def _worker(job):
    import torch

    from figgie.agents.cs224r import FairValue
    from figgie.engine import Game, play
    from figgie.rl.neon_belief import make_opp
    from neon_e2b_train_eval import seat_table
    torch.set_num_threads(1)
    mode, deals = job
    out = []
    for g in deals:
        goal = int(Game(None, 1_000_000 + g).goal)
        seated = seat_table(TABLE, g)
        me = seated.index("EGO")
        ego = FairValue(edge=2.0, seed=g * 10 + me) if mode == "plain" else BeliefFairValue(mode, goal, g, g * 10 + me)
        ref = str(ROOT / "checkpoints/ppo_v2.pt")
        res = play([ego if i == me else make_opp(n, g * 10 + i, ref) for i, n in enumerate(seated)], seed=1_000_000 + g)
        assert int(res.game.goal) == goal
        q = [[round(x, 5) for x in ego.hist[min(t, len(ego.hist) - 1)]] for t in (120, 239)] if mode == "pool" else None
        out.append((g, float(res.profits[me]), goal, q))
    return out


def play_all(out, procs):
    from t5894_prov import provenance
    out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(ENC.read_bytes()).hexdigest()
    for s in SEEDS:
        f = out / f"fv_s{s}.json"
        if f.exists():
            continue
        lo, hi = S.fresh_deals(s)
        prof = {}
        with Pool(procs) as pool:
            for m in MODES:
                got = sorted(r for c in pool.map(_worker, [(m, range(lo + w, hi + 1, procs)) for w in range(procs)])
                             for r in c)
                assert [r[0] for r in got] == list(range(lo, hi + 1))
                prof[m] = [r[1] for r in got]
                if m == "pool":
                    goal, q = [r[2] for r in got], [r[3] for r in got]
        f.write_text(json.dumps(dict(seed=s, table=TABLE, block="fresh7585", deals=[lo, hi], enc_sha256=sha, edge=2.0,
                                     goal=goal, q120_q239=q, profit=prof, provenance=provenance())))
        print(f"wrote {f.name}, pin {'ok' if prof['plain'] == prof['hand'] else 'FAILED'}", flush=True)


def eval_rl(conf, procs):
    """The approved evaluator with C1's job list. Its file stays as approved, and seeds 301-304 are shared with it."""
    import t7585_fresh_eval as F
    F.jobs = rl_jobs
    sys.argv = ["t7585_fresh_eval.py", "--new", conf, "--stageb", conf, "--conf", conf, "--only", "conf",
                "--procs", str(procs)]
    F.main()


def load(fv_dir, rl_dir):
    sha, bad, fv, rl = hashlib.sha256(ENC.read_bytes()).hexdigest(), [], {}, {}
    for s in SEEDS:
        f = Path(fv_dir) / f"fv_s{s}.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        p = fv_problems(d, s, sha) if d else ["missing"]
        bad += [f"{f.name}: {x}" for x in p]
        if not p:
            fv[s] = {m: mean(v) for m, v in d["profit"].items()}
    for (src, a, h, s, ck) in rl_jobs() if rl_dir else ():
        f = Path(rl_dir) / f"{src}_{a}_h{h}_s{s}_{ck}.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        p = S.fresh_problems(d, S.recipe(src, a, h, s), ck) + S.check_profit(d, S.fresh_deals(s), (TABLE,)) \
            if d else ["missing"]
        bad += [f"{f.name}: {x}" for x in p]
        if not p:
            rl[a, s] = mean(d["profit"][TABLE])
    if bad:
        raise S.Refused("\n".join(bad))
    return fv, rl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["play", "rl", "score"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--conf")
    ap.add_argument("--fv", default=str(ROOT / "results/t7585/c1"))
    ap.add_argument("--rl")
    a = ap.parse_args()
    if a.cmd == "play":
        return play_all(Path(a.fv), a.procs)
    if a.cmd == "rl":
        return eval_rl(a.conf or ap.error("rl needs --conf"), a.procs)
    if a.rl and not (ROOT / "results/t7585/score.json").exists():
        ap.error("the policies' fresh results stay closed until the main T-7585 analysis is scored")
    try:
        fv, rl = load(a.fv, a.rl)
    except S.Refused as e:
        raise SystemExit(f"REFUSED, no number printed\n{e}")
    c = contrasts(fv, rl)
    ok = gate(c)
    res = dict(valid=ok, rows=rows(c), level={str(s): v for s, v in fv.items()},
               rl_level={f"{k[0]}_s{k[1]}": v for k, v in rl.items()})
    (Path(a.fv) / "score.json").write_text(json.dumps(res, indent=1))
    print("gate", "pass" if ok else "FAIL: run invalid")
    for r in res["rows"]:
        print(f"{r['id']:18s} {r['obs']:+7.2f}  90% [{r['ci90'][0]:+.2f}, {r['ci90'][1]:+.2f}]"
              + (f"  seal {r['seal']}  {'hit' if r['hit'] else 'MISS'}  IS {r['winkler']:.1f}" if "seal" in r else ""))


if __name__ == "__main__":
    main()

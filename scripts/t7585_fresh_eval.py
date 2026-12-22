"""Evaluate T-7585 checkpoints on the fresh block (PREREG amendment 1, item 5). Runs on the compute box, never wsl2.

  python scripts/t7585_fresh_eval.py --new RUNS --conf CKPTS --stageb CKPTS --procs 8 [--only new|conf|stageB]

CKPTS holds {arm}_h{W}_s{S}/final.pt. A run is evaluated only when its training recipe matches the seal. One file is
written per checkpoint and no profit is printed. `parity` counts how many of the first 50 deals of the 600k block give
the profit the run stored, which ties the checkpoint to its result.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import t7585_score as S  # noqa: E402


def jobs():
    """{(src, arm, hidden, seed, ckpt): tables}, the union of both run-length analyses (pure)."""
    return {**S.needed("old"), **S.needed("within")}


def ckpt_problems(ck, arm, seed, update):
    """The checkpoint's own stamp must match the run it is filed under (pure)."""
    got = dict(arm=ck.get("arm"), seed=ck.get("seed"), update=ck.get("update"))
    return [f"checkpoint {k}: {got[k]!r}, want {v!r}" for k, v in dict(arm=arm, seed=seed, update=update).items()
            if got[k] != v]


def main():
    import os

    import torch

    import neon_e2b_train_eval as N
    from t5894_prov import provenance
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--stageb", required=True)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", choices=["new", "conf", "stageB"])
    ap.add_argument("--out", default=str(ROOT / "results/t7585/fresh"))
    a = ap.parse_args()
    ckdir = {k: Path(v).resolve() for k, v in (("new", a.new), ("conf", a.conf), ("stageB", a.stageb))}
    results = {"new": ckdir["new"], "conf": S.CONF, "stageB": S.STAGEB}
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    ref, manifest = str(ROOT / "checkpoints/ppo_v2.pt"), json.loads(S.MANIFEST.read_text())
    refused = 0
    for (src, arm, hidden, seed, ckpt), tables in jobs().items():
        name = f"{src}_{arm}_h{hidden}_s{seed}_{ckpt}"
        f = out / f"{name}.json"
        if (a.only and src != a.only) or f.exists():
            continue
        want = S.recipe(src, arm, hidden, seed)
        update = 1000 if ckpt == "mid" else want["updates"]
        pt = ckdir[src] / f"{arm}_h{hidden}_s{seed}" / ("snap_mid.pt" if ckpt == "mid" else "final.pt")
        try:
            res, obs = S.load_run(S.run_path(results, src, arm, hidden, seed), src, manifest)
            bad = S.problems(obs, want)
            bad += [f"no {pt}"] if not pt.exists() else ckpt_problems(
                torch.load(pt, map_location="cpu", weights_only=False), arm, seed, update)
        except S.Refused as e:
            bad = [str(e)]
        if bad:
            refused += 1
            print(f"REFUSED {name}: {'; '.join(bad)}", flush=True)
            continue
        parity = None
        if ckpt == "final":
            lo = want["deals"][0]
            again = N.eval_ckpt_on_table(str(pt), "T_clean_rs", ref, list(range(lo, lo + 50)), a.procs)
            parity = int(sum(x == y for x, y in zip(again.tolist(), res["profit"]["T_clean_rs"])))
        deals = S.fresh_deals(seed)
        prof = {t: N.eval_ckpt_on_table(str(pt), t, ref, list(range(deals[0], deals[1] + 1)), a.procs).tolist()
                for t in tables}
        f.write_text(json.dumps(dict(
            train=obs, block="fresh7585", deals=deals, ckpt=ckpt, ckpt_update=update, parity_of_50=parity,
            ckpt_sha256=hashlib.sha256(pt.read_bytes()).hexdigest(), train_host=res["provenance"].get("host"),
            train_torch=res["provenance"].get("torch"), resumed=res.get("resumed"), eval_torch=torch.__version__,
            eval_provenance=provenance(), profit=prof)))
        print(f"wrote {name} (parity {parity}/50)", flush=True)
    raise SystemExit(1 if refused else 0)


if __name__ == "__main__":
    main()

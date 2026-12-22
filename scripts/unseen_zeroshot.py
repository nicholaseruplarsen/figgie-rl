"""Zero-shot encoder swap: evaluate saved slot_pool / m2_pool policies with a different belief encoder.

The slot and M2 policies see the opponent world only through the encoder posterior p_t (SlotExogFeaturizer rewrites
slots 45:57 and 65:69), so swapping net.config["feat"] to "neon_slot:<new encoder>" changes the belief and nothing
else. Each policy is scored on the same 1,000 confirm deals per seed it was evaluated on in confirm_optA
(600_000 + 10_000 * (seed % 100)), so its profits pair deal by deal with the saved base_cc result.json.

Run on a compute box only. Inputs: a manifest JSON {"ckpts": [{"arm", "seed", "path", optional "encs"}], "encs": {name: path or null}}
(null keeps the encoder the policy was trained with, a reproduction check against confirm_optA).
Output: one JSON per (arm, seed, enc) with per-deal profits on every table, plus <out>/zeroshot.done.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from t5894_prov import provenance  # noqa: E402

TABLES = ("T_clean_rs", "T_clean", "T_eval", "T_heldout")


def eval_deals(seed: int, n: int = 1000) -> list[int]:
    base = 600_000 + 10_000 * (seed % 100)
    return list(range(base, base + n))


def swap_encoder(src: str, enc: str | None, dst: Path) -> Path:
    """Copy a policy checkpoint with its feat rewritten to read the given encoder (None keeps the original)."""
    d = torch.load(src, map_location="cpu", weights_only=True)
    feat = d["config"].get("feat")
    assert isinstance(feat, str) and feat.startswith("neon_slot:"), f"not a slot/M2 policy: {feat}"
    if enc is not None:
        d["config"]["feat"] = f"neon_slot:{enc}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(d, dst)
    return dst


def main():
    import neon_e2b_train_eval as N

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="out/zeroshot")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--tables", default=",".join(TABLES))
    a = ap.parse_args()
    if os.environ.get("SMOKE"):
        a.deals = 8
    man = json.loads(Path(a.manifest).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = a.tables.split(",")
    ppo = str(ROOT / "checkpoints/ppo_v2.pt")
    for c in man["ckpts"]:
        for enc_name, enc_path in {**man["encs"], **c.get("encs", {})}.items():
            tag = f"{c['arm']}_h512_s{c['seed']}__{enc_name}"
            dst = out / f"{tag}.json"
            if dst.exists():
                continue
            ck = swap_encoder(c["path"], enc_path, out / "ckpts" / f"{tag}.pt")
            deals = eval_deals(c["seed"], a.deals)
            t0 = time.time()
            prof = {t: N.eval_ckpt_on_table(str(ck), t, ppo, deals, a.workers).tolist() for t in tables}
            r = dict(arm=c["arm"], seed=c["seed"], enc=enc_name, enc_path=enc_path, src=c["path"],
                     deals=[deals[0], deals[-1]], profit=prof,
                     mean={t: sum(v) / len(v) for t, v in prof.items()}, eval_s=time.time() - t0,
                     provenance=provenance())
            dst.write_text(json.dumps(r))
            print(tag, {t: round(v, 2) for t, v in r["mean"].items()}, f"{r['eval_s']:.0f}s", flush=True)
    (out / "zeroshot.done").write_text("ok\n")


if __name__ == "__main__":
    main()

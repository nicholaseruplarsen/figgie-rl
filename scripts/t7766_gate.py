"""Goal-blind placebo gate of T-7766, before any training: exits 3 unless it passes. Writes gate.json and gate.outcome."""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placebo_gate as G  # noqa: E402
import t7766_core as C  # noqa: E402
from t7766_score import GATE_MARGIN  # noqa: E402


def outcome(blind):
    """(gate result, per-seed placebo means) from the parsed goalblind files (pure)."""
    if sorted(b["seed"] for b in blind) != list(C.SEEDS) or any(b["smoke"] or b["provenance"]["commit"] in ("", "unknown") for b in blind):
        raise SystemExit("refusing: need the 8 full goalblind files from a known commit")
    checks = {t: dict(values=[p for b in blind for p in b["tables"][t]["p_placebo"]], null=0.25) for t in C.DEALS}
    return G.gate(checks, GATE_MARGIN, len(C.DEALS)), {b["seed"]: {t: mean(b["tables"][t]["p_placebo"]) for t in C.DEALS} for b in blind}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    runs = Path(ap.parse_args().runs)
    res, by_seed = outcome([json.loads(p.read_text()) for p in sorted(runs.glob("goalblind/s*.json"))])
    (runs / "gate.json").write_text(json.dumps(dict(res, by_seed=by_seed), indent=1))
    (runs / "gate.outcome").write_text(res["outcome"])
    print(res["outcome"], json.dumps(by_seed))
    sys.exit(0 if res["outcome"] == "pass" else 3)

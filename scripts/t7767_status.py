"""T-7767 status snapshot before the interim (results/t7767/DEVIATIONS.md, entry 3). Descriptive only.

  python scripts/t7767_status.py --runs RUNS [--probe DIR] --out OUTDIR     status_u2000.json and status_{light,dark}.{svg,pdf,png}

Reads the training logs up to update 2000 and, if DIR has them, the KL probes at 2000. It never opens eval/."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t7767_core as C  # noqa: E402

AT = 2000
KEEP = ("train_profit", "entropy", "value_loss", "explained_variance", "wall_hours", "kl_drift")


def snapshot(rows, probes, at=AT):
    """Curves up to `at` from {run: log rows} and {arm: probe} (pure). No trigger, test or forecast score."""
    names = [f"{m}_s{s}" for m in C.ARMS for s in C.SEEDS]
    runs = {}
    for n in names:
        got = {r["update"]: r for r in rows.get(n, []) if r["update"] <= at}
        if sorted(got) != list(range(1, at + 1)):
            raise ValueError(f"{n} has not logged every update to {at}")
        m, s = n.rsplit("_s", 1)
        kl = {(a, b): v for a, b, v in probes[m]["runs"][s]["kl"]} if probes else {}
        full = C.run_summary(kl, [got[u] for u in sorted(got)], {}, at)
        runs[n] = {k: full[k] for k in KEEP}
    return dict(study=C.STUDY, status="in flight, descriptive", at=at, has_kl=bool(probes), runs=runs)


def read_rows(path):
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass                                # the line being written when the file was copied
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--probe")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {p.parent.name: read_rows(p) for p in Path(a.runs).glob("train/*/train_log.jsonl")}
    probes = {}
    if a.probe:
        probes = {m: json.loads((Path(a.probe) / f"{m}_u{AT}.json").read_text()) for m in C.ARMS}
        if any(p["smoke"] or p["upto"] != AT or any(r["self_kl"] != 0 for r in p["runs"].values()) for p in probes.values()):
            raise SystemExit("refusing: a probe is a smoke run, at another update, or fails the self-KL check")
    res = snapshot(rows, probes)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"status_u{AT}.json").write_text(json.dumps(res))
    import matplotlib.pyplot as plt
    import t7767_fig as F
    if not probes:
        F.PANELS = tuple(p for p in F.PANELS if p[0] != "kl_drift")
    blank = dict(kl_cusum={str(C.KL_TOL): dict(at=None)}, profit_trigger=dict(at=None))     # no saturation markers
    view = dict(horizon=AT, runs={n: dict(r, **blank) for n, r in res["runs"].items()})
    for theme in ("light", "dark"):
        fig = F.draw(view, theme)
        for ext in ("svg", "pdf", "png"):
            fig.savefig(out / f"status_{theme}.{ext}", dpi=200, facecolor=fig.get_facecolor(), metadata={"Date": None} if ext == "svg" else None)
        plt.close(fig)


if __name__ == "__main__":
    main()

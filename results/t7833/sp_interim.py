"""Interim table of the self-play `sp` arm (the other arms are still queued): python sp_interim.py OUT... > sp_interim.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts")]
import t7833_core as C  # noqa: E402

ev = {d["seed"]: d for o in sys.argv[1:] for f in Path(o).glob("eval/sp_s*.json") for d in [json.loads(f.read_text())]}
curves = {int(f.parent.name[-3:]): json.loads(f.read_text()) for o in sys.argv[1:] for f in Path(o).glob("train/sp_s*/dev_curve.json")}
profit = {("sp", s): d["profit"] for s, d in ev.items()}
for s in C.C_SEEDS:
    profit[C.BASELINE, s] = json.loads((ROOT / f"results/clip_x_arch/eval/{C.BASELINE}_s{s}.json").read_text())["profit"]
level = lambda n, seeds, t: C.t_interval([C.mean(profit[n, s][t]) for s in seeds])  # noqa: E731
print(json.dumps(dict(
    contrast=C.contrast(profit, "sp", C.BASELINE, C.SP_SEEDS, C.C_SEEDS),
    levels={t: dict(sp=level("sp", C.SP_SEEDS, t), baseline=level(C.BASELINE, C.C_SEEDS, t)) for t in C.TABLES},
    dev_first_last={s: [r[0], r[-1]] for s, r in sorted(curves.items())}), indent=1))

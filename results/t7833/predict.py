"""Register (or with `dry` only dry-run) the T-7833 primary on the platform."""
import hashlib, json, sys, urllib.request, urllib.error
from pathlib import Path

R = Path(__file__).resolve().parent
binding = dict(path=str(R / "primary.json"), field="diff", evaluator_field="commit", done=str(R / "primary.done"))
body = dict(
    project="tsinghua",
    title="T-7833: 4-seat self-play minus fixed-pool PPO, profit per game at the Unseen table",
    note=("Primary of results/t7833/PREREG.md (sha256 " + hashlib.sha256((R / "PREREG.md").read_bytes()).hexdigest()
          + "). Disclosures: fast-C seed 501 (not part of this contrast) was launched exploratory before this "
          "registration; no full self-play run had started; gate jobs ran only smoke-size sp runs (3 updates for seed 601, dev-block Unseen profit about -13, no final eval), seen before these quantiles. Deals are the block T-7798 already opened. "
          "The smoke is gate job 1e82be02 (fresh venv, commit 42ed769, which differs from 2f433e6 only in gate.json and a "
          "queue VRAM default), arm sp_league on other deals than the baseline: it proves the format, not a value. "
          "scripts/t7833_bind.py was added after PREREG.md to write the bound number."),
    quantity=dict(key="t7833.sp_minus_baseline.unseen", metric="unseen_profit_diff", better="higher",
                  evaluator="2f433e67364b4377dc5a885b7099c9ea03d5040e", scorer_version="t7833_bind-v1", result=binding),
    quantiles=dict(q05=-15.0, q25=-8.0, q50=-4.0, q75=-1.0, q95=3.0),
    primary=dict(metric="unseen_profit_diff", rule=dict(below=-2.0, above=2.0),
                 effect="4 chips per game (the prior median, in either direction)",
                 method=("P(inconclusive) = prior mass in [-2, 2], taking 2 as the 6-seed t half-width: twice the 1.06 "
                         "that T-7798's paired Unseen contrast had, for noisier self-play seeds")),
    smoke=dict(result=str(R / "smoke/primary.json"), done=str(R / "smoke/primary.done"), venv="fresh"),
)
base = "http://127.0.0.1:8775/api/addons/platform/"
path, data = ("binding/dry-run", dict(result=binding, fixture=body["smoke"]["result"])) if "dry" in sys.argv else ("predict", body)
req = urllib.request.Request(base + path, json.dumps(data).encode(), {"content-type": "application/json"})
try:
    print(urllib.request.urlopen(req, timeout=60).read().decode())
except urllib.error.HTTPError as e:
    print(e.code, e.read().decode())

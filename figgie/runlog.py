"""rsrun logging for Figgie runs (rsrun run-dir format). Off unless FIGGIE_RSRUN=1.

On: rsrun writes <out>/rsrun/{run.json, metrics.jsonl, artifacts/} with git provenance. Boxes never talk to MLflow
and hold no credentials: the dir comes back with `compute fetch`, then the home machine runs `rs-ingest <dir>`.
Never raises: if rsrun is missing or refuses (dirty tree, unpushed commit, no git checkout), it warns and logs nothing.
Env: FIGGIE_RSRUN=1, FIGGIE_TRACK (experiment tsinghua/figgie/<track>, default adhoc), FIGGIE_RUN_NAME
(registration id or <ticket>-<short>-s<seed>), FIGGIE_KB_POST (KB post id), FIGGIE_PREDICTIONS (comma ids),
FIGGIE_REPO (git checkout to record, default this repo), and rsrun's own RS_* variables.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


class _Off:
    def log(self, *a, **k): pass
    def finish(self, *a, **k): pass
    def artifact(self, *a, **k): pass


def start(out, config, prefix_run=""):
    if os.environ.get("FIGGIE_RSRUN") != "1":
        return _Off()
    try:
        import rsrun
        cfg = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in config.items()}
        seed = cfg.get("seed") if isinstance(cfg.get("seed"), int) else None
        name = os.environ.get("FIGGIE_RUN_NAME") or (prefix_run + Path(out).name)
        preds = [p for p in os.environ.get("FIGGIE_PREDICTIONS", "").split(",") if p]
        exp_prefix = os.environ.get("FIGGIE_EXPERIMENT_PREFIX", "tsinghua/figgie/")
        if not exp_prefix.endswith("/"):
            exp_prefix += "/"
        tags = {}
        if os.environ.get("FIGGIE_TITLE"):
            tags["rs.title"] = os.environ["FIGGIE_TITLE"]
        run = rsrun.init(exp_prefix + os.environ.get("FIGGIE_TRACK", "adhoc"), name, config=cfg,
                         predictions=preds, seed=seed, out=Path(out) / "rsrun",
                         repo=os.environ.get("FIGGIE_REPO", str(REPO)), ticket=os.environ.get("COMPUTE_JOB"),
                         tags=tags or None, kind=os.environ.get("FIGGIE_KIND"))
        c = run.meta["code"]
        url = (c.get("remote_url") or "").removesuffix(".git").replace("git@github.com:", "https://github.com/")
        run.meta["links"] = {"commit_url": f"{url}/commit/{c['commit']}" if url else None,
                             "post": os.environ.get("FIGGIE_KB_POST")}
        run._write()
        return run
    except Exception as e:  # logging must never break a run
        print(f"[runlog] rsrun off: {e}", file=sys.stderr, flush=True)
        return _Off()


# train_log.jsonl keys -> tracker names. Counts and timings (episodes, pool size, seconds) are not metrics.
NAMES = dict(pg="policy_loss", vf="value_loss", ent="entropy", kl="approx_kl", clipfrac="clip_frac",
             reward="reward_per_step", profit="profit", win="win_rate", lifts="lifts", aux="aux_loss", aux_acc="aux_acc")
SKIP = {"sec", "episodes", "pool", "games", "n", "seed", "seeds", "n_games"}


def metrics(row, prefix, step_key):
    """Row of a JSONL log -> ({prefix/name: value}, step), numbers only, meta-counts dropped."""
    out = {f"{prefix}/{NAMES.get(k, k)}": v for k, v in row.items()
           if k != step_key and k not in SKIP and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return out, row.get(step_key)

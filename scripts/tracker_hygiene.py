"""Tracker and prediction hygiene for figgie-rl research runs: a pure core (data in, data out, no I/O).

Policy (Demis, 2026-12-16, via Geoff on T-7568):
- A job-level aggregate (e.g. causal_eval's pooled placebo contrasts) belongs to the parent run only. Each child
  run logs its own measured metrics. ``split_job_metrics`` enforces the split.
- A new research run must name a real commit. ``check_commit`` raises for "unknown"/empty/non-hex commits unless
  the run is a backfill or exploratory, where it returns a warning instead.
- Identical metric vectors across sibling runs are flagged, never rejected. A tie listed in ``documented_ties``
  (with a reason) is reported as a documented tie.
- A 90% interval wider than ``4 x`` the comparable pilot CI full width is flagged, never rejected. It needs a
  one-line reason before sealing, and it is scored at resolution like any other (``interval_score``). A missing
  pilot is recorded as such, not guessed.
"""
from __future__ import annotations

import math
import re

WIDTH_RATIO_FLAG = 4.0
_HEX = re.compile(r"^[0-9a-f]{40}$")  # full sha, as rsrun.init (platform 7369edf)


# ---- interval scoring -------------------------------------------------------------------------------------------

def interval_score(lo: float, hi: float, y: float, alpha: float = 0.10) -> float:
    """Winkler / Gneiting-Raftery interval score of a central (1 - alpha) interval. Lower is better.
    Width, plus 2/alpha times the miss distance when y falls outside."""
    if hi < lo:
        raise ValueError(f"interval [{lo}, {hi}] has hi < lo")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    s = hi - lo
    if y < lo:
        s += 2.0 / alpha * (lo - y)
    elif y > hi:
        s += 2.0 / alpha * (y - hi)
    return s


def median_error(median: float, y: float) -> float:
    """Signed error of the stated (or implied) median: observed minus median."""
    return y - median


def score_prediction(pred: dict, y: float) -> dict:
    """Score one prediction {id, lo, hi, median?, level?}. With no stated median the midpoint is used and marked
    implied. With no stated level, alpha = 0.10 is assumed and marked so (the score is then a convention)."""
    lo, hi = float(pred["lo"]), float(pred["hi"])
    level = pred.get("level")
    alpha = 1.0 - float(level) if level is not None else 0.10
    med = pred.get("median")
    out = dict(
        id=pred.get("id"), lo=lo, hi=hi, observed=y, hit=lo <= y <= hi, width=hi - lo,
        interval_score=round(interval_score(lo, hi, y, alpha), 4),
        level=1.0 - alpha, level_stated=level is not None,
        median=float(med) if med is not None else (lo + hi) / 2, median_stated=med is not None,
    )
    out["median_error"] = round(median_error(out["median"], y), 4)
    return out


def score_predictions(preds: list[dict], observed: dict) -> dict:
    rows = [score_prediction(p, observed[p["id"]]) for p in preds if p["id"] in observed]
    n = len(rows)
    return dict(
        rows=rows,
        n=n,
        hits=sum(r["hit"] for r in rows),
        mean_interval_score=round(sum(r["interval_score"] for r in rows) / n, 4) if n else None,
        median_abs_median_error=_median([abs(r["median_error"]) for r in rows]) if n else None,
        any_level_assumed=any(not r["level_stated"] for r in rows),
    )


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return round(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2, 4)


# ---- seal-time width check (flag, never reject) -----------------------------------------------------------------

def width_check(lo: float, hi: float, pilot_ci_full_width: float | None, *, reason: str | None = None,
                ratio: float = WIDTH_RATIO_FLAG) -> dict:
    """Status of a 90% interval against its comparable pilot. Never raises on width.

    ok                    width <= ratio x pilot CI full width
    flagged_with_reason   wider, and a one-line reason is recorded
    flagged_needs_reason  wider, no reason yet: fix before sealing (the interval is still sealable and scored)
    no_pilot              no comparable pilot: documented as missing
    """
    width = hi - lo
    if pilot_ci_full_width is None or not math.isfinite(pilot_ci_full_width) or pilot_ci_full_width <= 0:
        return dict(status="no_pilot", width=width, pilot_ci_full_width=None, ratio=None, reason=reason)
    r = width / pilot_ci_full_width
    if r <= ratio:
        status = "ok"
    elif reason and reason.strip() and "\n" not in reason.strip():
        status = "flagged_with_reason"
    else:
        status = "flagged_needs_reason"
    return dict(status=status, width=width, pilot_ci_full_width=pilot_ci_full_width, ratio=round(r, 3),
                reason=reason)


# ---- commit validation ------------------------------------------------------------------------------------------

class CommitError(ValueError):
    pass


def check_commit(code: dict, *, backfill: bool = False, exploratory: bool = False) -> list[str]:
    """Raise CommitError when a new research run has no real commit. Backfills and exploratory runs get warnings."""
    commit = str(code.get("commit") or "").strip().lower()
    problems = []
    if not _HEX.match(commit):
        problems.append(f"commit {commit or '<empty>'!r} is not a git sha")
    if code.get("dirty"):
        problems.append("working tree dirty")
    if problems and not (backfill or exploratory):
        raise CommitError("new research run: " + "; ".join(problems))
    return problems


# ---- parent-only aggregates and sibling duplicates --------------------------------------------------------------

def split_job_metrics(parent_summary: dict, per_run: dict[str, dict]) -> tuple[dict, dict[str, dict]]:
    """Return (parent metrics, {child: metrics}). Raises if a child carries any aggregate key or value set copied
    from the parent summary, so a job aggregate can't be stamped onto every child again."""
    parent = dict(parent_summary)
    pkeys = set(parent)
    children = {}
    for name, m in per_run.items():
        leaked = pkeys & set(m)
        if leaked:
            raise ValueError(f"child {name} carries parent aggregate keys {sorted(leaked)}")
        children[name] = dict(m)
    return parent, children


def find_sibling_duplicates(runs: dict[str, dict], *, prefix: str | None = None,
                            documented_ties: dict[frozenset, str] | None = None, min_keys: int = 1) -> list[dict]:
    """Groups of sibling runs (2+) whose metric vectors (keys under ``prefix``) are identical. Flags only.

    Each group: {runs, keys, status: "suspicious" | "documented_tie", reason}. A tie is documented when its exact
    run set is a key of ``documented_ties``.
    """
    documented_ties = documented_ties or {}
    groups: dict[tuple, list[str]] = {}
    for name, m in runs.items():
        vec = tuple(sorted((k, _norm(v)) for k, v in m.items() if prefix is None or k.startswith(prefix)))
        if len(vec) >= min_keys:
            groups.setdefault(vec, []).append(name)
    out = []
    for vec, names in groups.items():
        if len(names) < 2:
            continue
        key = frozenset(names)
        reason = documented_ties.get(key)
        out.append(dict(runs=sorted(names), keys=[k for k, _ in vec],
                        status="documented_tie" if reason else "suspicious", reason=reason))
    return sorted(out, key=lambda g: g["runs"])


def _norm(v):
    return round(float(v), 9) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


# ---- commit recovery from file hashes ---------------------------------------------------------------------------

def commits_matching_hashes(file_hashes: dict[str, str], tree_hashes: dict[str, dict[str, str | None]],
                            commit_times: dict[str, float], run_time: float) -> dict:
    """Commits whose bytes match every hashed file and that predate the run. Provable only if exactly one."""
    files = [f for f in file_hashes if not f.startswith("_")]
    match = [c for c, th in tree_hashes.items() if all(th.get(f) == file_hashes[f] for f in files)]
    before = sorted((c for c in match if commit_times[c] <= run_time), key=lambda c: commit_times[c])
    return dict(n_files=len(files), matching=sorted(match), before_run=before,
                provable=len(before) == 1, commit=before[0] if len(before) == 1 else None)

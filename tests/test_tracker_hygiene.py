import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tracker_hygiene import (  # noqa: E402
    CommitError, check_commit, commits_matching_hashes, find_sibling_duplicates, interval_score,
    score_predictions, split_job_metrics, width_check,
)

# T-5894 sealed intervals (CONFIRM_DESIGN rev 2) and pooled T_clean_rs observations (CONFIRM_RESULT).
SEALED = {"P1": (4, 20), "P2": (3, 17), "P3": (-4, 12), "P4": (8, 26), "P5": (-4, 6), "P6": (65, 93),
          "P7": (-5, 5), "P8": (5, 22)}
OBS = {"P1": 9.93, "P2": 8.75, "P3": 8.26, "P4": 18.19, "P5": 2.81, "P6": 77.46, "P7": 0.80, "P8": 16.52}
# Pilot (2 seeds) 95% half-widths from CONFIRM_DESIGN "What the pilot found".
PILOT_HALF = {"P1": 31.6, "P2": 15.7, "P3": 45.1, "P4": 13.5, "P5": 15.7, "P6": 27.2, "P7": 6.6, "P8": 10.0}


def test_interval_score_hit_is_width_and_miss_is_penalised():
    assert interval_score(0, 10, 5) == 10
    assert interval_score(0, 10, 12, alpha=0.1) == pytest.approx(10 + 20 * 2)
    assert interval_score(0, 10, -1, alpha=0.5) == pytest.approx(10 + 4 * 1)
    with pytest.raises(ValueError):
        interval_score(3, 1, 2)


def test_t5894_scores_8_of_8_with_assumed_level_and_implied_median():
    preds = [dict(id=k, lo=lo, hi=hi) for k, (lo, hi) in SEALED.items()]
    s = score_predictions(preds, OBS)
    assert s["hits"] == 8 and s["n"] == 8
    assert s["any_level_assumed"]  # the seal states no coverage level
    by = {r["id"]: r for r in s["rows"]}
    assert by["P1"]["interval_score"] == 16 and not by["P1"]["median_stated"]
    assert by["P3"]["median_error"] == pytest.approx(8.26 - 4)
    assert s["mean_interval_score"] == pytest.approx(sum(hi - lo for lo, hi in SEALED.values()) / 8)


def test_width_flag_never_rejects_and_needs_one_line_reason():
    assert width_check(0, 10, 5)["status"] == "ok"
    assert width_check(0, 30, 5)["status"] == "flagged_needs_reason"
    assert width_check(0, 30, 5, reason="seed SD unknown, 2-seed pilot")["status"] == "flagged_with_reason"
    assert width_check(0, 30, 5, reason="two\nlines")["status"] == "flagged_needs_reason"
    assert width_check(0, 30, None)["status"] == "no_pilot"


def test_t5894_intervals_within_4x_pilot_ci():
    for k, (lo, hi) in SEALED.items():
        assert width_check(lo, hi, 2 * PILOT_HALF[k])["status"] == "ok", k


def test_check_commit():
    assert check_commit({"commit": "11aa2c3d4ebf4178b8899e759905c7c3af03aac4", "dirty": False}) == []
    with pytest.raises(CommitError):
        check_commit({"commit": "unknown"})
    with pytest.raises(CommitError):
        check_commit({"commit": "11aa2c3", "dirty": True})
    assert check_commit({"commit": "unknown"}, backfill=True)  # warning, no raise
    assert check_commit({"commit": ""}, exploratory=True)


def test_parent_only_aggregate():
    parent = {"placebo_eval/a_minus_gru": 2.156, "placebo_eval/b_minus_none": -0.581}
    good = {"none_s1": {"eval/profit": 11.99}, "none_s2": {"eval/profit": 13.75}}
    p, c = split_job_metrics(parent, good)
    assert p == parent and c == good
    with pytest.raises(ValueError):
        split_job_metrics(parent, {"none_s1": {"placebo_eval/a_minus_gru": 2.156}})


def test_duplicates_flag_the_15_copied_vectors_but_not_real_per_run_profits():
    agg = {"placebo_eval/a_minus_gru": 2.156, "placebo_eval/b_minus_none": -0.581}
    copied = {f"{a}_s{s}": dict(agg) for a in ("none", "oracle", "b", "gru", "a") for s in (1, 2, 3)}
    g = find_sibling_duplicates(copied, prefix="placebo_eval/")
    assert len(g) == 1 and len(g[0]["runs"]) == 15 and g[0]["status"] == "suspicious"
    real = {"none_s1": {"eval/profit": 11.99}, "b_s3": {"eval/profit": 10.36}, "none_s3": {"eval/profit": 9.54}}
    assert find_sibling_duplicates(real) == []


def test_documented_tie_is_not_suspicious():
    runs = {"b_s1": {"eval/profit": 9.54}, "none_s3": {"eval/profit": 9.54}}  # a real coincidence in the data
    g = find_sibling_duplicates(runs)
    assert g[0]["status"] == "suspicious"
    g = find_sibling_duplicates(runs, documented_ties={frozenset(runs): "3000-game means tie at 2 dp"})
    assert g[0]["status"] == "documented_tie"


def test_commit_recovery_needs_a_unique_pre_run_match():
    fh = {"a.py": "h1", "b.py": "h2"}
    trees = {"c1": {"a.py": "h1", "b.py": "h2"}, "c2": {"a.py": "h1", "b.py": "h2"}, "c3": {"a.py": "x"}}
    times = {"c1": 1.0, "c2": 2.0, "c3": 0.5}
    r = commits_matching_hashes(fh, trees, times, run_time=3.0)
    assert r["before_run"] == ["c1", "c2"] and not r["provable"]
    r = commits_matching_hashes(fh, trees, times, run_time=1.5)
    assert r["provable"] and r["commit"] == "c1"


def test_simple_rsrun_refuses_unknown_commit_for_new_runs(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import neon_e1_voi as m

    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "PROVENANCE.json").write_text('{"repo": "figgie-rl", "commit": "unknown", "dirty": false}')
    monkeypatch.delenv("COMPUTE_EXPLORATORY", raising=False)
    with pytest.raises(CommitError):
        m._SimpleRSRun("p", "n", {}, tmp_path / "r")
    monkeypatch.setenv("COMPUTE_EXPLORATORY", "1")
    run = m._SimpleRSRun("p", "n", {}, tmp_path / "r2")
    assert run.meta["code"]["commit_warnings"]


def test_short_sha_refused_like_rsrun():
    with pytest.raises(CommitError):
        check_commit({"commit": "11aa2c3", "dirty": False})

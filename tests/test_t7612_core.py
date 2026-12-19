"""T-7612 figures: the normalisation, the seed intervals and the trial parser (pure core, no files)."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t7612_core as C  # noqa: E402


def test_t_interval_matches_the_textbook_value():
    e = C.t_interval([1.0, 2.0, 3.0])           # sd 1, t(0.975, 2) = 4.302653
    half = 4.302652729911275 / math.sqrt(3)
    assert e.mean == 2.0 and e.n == 3
    assert e.lo == pytest.approx(2 - half) and e.hi == pytest.approx(2 + half)
    with pytest.raises(ValueError):
        C.t_interval([1.0])


def test_share_is_0_at_the_baseline_and_100_at_the_oracle():
    base, oracle = {1: 10.0, 2: 12.0}, {1: 90.0, 2: 112.0}
    assert C.oracle_share(base, base, oracle, "higher") == {1: 0.0, 2: 0.0}
    assert C.oracle_share(oracle, base, oracle, "higher") == {1: 100.0, 2: 100.0}
    assert C.oracle_share({1: 30.0, 2: 37.0}, base, oracle, "higher") == {1: 25.0, 2: 25.0}


def test_regret_is_lower_is_better():
    assert C.paired_gain({0: 0.1}, {0: 0.4}, "lower")[0] == pytest.approx(0.3)
    assert C.oracle_share({0: 0.1}, {0: 0.4}, {0: 0.0}, "lower")[0] == pytest.approx(75)
    assert C.range_share({0: 0.3}, {0: 0.0}, 0.6, "lower")[0] == pytest.approx(50)


def test_bad_pairs_are_refused():
    with pytest.raises(ValueError):
        C.paired_gain({1: 1.0}, {2: 1.0}, "higher")
    with pytest.raises(ValueError):
        C.oracle_share({1: 1.0}, {1: 2.0}, {1: 2.0}, "higher")
    assert C.why_excluded({1: 1, 2: 1, 3: 1}, None) == "no matched no-belief baseline"
    assert C.why_excluded({1: 1, 2: 1}, {1: 1, 2: 1}) == "only 2 paired seeds"
    assert C.why_excluded({1: 1, 2: 1, 3: 1}, {1: 1, 2: 1, 3: 1}) is None


def test_gap_by_game_uses_shared_games_and_sums_to_the_total():
    rows = C.gap_by_game({"x": 3.0, "y": 1.0, "z": 9.0}, {"x": 0.0, "y": 0.0})
    assert [r["game"] for r in rows] == ["x", "y"]
    assert [r["share"] for r in rows] == [0.75, 0.25]


def test_parse_trials_joins_and_drops_unscored():
    p = dict(clip_coef=0.1, learning_rate=1e-3)
    rec = [dict(kind="ask", ids=[0, 1], params=[p, p]),
           dict(kind="tell", id=0, score=2.0, cost_steps=8, score_ci95=1.0)]
    assert C.parse_trials(rec) == [dict(trial=0, clip=0.1, lr=1e-3, score=2.0, ci95=1.0, steps=8)]
    with pytest.raises(ValueError):
        C.parse_trials(rec + [rec[1]])


def test_spread_ties_keeps_the_centre_and_single_points():
    j = C.spread_ties([0.2, 0.2, 0.2, 0.4], 0.1, 0.3)
    assert j[1] == pytest.approx(0.2) and j[3] == pytest.approx(0.4)
    assert j[0] * j[2] == pytest.approx(0.04)


def test_spread_ties_never_moves_a_point_past_the_cap():
    v = C.spread_ties([0.025] * 20, 0.12, 0.3)
    assert max(v) == pytest.approx(0.025 * 2 ** 0.3) and min(v) == pytest.approx(0.025 * 2 ** -0.3)


def test_mean_by_seed_averages_conditions_and_rejects_unmatched_seeds():
    assert C.mean_by_seed([{1: 2.0, 2: 4.0}, {1: 4.0, 2: 0.0}]) == {1: 3.0, 2: 2.0}
    with pytest.raises(ValueError):
        C.mean_by_seed([{1: 2.0}, {2: 4.0}])

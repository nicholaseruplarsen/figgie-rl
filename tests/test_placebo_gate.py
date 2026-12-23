import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import placebo_gate as P  # noqa: E402


def noise(mu, n=400, sd=1.0, seed=0):
    r = random.Random(seed)
    return [r.gauss(mu, sd) for _ in range(n)]


def gate(*mus, margin=1.0, n=400, planned=None):
    c = {f"c{i}": dict(values=noise(m, n, seed=i)) for i, m in enumerate(mus)}
    return P.gate(c, margin, planned or len(c))


def test_t_quantiles_match_tables():
    for p, df, want in ((0.975, 7, 2.3646), (0.95, 3, 2.3534), (0.975, 1, 12.706), (0.99375, 10, 3.0382), (0.975, 999, 1.9623)):
        assert P.t_quantile(p, df) == pytest.approx(want, abs=2e-3)


def test_pass_needs_every_interval_inside():
    assert gate(0.0, 0.1, -0.1)["outcome"] == "pass"


def test_a_trivial_offset_with_much_data_passes_where_v2_failed():
    g = gate(0.2, n=4000)
    assert g["checks"]["c0"]["ci"][0] > 0 and g["outcome"] == "pass"


def test_fail_needs_an_interval_wholly_outside():
    assert gate(0.0, 2.0)["outcome"] == "fail"
    assert gate(0.0, -2.0)["outcome"] == "fail"


def test_inconclusive_when_an_interval_crosses_the_margin():
    assert gate(1.0)["outcome"] == "inconclusive"
    assert gate(0.0, n=3)["outcome"] == "inconclusive"
    assert gate(0.0, 1.0)["outcome"] == "inconclusive"


def test_more_checks_widen_every_interval():
    one, four = (P.interval(noise(0), 0, k) for k in (1, 4))
    assert four[1] - four[0] > one[1] - one[0]


def test_changed_check_count_or_missing_margin_is_refused():
    with pytest.raises(ValueError, match="planned 4"):
        gate(0.0, planned=4)
    with pytest.raises(ValueError, match="margin"):
        gate(0.0, margin=0)


def test_false_alarm_rate_at_the_margin_is_at_most_5_percent():
    """Worst harmless case: all four true offsets sit exactly on the margin, 30 units each."""
    r, fails, reps = random.Random(1), 0, 3000
    q = P.t_quantile(1 - 0.05 / 8, 29)
    for _ in range(reps):
        bad = False
        for _ in range(4):
            xs = [r.gauss(1.0, 1.0) for _ in range(30)]
            m, h = P.mean(xs), q * P.stdev(xs) / 30 ** 0.5
            bad |= P.check([m - h, m + h], 1.0) == "fail"
        fails += bad
    assert fails / reps <= 0.05


def test_verdict_is_bound_to_the_gate():
    assert P.bind("memory helps", "pass") == "memory helps"
    assert P.bind("memory helps", "fail") == "invalid"
    assert P.bind("memory helps", "inconclusive").startswith("inconclusive")

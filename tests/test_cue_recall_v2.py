import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cue_recall_v2 as C  # noqa: E402

X = np.random.default_rng(1).standard_normal((50, 240, 6)).astype(np.float32)


def test_cue_touches_decision_0_only():
    Xc, cue = C.add_cue(X, 0)
    assert C.same_bytes(X[:, 1:], Xc[:, 1:]) and set(cue) == {0, 1, 2, 3}
    assert (X[:, 0] != Xc[:, 0]).any(axis=1).all()


def test_memoryless_state_is_clean_and_a_carrying_state_is_caught():
    Xc, _ = C.add_cue(X, 0)
    assert C.leak_report(X, Xc, lambda x, t: np.tanh(x[:, t]))["clean"]
    assert not C.leak_report(X, Xc, lambda x, t: x[:, :t + 1].sum(1))["clean"]


def test_a_single_changed_bit_after_decision_0_is_caught():
    Xc, _ = C.add_cue(X, 0)
    Xc[7, 100, 2] = np.nextafter(Xc[7, 100, 2], np.float32(9))
    assert not C.leak_report(X, Xc, lambda x, t: np.zeros(1))["clean"]


def scores(p, n=10_000):
    k = round(n * p / 100)
    return [100.0] * k + [0.0] * (n - k)


def nets(none=25.0, mem=60.0, shown=99.0):
    return {f"{a}/s{s}": {t: scores(shown if t == 0 else none if a == "none" else mem) for t in C.AT}
            for a in ("none", "mingru", "gru") for s in C.SEEDS}


def test_pass_gives_verdicts():
    r = C.verdicts(nets(), True)
    assert r["gate"] == "pass" and {c["verdict"] for c in r["cells"].values()} == {"carries the cue"}
    assert {c["verdict"] for c in C.verdicts(nets(mem=25), True)["cells"].values()} == {"does not carry the cue"}
    assert {c["verdict"] for c in C.verdicts(nets(mem=28), True)["cells"].values()} == {"unresolved"}


def test_leak_bad_control_or_bad_placebo_invalidate():
    for r in (C.verdicts(nets(), False), C.verdicts(nets(shown=35), True), C.verdicts(nets(none=35), True)):
        assert r["gate"] == "fail" and {c["verdict"] for c in r["cells"].values()} == {"invalid"}


def test_placebo_near_the_margin_is_inconclusive():
    r = C.verdicts(nets(none=28), True)
    assert r["gate"] == "inconclusive" and all(c["verdict"].startswith("inconclusive") for c in r["cells"].values())


def test_one_failing_seed_is_not_hidden_by_the_mean():
    n = nets()
    n["gru/s2"][239] = scores(25)
    r = C.verdicts(n, True)
    assert r["cells"]["gru@239"]["verdict"] == "unresolved" and r["cells"]["mingru@239"]["verdict"] == "carries the cue"


def test_missing_net_is_refused():
    n = nets()
    del n["gru/s1"]
    with pytest.raises(ValueError, match="gru/s1"):
        C.verdicts(n, True)

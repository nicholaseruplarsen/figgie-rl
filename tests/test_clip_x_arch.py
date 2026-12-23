import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import clip_core as C  # noqa: E402


def fake(effect):
    return {(a, c, s): {t: [s % 7 + (effect if c == C.CLIPS[1] else 0) + d for d in (-1.0, 1.0)] for t in C.TABLES}
            for a, c, s in C.grid()}


def test_grid_and_deals():
    assert len(C.grid()) == 36 == len({C.run_name(*k) for k in C.grid()})
    blocks = [C.eval_deals(s) for s in C.SEEDS]
    assert blocks[0][0] == 3_000_000 and blocks[-1][-1] == 3_053_999
    assert len({d for b in blocks for d in b}) == 6 * C.EVAL_DEALS


def test_paired_effect_is_low_minus_standard():
    res = C.score(fake(3.0))
    assert all(abs(r["mean"] - 3.0) < 1e-9 and r["verdict"] == "low clip better" for r in res["pooled"] + res["cells"])
    assert all(abs(r["mean"]) < 1e-9 for r in res["interaction"])


def test_no_effect_is_unresolved():
    assert all(r["verdict"] == "unresolved" for r in C.score(fake(0.0))["pooled"])


def test_t_and_holm():
    assert abs(C.t_sf2(3.182, 3) - 0.05) < 1e-3 and abs(C.t_sf2(4.303, 2) - 0.05) < 1e-3
    assert abs(C.t_sf2(12.706, 1) - 0.05) < 1e-3 and abs(C.t_sf2(2.571, 5) - 0.05) < 1e-3
    assert abs(C.t_sf2(2.776, 4) - 0.05) < 1e-3
    assert [round(p, 9) for p in C.holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06]


def test_refuses_a_partial_grid():
    p = fake(1.0)
    p.pop(next(iter(p)))
    try:
        C.score(p)
    except ValueError:
        return
    raise AssertionError("scored a partial grid")

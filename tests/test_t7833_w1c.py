import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import t7833_w1c as W  # noqa: E402


def test_unseen_table_has_no_adaptive_mm():
    assert "fig.AdaptiveMM" not in W.UNSEEN and len(W.UNSEEN) == 3


def test_deal_blocks_are_fresh_and_disjoint():
    blocks = [set(W.final_deals(s)) for s in W.SEEDS]
    assert min(map(min, blocks)) >= 5_000_000
    assert len(set().union(*blocks)) == 5 * W.FINAL_DEALS
    assert max(map(max, blocks)) < W.DEV_FIRST


def test_belief_summary_splits_late_turns():
    extra = dict(belief_tick=[0, 200], belief_conf=[0.5, 0.9], belief_hit=[True, False],
                 belief_nll=[1.0, 2.0], count_nll=[2.0, 1.0])
    s = W.belief_summary(extra)
    assert s["all"] == dict(turns=2, confidence=0.7, accuracy=0.5, bit_gap=0.0)
    assert s["late"]["turns"] == 1 and s["late"]["confidence"] == 0.9 and s["late"]["accuracy"] == 0.0
    assert s["late"]["bit_gap"] < 0

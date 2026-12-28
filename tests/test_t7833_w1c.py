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

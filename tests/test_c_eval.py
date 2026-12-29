"""The C evaluator against eval_ckpt_on_table, deal by deal, with the repo's PPO checkpoint."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import neon_e2b_train_eval as N  # noqa: E402

from figgie.c_eval import eval_table  # noqa: E402

REF = str(ROOT / "checkpoints/ppo_v2.pt")


@pytest.mark.parametrize("table", ["T_clean_rs", "T_eval", "T_heldout"])
def test_same_profit_on_every_deal(table):
    deals = list(range(2_900_000, 2_900_040))
    old = N.eval_ckpt_on_table(REF, table, REF, deals, 4)
    new = eval_table(REF, REF, table, deals, workers=2, chunk=20)
    assert int((old != new).sum()) == 0, np.flatnonzero(old != new)

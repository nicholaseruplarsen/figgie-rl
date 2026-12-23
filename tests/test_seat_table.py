import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from neon_e2b_train_eval import TABLES, seat_table  # noqa: E402


def test_rs_keeps_ego_seat_and_table_members():
    for g in range(400):
        fixed, rs = seat_table("T_clean", g), seat_table("T_clean_rs", g)
        assert fixed.index("EGO") == rs.index("EGO")
        assert sorted(fixed) == sorted(rs)


def test_rs_breaks_fixed_offset():
    nxt = Counter()
    for g in range(3000):
        s = seat_table("T_clean_rs", g)
        nxt[s[(s.index("EGO") + 1) % 4]] += 1
    assert set(nxt) == set(TABLES["T_clean"]) and min(nxt.values()) > 850
    assert all(seat_table("T_clean", g)[(seat_table("T_clean", g).index("EGO") + 1) % 4] == "Bayesian"
               for g in range(8))

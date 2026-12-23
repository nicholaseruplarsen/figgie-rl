"""T-7585: the dr training pool matches the DR encoder's seat distribution and the tclean draws are unchanged."""
import pathlib
import random

from figgie.rl.train import DR_EXCLUDED, DR_P_TCLEAN, DR_POOL, HEUR_POOLS, heur_name


def test_dr_pool_has_no_excluded_agent():
    assert not set(DR_POOL) & set(DR_EXCLUDED)
    assert {"fb.PotMM", "fa.TheHoarder"} <= set(DR_EXCLUDED)


def test_dr_pool_matches_unseen_adapt():
    text = (pathlib.Path(__file__).resolve().parents[1] / "scripts/unseen_adapt.py").read_text()
    for name in DR_POOL:
        assert f'"{name}"' in text
    assert "default=0.3" in text and DR_P_TCLEAN == 0.3


def test_dr_draws_stay_in_pool():
    rng = random.Random(0)
    names = [heur_name(rng, "dr") for _ in range(20_000)]
    assert set(names) <= set(DR_POOL)
    share = sum(n in HEUR_POOLS["tclean"] for n in names) / len(names)
    assert abs(share - (DR_P_TCLEAN + (1 - DR_P_TCLEAN) * 3 / len(DR_POOL))) < 0.015


def test_tclean_draws_unchanged():
    a, b = random.Random(7), random.Random(7)
    assert [heur_name(a, "tclean") for _ in range(500)] == [b.choice(HEUR_POOLS["tclean"]) for _ in range(500)]

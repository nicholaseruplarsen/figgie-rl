import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t7833_queue as Q  # noqa: E402

LIM = SimpleNamespace(per_card=3, vram_sp=14.0, vram_c=4.0, keep_free=10.0, cores=6, max_cores=32, ram=8.0,
                      max_ram=100.0, max_load=80.0)
FREE = dict(free_gb=80.0, foreign=False)


def test_every_run_once_seed_by_seed():
    jobs = Q.jobs()
    assert len(jobs) == len(set(jobs)) == 66
    assert {s for _, _, s in jobs[:11]} == {601, 501}


def test_spreads_over_cards_and_respects_limits():
    assert Q.pick_card("sp", {"2": FREE, "5": FREE}, [("sp", "2")], 0, LIM) == "5"
    assert Q.pick_card("c", {"2": FREE}, [], 80, LIM) is None                      # server load
    assert Q.pick_card("c", {"2": FREE}, [("c", "2")] * 3, 0, LIM) is None         # per card
    assert Q.pick_card("c", {"2": FREE, "5": FREE}, [("c", "2")] * 3 + [("c", "5")] * 2, 0, LIM) is None  # cores
    assert Q.pick_card("sp", {"2": dict(free_gb=23.0, foreign=False)}, [], 0, LIM) is None      # keeps 10 GB free
    assert Q.pick_card("c", {"2": dict(free_gb=80.0, foreign=True)}, [], 0, LIM) is None

from figgie import runlog


def test_metrics_keeps_episodes_and_skips_meta_counts():
    row = {
        "update": 12,
        "sec": 7.5,
        "episodes": 64,
        "profit": 11.25,
        "win": 0.25,
        "pg": -0.01,
        "pool": 3,
        "games": 100,
        "n": 4,
        "seed": 301,
        "flag": True,
        "note": "ok",
    }
    out, step = runlog.metrics(row, "train", "update")
    assert step == 12
    assert out == {
        "train/episodes": 64,
        "train/profit": 11.25,
        "train/win_rate": 0.25,
        "train/policy_loss": -0.01,
    }
    assert "episodes" not in runlog.SKIP

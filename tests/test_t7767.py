"""T-7767: the saturation core, the snapshot follower with stubbed games, and the scorer on made-up runs."""
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import t7767_core as C  # noqa: E402
import t7767_run as R  # noqa: E402
import t7767_score as S  # noqa: E402
import t7767_synth as Y  # noqa: E402


# ---------------------------------------------------------------- core
def test_horizon_is_the_largest_common_snapshot():
    assert C.horizon([3250, 2990, 5000]) == 2750
    assert C.horizon([6000, 4000]) == 3000
    assert C.horizon([6000, 4000], 6000) == 4000 and C.horizon([]) == 0


def test_kl_cusum_needs_sustained_low_drift():
    assert C.low_kl_cusum([(250 * i, 0.02) for i in range(1, 25)])["at"] is None
    assert C.low_kl_cusum([(250, 1.0), (500, 0.005), (750, 0.005), (1000, 0.005)])["at"] == 750
    assert C.low_kl_cusum([(250, 0.005), (500, 0.5), (750, 0.005)])["at"] is None
    assert C.low_kl_cusum([(250, 0.0)])["at"] == 250


def test_lag_exponent_separates_directed_from_random_motion():
    for q in (0, 1, 2):
        kl = {(1000, 750): 0.1, (1000, 500): 0.1 * 2 ** q}
        assert C.lag_exponent(kl, 1000) == pytest.approx(q)
    assert C.lag_exponent({}, 1000) is None


def test_blocks_use_complete_blocks_only():
    rows = [dict(update=u, profit=float(u > 250)) for u in range(1, 700)]
    assert C.blocks(rows) == [(250, 0.0), (500, 1.0)]


def test_flat_llr_ignores_the_level_and_matches_brute_force():
    ys, g, s = [3.0, 4.5, 3.2, 5.0], 1.0, 1.3
    sse = lambda k: (lambda d: sum((x - sum(d) / 4) ** 2 for x in d))([y - k * i for i, y in enumerate(ys)])   # noqa: E731
    assert C.flat_llr(ys, g, s) == pytest.approx((sse(g) - sse(0)) / (2 * s * s))
    assert C.flat_llr([y + 50 for y in ys], g, s) == pytest.approx(C.flat_llr(ys, g, s))


def test_profit_trigger_rates():
    r = random.Random(3)

    def rate(gain):
        return sum(C.flat_cusum([(1000 + 250 * i, gain * i + r.gauss(0, 1.2)) for i in range(1, 21)])["at"] is not None for _ in range(300)) / 300
    assert rate(1.0) < 0.06 and rate(0.0) > 0.95


def test_profit_trigger_ignores_the_first_1000_updates():
    assert C.flat_cusum([(250 * i, 0.0) for i in range(1, 5)])["path"] == []


def test_headroom_recovers_a_power_law_and_flags_a_line():
    f = C.headroom([(t, 30 - 8 * (t / 1000) ** -0.5) for t in range(250, 6001, 250)])
    assert f["identified"] and f["beta"] == pytest.approx(0.5) and f["rinf"] == pytest.approx(30) and f["headroom"] == pytest.approx(8 * 6 ** -0.5)
    g = C.headroom([(t, t / 100) for t in range(250, 3001, 250)])
    assert not g["identified"] and g["hi"] is None


def test_pooled_interval_and_p_value():
    iv, sd, df = C.pooled_intervals(dict(a=[1.0, 3.0], b=[0.0, 2.0], c=[5.0, 7.0], d=[2.0, 4.0]))
    assert df == 4 and sd == pytest.approx(math.sqrt(2)) and iv["a"]["ci"][1] - 2 == pytest.approx(2.7764, rel=1e-3)
    assert C.t_two_sided(2.7764, 4) == pytest.approx(0.05, abs=1e-4) and C.t_two_sided(0, 4) == 1
    assert C.holm(dict(a=0.01, b=0.04, c=0.03)) == pytest.approx(dict(a=0.03, c=0.06, b=0.06))


def test_forecast_scaling():
    p = dict(lo=15, median=30, hi=48, ref_half=5.8)
    assert C.scale_forecast(p, 1000, 3000) == pytest.approx(p)
    q = C.scale_forecast(p, 3000, 6000)
    assert q["median"] == pytest.approx(30 * math.log(2) / math.log(3)) and q["hi"] - q["lo"] == pytest.approx(33)


def test_register_shows_the_test_deals_as_shared_with_t7768():
    """Both studies reserved these deals on parallel branches and T-7768 opened them first (DEVIATIONS entry 7)."""
    import deal_blocks as B
    rows = B.parse(B.REGISTER.read_text())
    for s in C.SEEDS:
        d = C.eval_deals(s)
        assert "belong to T-7768" in B.confirm_problem(rows, C.STUDY, d[0], d[-1])
    for lo, n in (C.CURVE_DEALS, C.BANK_DEALS, (C.SMOKE_DEALS, 4)):
        hit = [r for r in rows if r["first"] <= lo and lo + n - 1 <= r["last"]]
        assert any(C.STUDY in r["studies"] for r in hit) and all(r["status"] == "development" for r in hit)


# ---------------------------------------------------------------- runner, with games stubbed out
def test_clean_log_drops_torn_and_repeated_lines(tmp_path):
    f = tmp_path / "log.jsonl"
    f.write_text('{"update": 1}\n{"update": 2}\n{"update": 3}\n{"upd')
    assert R.clean_log(f, 2) == [{"update": 1}, {"update": 2}] and f.read_text().count("\n") == 2


def test_mean_kl_against_torch():
    a, b = (torch.log_softmax(torch.randn(4, 3, 9, dtype=torch.double), -1) for _ in range(2))
    want = torch.distributions.kl_divergence(*(torch.distributions.Categorical(logits=x) for x in (a, b))).mean()
    assert R.mean_kl(a, b) == pytest.approx(float(want)) and R.mean_kl(a, a) == 0 and R.mean_kl(a, b) > 0


def fake_runs(out, us):
    """Snapshots of small random nets in the smoke layout. No game is played."""
    from figgie.rl.policy import ActorCritic
    for m in C.ARMS:
        run = out / "train" / f"{m}_s401"
        (run / "snaps").mkdir(parents=True)
        torch.manual_seed(0)
        for u in us:
            net = ActorCritic(obs_dim=85, hidden=16, feat="oracle" if m == "oracle" else "x")
            torch.save(dict(config=net.config, state_dict=net.state_dict()), run / f"snaps/u{u}.pt")
        (run / "provenance.json").write_text(json.dumps(dict(commit="abc", smoke=True)))


def test_follow_finishes_every_file_and_resumes(tmp_path, monkeypatch, capsys):
    import argparse
    import neon_e2b_train_eval as N
    import numpy as np
    monkeypatch.setattr(R, "stamp", lambda: dict(commit="abc", host="test"))
    monkeypatch.setattr(R, "check_inputs", lambda: None)
    seen = []

    def play(ckpt, table, ref, deals, workers):
        seen.append(torch.load(ckpt, weights_only=True)["config"]["feat"])
        return np.array(deals, dtype=float)
    monkeypatch.setattr(N, "eval_ckpt_on_table", play)
    g = torch.Generator().manual_seed(0)
    bank = (torch.randn(6, 2, 85, generator=g), torch.ones(6, 2, 257, dtype=torch.bool))
    monkeypatch.setattr(R, "record_bank", lambda ckpt, deals: bank)
    monkeypatch.chdir(tmp_path)
    fake_runs(tmp_path, (0, 2, 4))
    a = argparse.Namespace(out=str(tmp_path), procs=2, smoke=True, final=False, by=None)
    R.cmd_follow(a)
    files = {p.name for p in (tmp_path / "eval").iterdir()}
    assert len(files) == 4 * (2 * 3 + 3) + 2 and "oracle_placebo" in seen
    p = json.loads((tmp_path / "probe/oracle_u4.json").read_text())["runs"]["401"]
    assert p["self_kl"] == 0 and [k[:2] for k in p["kl"]] == [[2, 0], [4, 0], [4, 2]] and all(k[2] > 0 for k in p["kl"])
    n = len(seen)
    R.cmd_follow(a)
    assert len(seen) == n                       # nothing is played twice


# ---------------------------------------------------------------- scorer
@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("synth")
    Y.write_all(d, 6000)
    return d


def score(runs, out, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts/t7767_score.py"), "--runs", str(runs), "--out", str(out), *extra], capture_output=True, text=True)


def test_score_interim_and_final(synth, tmp_path):
    for extra, stem, ab in (((), "interim", [1000, 3000]), (("--final",), "final", [3000, 6000])):
        p = score(synth, tmp_path, *extra)
        assert p.returncode == 0, p.stderr
        r = json.loads((tmp_path / f"{stem}.json").read_text())
        assert r["primary_contrast"] == ab and len(r["primary"]) == 12 and r["placebo_ok"] and r["evaluator"] == S.evaluator()
        assert len(r["runs"]["oracle_s401"]["kl_drift"]) == ab[1] / 250


def test_scorer_refuses(synth, tmp_path):
    f = synth / "eval/oracle_s401_u3000_primary_T_heldout.json"
    old = f.read_text()
    for change, why in ((dict(ckpt_sha256="x"), "other weights"), (dict(deals=[1, 1000]), "sealed deals"), (dict(repeat=[7, 8]), "repeat"),
                        (dict(provenance=dict(commit="unknown")), "commit"), (dict(smoke=True), "smoke")):
        f.write_text(json.dumps(json.loads(old) | change))
        p = score(synth, tmp_path)
        assert p.returncode != 0 and why in p.stderr
    f.write_text(old)
    assert score(synth, tmp_path).returncode == 0


def test_only_the_oracle_is_tested():
    r = lambda arm, p, lo: dict(arm=arm, p=p, ci=[lo, 30])       # noqa: E731
    got = C.confirm(dict(oM=r("oracle", 0.001, 5), oL=r("oracle", 0.03, 1), oU=r("oracle", 0.2, -4), sM=r("slot_pool", 1e-6, 9)))
    assert got["oM"] == (pytest.approx(0.003), "still improving")
    assert got["oL"] == (pytest.approx(0.06), "unresolved")
    assert got["oU"][1] == "unresolved" and got["sM"] == (None, "descriptive")


def test_status_snapshot_stops_at_2000_and_gives_no_verdict():
    import t7767_status as S
    rows = {f"{m}_s{s}": [dict(update=u, profit=u / 100, ent=1.0, vf=1.0, ev=0.5, sec=10.0) for u in range(1, 2101)] for m in C.ARMS for s in C.SEEDS}
    res = S.snapshot(rows, {})
    run = res["runs"]["oracle_s401"]
    assert set(run) == set(S.KEEP) and run["train_profit"][-1][0] == 2000 and not res["has_kl"]
    rows["oracle_s401"] = rows["oracle_s401"][:1990]
    with pytest.raises(ValueError):
        S.snapshot(rows, {})

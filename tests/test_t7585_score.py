"""The T-7585 scorer refuses any result that differs from the sealed recipe. Synthetic files only."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t7585_score as S  # noqa: E402

WRONG = dict(arm="slot_pool", hidden=256, seed=302, updates=999, envs=32, steps=128, p_sp=0.3, heur_pool="tclean",
             init_pool="dr", deals=[620_000, 620_999], block="pilot", commit="f0e2f5e")


def result(src, arm, hidden, seed):
    w = S.recipe(src, arm, hidden, seed)
    res = {k: v for k, v in w.items() if k != "commit"}
    return dict(res, provenance=dict(commit=w["commit"]),
                profit={t: [float(seed % 7)] * 1000 for t in ("T_heldout", "T_clean_rs")})


@pytest.fixture
def tree(tmp_path):
    """A full set of synthetic run dirs for the 600k analysis."""
    dirs = {k: tmp_path / k for k in ("new", "conf", "stageB")}
    for src, arm, hidden, seed, _ in S.needed("old"):
        d = S.run_path(dirs, src, arm, hidden, seed)
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(result(src, arm, hidden, seed)))
    return dirs


def edit(dirs, fn, key=("new", "base_cc", 512, 301)):
    f = S.run_path(dirs, *key) / "result.json"
    res = json.loads(f.read_text())
    fn(res)
    f.write_text(json.dumps(res))


def put(res, field, value):
    (res["provenance"] if field == "commit" else res)[field] = value


def drop(res, field):
    (res["provenance"] if field == "commit" else res).pop(field)


def test_matching_files_are_scored(tree):
    out = S.analyse(tree, "old")
    assert len(out["rows"]) == 10 and [r["id"] for r in out["same_host"]] == ["A1", "A4"]
    assert all(r["n_seeds"] == 4 for r in out["same_host"])


@pytest.mark.parametrize("field", S.FIELDS)
def test_one_wrong_file_per_field_is_refused(tree, field):
    edit(tree, lambda r: put(r, field, WRONG[field]))
    with pytest.raises(S.Refused, match=f"base_cc_h512_s301_final: {field}: "):
        S.analyse(tree, "old")


@pytest.mark.parametrize("field", S.FIELDS)
def test_missing_field_is_refused_when_recorded_nowhere(tree, field):
    edit(tree, lambda r: drop(r, field))
    with pytest.raises(S.Refused, match=f"{field}: not recorded anywhere"):
        S.analyse(tree, "old")


def config(dirs, **cfg):
    d = S.run_path(dirs, "new", "base_cc", 512, 301) / "rsrun_base_cc_s301"
    d.mkdir()
    (d / "run.json").write_text(json.dumps(dict(config=cfg)))


def test_missing_field_is_read_from_the_run_config(tree):
    edit(tree, lambda r: drop(r, "envs"))
    config(tree, envs=64)
    S.analyse(tree, "old")


def test_wrong_value_in_the_run_config_is_refused(tree):
    edit(tree, lambda r: drop(r, "envs"))
    config(tree, envs=32)
    with pytest.raises(S.Refused, match="envs: 32, sealed 64"):
        S.analyse(tree, "old")


def test_disagreeing_records_are_refused(tree):
    config(tree, envs=32)
    with pytest.raises(S.Refused, match="envs: result.json has 64"):
        S.analyse(tree, "old")


def test_comparator_manifest_never_fills_a_new_run(tree):
    edit(tree, lambda r: drop(r, "init_pool"), ("conf", "base_cc", 512, 301))
    S.analyse(tree, "old")
    edit(tree, lambda r: drop(r, "init_pool"))
    with pytest.raises(S.Refused, match="new/base_cc_h512_s301_final: init_pool"):
        S.analyse(tree, "old")


def test_short_or_missing_profit_and_missing_file_are_refused(tree):
    edit(tree, lambda r: r["profit"]["T_heldout"].pop())
    with pytest.raises(S.Refused, match="need 1000 finite"):
        S.analyse(tree, "old")
    (S.run_path(tree, "new", "base_cc", 512, 301) / "result.json").unlink()
    with pytest.raises(S.Refused, match="no result.json"):
        S.analyse(tree, "old")


def fresh_file(key):
    src, arm, hidden, seed, ckpt = key
    w = S.recipe(src, arm, hidden, seed)
    return dict(train=w, block="fresh7585", deals=S.fresh_deals(seed), ckpt=ckpt,
                ckpt_update=1000 if ckpt == "mid" else w["updates"],
                profit={t: [1.0] * S.FRESH_DEALS for t in ("T_heldout", "T_clean_rs")})


@pytest.mark.parametrize("field,value", [("block", "confirm"), ("deals", [610_000, 613_999]), ("ckpt", "final"),
                                         ("ckpt_update", 2000)] + [(f"train.{f}", v) for f, v in WRONG.items()])
def test_fresh_files_are_checked_too(tmp_path, field, value):
    files = {k: fresh_file(k) for k in S.needed("within")}
    bad = ("new", "oracle", 128, 301, "mid")

    def write():
        for (src, arm, hidden, seed, ck), ev in files.items():
            (tmp_path / f"{src}_{arm}_h{hidden}_s{seed}_{ck}.json").write_text(json.dumps(ev))
    write()
    S.analyse({}, "within", tmp_path)
    files[bad] = copy.deepcopy(files[bad])
    (files[bad]["train"] if field.startswith("train.") else files[bad])[field.removeprefix("train.")] = value
    if field == "train.heur_pool":
        files[bad]["train"]["heur_pool"] = "dr"     # this run's sealed pool is tclean
    write()
    with pytest.raises(S.Refused, match="oracle_h128_s301_mid"):
        S.analyse({}, "within", tmp_path)


def test_real_comparators_pass():
    """The saved comparators match their recipes. The new runs are not touched."""
    dirs = {"conf": S.CONF, "stageB": S.STAGEB}
    S.load_all({k: t for k, t in S.needed("old").items() if k[0] != "new"}, dirs)


@pytest.mark.parametrize("ci,want", [((-2.0, 2.4), "holds"), ((2.6, 5.0), "changed"), ((-6.0, -2.6), "changed"),
                                     ((-1.0, 3.0), "UNRESOLVED"), ((0.5, 2.5), "UNRESOLVED"),
                                     ((2.5, 4.0), "UNRESOLVED"), ((-9.0, 9.0), "UNRESOLVED")])
def test_verdict(ci, want):
    assert S.verdict(ci, 2.5) == want


def test_winkler_and_contrasts():
    assert S.winkler(0, 1, 0.5) == 1 and S.winkler(0, 1, 3) == 41
    val = {("new", "slot_pool", "final"): 12, ("new", "slot_pool", "mid"): 7, ("new", "base_cc", "final"): 3,
           ("new", "base_cc", "mid"): 1}
    c = S.contrasts(lambda src, arm, h, s, ck, t: val.get((src, arm, ck), 0), "within")
    assert c["B1"] == [2] * 4 and c["B2"] == [5] * 4 and c["B5"] == [3] * 4

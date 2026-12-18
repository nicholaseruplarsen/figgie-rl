"""T-7585 C1 scoring and belief wrapper. Synthetic files and a stub featurizer, no games are played."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import t7585_fairvalue as C  # noqa: E402
import t7585_score as S  # noqa: E402

SHA = hashlib.sha256(C.ENC.read_bytes()).hexdigest()
LEVEL = dict(plain=-3.0, hand=-3.0, pool=-1.0, oracle=70.0, wrong=-40.0)


@pytest.fixture
def tree(tmp_path):
    for s in C.SEEDS:
        d = dict(seed=s, table=C.TABLE, block="fresh7585", deals=S.fresh_deals(s), enc_sha256=SHA, edge=2.0,
                 profit={m: [v + s % 3] * 4000 for m, v in LEVEL.items()}, provenance=dict(commit="abc1234"))
        (tmp_path / f"fv_s{s}.json").write_text(json.dumps(d))
    for (src, a, h, s, ck) in C.rl_jobs():
        w = S.recipe(src, a, h, s)
        d = dict(train=w, block="fresh7585", deals=S.fresh_deals(s), ckpt=ck, ckpt_update=1000,
                 profit={C.TABLE: [dict(base_cc=12.0, slot_pool=20.0, m2_pool=26.0)[a] + s % 3] * 4000})
        (tmp_path / f"{src}_{a}_h{h}_s{s}_{ck}.json").write_text(json.dumps(d))
    return tmp_path


def edit(path, fn):
    d = json.loads(path.read_text())
    fn(d)
    path.write_text(json.dumps(d))


def test_contrasts_are_paired_by_seed(tree):
    c = C.contrasts(*C.load(tree, tree))
    for k, want in dict(C1a=2, C1b=21, C1c=27, C1d=6, oracle_minus_hand=73, wrong_minus_hand=-37).items():
        assert c[k] == pytest.approx([want] * 8), k
    assert C.gate(c)


def test_gate_fails_when_the_truth_does_not_pay(tree):
    c = C.contrasts(C.load(tree, None)[0])
    assert "C1b" not in c
    assert not C.gate(dict(c, oracle_minus_hand=[1, -1] * 4))
    assert not C.gate(dict(c, wrong_minus_hand=[1, -1] * 4))


@pytest.mark.parametrize("field,value", [("seed", 302), ("table", "T_eval"), ("block", "confirm"), ("edge", 1.0),
                                         ("deals", [610_000, 613_999]), ("enc_sha256", "0"), ("provenance", None)])
def test_wrong_fairvalue_file_is_refused(tree, field, value):
    edit(tree / "fv_s301.json", lambda d: d.update({field: value}))
    with pytest.raises(S.Refused, match="fv_s301"):
        C.load(tree, None)


def test_one_deal_off_the_pin_is_refused(tree):
    edit(tree / "fv_s303.json", lambda d: d["profit"]["hand"].__setitem__(7, 99.0))
    with pytest.raises(S.Refused, match="pin"):
        C.load(tree, None)


def test_wrong_or_missing_policy_file_is_refused(tree):
    edit(tree / "conf_m2_pool_h128_s305_final.json", lambda d: d["train"].update(updates=2000))
    (tree / "conf_base_cc_h128_s308_final.json").unlink()
    with pytest.raises(S.Refused, match="(?s)m2_pool_h128_s305.*updates|base_cc_h128_s308.*missing"):
        C.load(tree, tree)


def test_wrong_suit_is_never_the_goal():
    assert {C.wrong_suit(g % 4, g) == g % 4 for g in range(500)} == {False}

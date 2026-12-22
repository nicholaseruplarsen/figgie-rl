"""The register of evaluation deals, and the runner's refusal to reuse an opened block as "confirm"."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import deal_blocks as D  # noqa: E402

ROWS = D.parse(D.REGISTER.read_text())


def runner():
    """eval_deals and check_confirm taken from the runner's source, because importing it needs torch."""
    tree = ast.parse((ROOT / "scripts/t5894_ladder.py").read_text())
    keep = [n for n in tree.body if getattr(n, "name", None) in ("eval_deals", "check_confirm")
            or isinstance(n, ast.Assign) and n.targets[0].id == "EVAL_BASE"]
    ns = {}
    exec(compile(ast.Module(keep, []), "t5894_ladder.py", "exec"), ns)
    return ns


def args(**kw):
    return SimpleNamespace(**dict(dict(block="confirm", seed=301, eval_deals=1000, eval_base=None, study="T-9999"), **kw))


def test_register_parses_sorted_and_without_overlap():
    assert len(ROWS) >= 13
    assert all(a["last"] < b["first"] for a, b in zip(ROWS, ROWS[1:]))


@pytest.mark.parametrize("seed", range(301, 309))
@pytest.mark.parametrize("study", ["T-5894", "T-7585", "T-9999"])
def test_the_600k_block_is_refused_for_everyone(seed, study):
    lo = 600_000 + 10_000 * (seed % 100)
    assert "development data" in D.confirm_problem(ROWS, study, lo, lo + 999)


def test_only_the_owner_may_confirm_on_a_reserved_block():
    assert D.confirm_problem(ROWS, "T-7585", 1_110_000, 1_113_999) is None
    assert "belong to T-7585" in D.confirm_problem(ROWS, "T-9999", 1_110_000, 1_113_999)
    assert "belong to T-7585" in D.confirm_problem(ROWS, "T-758", 1_110_000, 1_113_999)


def test_unregistered_deals_or_no_study_are_refused():
    assert "not reserved" in D.confirm_problem(ROWS, "T-9999", 5_000_000, 5_000_999)
    assert "not reserved" in D.confirm_problem(ROWS, "T-7585", 1_183_500, 1_184_499)
    assert "--study" in D.confirm_problem(ROWS, None, 1_110_000, 1_113_999)


def test_the_runner_refuses_before_it_trains():
    ns = runner()
    with pytest.raises(SystemExit, match="development data"):
        ns["check_confirm"](args())
    ns["check_confirm"](args(study="T-7585", eval_base=1_100_000))
    ns["check_confirm"](args(block="pilot", study=None))
    assert ns["eval_deals"]("confirm", 301, 2) == [610_000, 610_001]
    src = (ROOT / "scripts/t5894_ladder.py").read_text()
    for cmd in ("cmd_run", "cmd_bceval"):
        assert src.split(f"def {cmd}(a):")[1].split("import neon_e2b_train_eval")[0].count("check_confirm(a)") == 1


def test_bad_status_is_an_error():
    with pytest.raises(ValueError):
        D.parse("| 1 | 2 | t | s | x | y | maybe |")

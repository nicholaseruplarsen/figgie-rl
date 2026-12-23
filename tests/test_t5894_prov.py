"""T-5894 runner guard: refuse unknown, dirty, unpushed or mismatched code (pure core, no torch)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from t5894_prov import provenance_problem, tree_hash  # noqa: E402

GOOD = dict(commit="abc", dirty=False, on_remote=True, tree_hash="h")


def test_guard():
    assert provenance_problem(GOOD, "h") is None
    assert "PROVENANCE" in provenance_problem(None, "h")
    assert "unknown" in provenance_problem(dict(GOOD, commit="unknown"), "h")
    assert "dirty" in provenance_problem(dict(GOOD, dirty=True), "h")
    assert "not pushed" in provenance_problem(dict(GOOD, on_remote=False), "h")
    assert "differs" in provenance_problem(GOOD, "other")


def test_tree_hash_sees_edits(tmp_path):
    (tmp_path / "figgie").mkdir()
    f = tmp_path / "figgie" / "a.py"
    f.write_text("x = 1\n")
    h0 = tree_hash(tmp_path)
    f.write_text("x = 2\n")
    assert tree_hash(tmp_path) != h0

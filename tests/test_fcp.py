import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import deal_blocks as B  # noqa: E402
import fcp_core as C  # noqa: E402
import fcp_score as S  # noqa: E402


def fake(shift):
    return {(a, c, s): {t: [s % 7 + (shift if c == "fcp" else 0)] * C.DEALS[t] for t in C.TABLES}
            for a in C.ARMS for c in C.CONDS for s in C.SEEDS}


def test_paired_contrast_recovers_shift():
    r = C.score(fake(2.0))["contrasts"]["fcp_vs_matched_slot|Unseen"]
    assert abs(r["mean"] - 2) < 1e-9 and abs(r["hi"] - r["lo"]) < 1e-9


def test_scorer_refuses_missing_and_smoke():
    evals = [dict(arm=a, cond=c, seed=s, smoke=False, base=C.EVAL_BASE, parity=[50, 50], profit=p)
             for (a, c, s), p in fake(0).items()]
    assert not S.problems(evals)
    assert S.problems(evals[1:])
    assert S.problems([dict(evals[0], smoke=True), *evals[1:]])


def test_recipe_gate():
    res = dict(arm="m2_dr", seed=301, hidden=512, updates=1000, envs=64, steps=256, heur_pool="dr", p_sp=0.3,
               provenance=dict(commit="91d1a92b49"))
    assert not C.recipe_problems(res, "m2_dr", "fcp", 301)
    assert C.recipe_problems(res, "m2_dr", "dr", 301)


def test_block_is_reserved_for_this_study():
    rows = B.parse(B.REGISTER.read_text())
    for s in C.SEEDS:
        d = C.deals(s, "T_heldout")
        assert B.confirm_problem(rows, "T-7799", d[0], d[-1]) is None


def test_shards_cover_every_checkpoint_once():
    parts = [C.cells(f"{i}/5") for i in range(5)]
    assert sorted(c for p in parts for c in p) == sorted(C.cells())
    assert len(C.cells()) == 48

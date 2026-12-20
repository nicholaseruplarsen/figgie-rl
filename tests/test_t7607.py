"""Pure unit tests for T-7607 (Figgie PPO clip study).

Zero training, zero evaluation, zero env stepping, zero mocks.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import deal_blocks  # noqa: E402
import t7607_core as core  # noqa: E402


class TestSealedManifest(unittest.TestCase):
    def setUp(self):
        self.rows = deal_blocks.parse((ROOT / "docs" / "TEST_BLOCKS.md").read_text())

    def test_bc_checkpoint_sha256_matches_e1(self):
        bc = ROOT / "checkpoints" / "bc_none.pt"
        self.assertTrue(bc.exists(), "checkpoints/bc_none.pt must exist")
        sha = hashlib.sha256(bc.read_bytes()).hexdigest()
        self.assertEqual(sha, core.BC_NONE_SHA256)

    def test_all_abc_specs_pass_manifest_gate(self):
        specs = core.part_a_specs() + core.part_b_specs() + core.part_c_specs()
        self.assertEqual(len(core.part_a_specs()), 77)
        self.assertEqual(len(core.part_b_specs()), 36)
        self.assertEqual(len(core.part_c_specs()), 18)
        self.assertEqual(len(specs), 131)
        self.assertEqual(len({s["run_id"] for s in specs}), 131)
        for sp in specs:
            errs = core.verify_sealed_manifest(sp, self.rows, study=core.STUDY_ID, smoke=False)
            self.assertEqual(errs, [], f"{sp['run_id']}: {errs}")

    def test_manifest_catches_wrong_p_sp_and_unreserved_deals(self):
        sp = dict(core.part_a_specs()[0])
        sp["p_sp"] = 0.0
        errs = core.verify_sealed_manifest(sp, self.rows)
        self.assertTrue(any("p_sp" in e for e in errs), errs)

        sp2 = dict(core.part_a_specs()[0])
        sp2["game_offset"] = 100000  # development block
        errs2 = core.verify_sealed_manifest(sp2, self.rows)
        self.assertTrue(any("deal block" in e for e in errs2), errs2)

        sp3 = dict(core.part_a_specs()[0])
        sp3["bc_sha256"] = "0" * 64
        errs3 = core.verify_sealed_manifest(sp3, self.rows)
        self.assertTrue(any("bc_sha256" in e for e in errs3), errs3)

    def test_smoke_specs_pass_smoke_gate(self):
        sm = core.smoke_specs()
        self.assertEqual(len(sm), 2)
        for sp in sm:
            errs = core.verify_sealed_manifest(sp, self.rows, smoke=True)
            self.assertEqual(errs, [], errs)

    def test_part_c_shared_ids_exist_in_part_a(self):
        a_ids = {s["run_id"] for s in core.part_a_specs()}
        shared = core.part_c_shared_mom_on_ids()
        self.assertEqual(len(shared), 9)
        for _, _, rid in shared:
            self.assertIn(rid, a_ids)

    def test_part_d_sweeps_and_equalised_length(self):
        sweeps = core.part_d_sweep_specs()
        self.assertEqual(len(sweeps), 10)
        self.assertEqual(sum(1 for s in sweeps if s["tuner"] == "protein"), 5)
        self.assertEqual(sum(1 for s in sweeps if s["tuner"] == "random"), 5)
        for sw in sweeps:
            self.assertEqual(sw["updates"], 500)
            self.assertEqual(sw["n_trials"], 12)
            self.assertEqual(sw["batch"], 2)
            self.assertIsNone(
                deal_blocks.confirm_problem(self.rows, core.STUDY_ID, sw["internal_game_offset"], sw["internal_game_offset"] + sw["games"] - 1)
            )
            self.assertIsNone(
                deal_blocks.confirm_problem(self.rows, core.STUDY_ID, sw["heldout_game_offset"], sw["heldout_game_offset"] + sw["games"] - 1)
            )


class TestStatisticalPrimitives(unittest.TestCase):
    def test_holm_bonferroni(self):
        adj = core.holm_bonferroni(dict(A=0.01, B=0.04, C=0.03, D=0.20))
        self.assertAlmostEqual(adj["A"], 0.04)
        self.assertAlmostEqual(adj["C"], 0.09)
        self.assertAlmostEqual(adj["B"], 0.09)
        self.assertAlmostEqual(adj["D"], 0.20)

    def test_student_t_critical_values(self):
        self.assertAlmostEqual(core.student_t_crit(4, 0.05), 2.776445, places=4)
        self.assertAlmostEqual(core.student_t_crit(2, 0.05), 4.302653, places=4)
        self.assertAlmostEqual(core.student_t_crit(10, 0.05), 2.228139, places=4)

    def test_clopper_pearson_ci(self):
        lo, hi = core.clopper_pearson_ci(4, 4, 0.05)
        self.assertAlmostEqual(lo, 0.025 ** 0.25, places=5)
        self.assertEqual(hi, 1.0)
        lo0, hi0 = core.clopper_pearson_ci(0, 4, 0.05)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 1.0 - 0.025 ** 0.25, places=5)

    def test_exact_mann_whitney_u(self):
        res = core.exact_mann_whitney_u([-3.0, -2.5, -2.0, -1.5, -1.0], [0.0, 1.0, 2.0, 3.0, 4.0])
        # Complete separation of 5 vs 5 -> exact two-sided p = 2 / C(10,5) = 2/252 < 0.0125 (Holm rank 1)
        self.assertAlmostEqual(res["p"], 2.0 / 252.0, places=8)
        self.assertLess(res["p"], 0.0125)
        self.assertAlmostEqual(res["u"], 0.0, places=8)


class TestSealedScorers(unittest.TestCase):
    def test_part_a_discovery_artefact_unresolved(self):
        runs_disc = []
        for s in core.PART_A_PRIMARY_SEEDS:
            for c in core.PART_A_CLIPS:
                val = 18.0 if c <= 0.025 else 13.0
                runs_disc.append(dict(lr=core.PART_A_PRIMARY_LR, clip=c, seed=s, profit=val + 0.1 * (s % 5)))
        out_d = core.score_part_a(runs_disc)
        self.assertEqual(out_d["verdict"], "discovery")
        self.assertAlmostEqual(out_d["primary"]["mean"], 5.0, places=5)

        runs_art = [dict(lr=core.PART_A_PRIMARY_LR, clip=c, seed=s, profit=15.0 + 0.05 * (s % 5))
                    for s in core.PART_A_PRIMARY_SEEDS for c in core.PART_A_CLIPS]
        out_a = core.score_part_a(runs_art)
        self.assertEqual(out_a["verdict"], "artefact")

        noise = [-2.0, 3.0, -1.0, 2.5, 2.5]
        runs_unr = []
        for i, s in enumerate(core.PART_A_PRIMARY_SEEDS):
            for c in core.PART_A_CLIPS:
                val = 15.0 + (noise[i] if c <= 0.025 else 0.0)
                runs_unr.append(dict(lr=core.PART_A_PRIMARY_LR, clip=c, seed=s, profit=val))
        out_u = core.score_part_a(runs_unr)
        self.assertEqual(out_u["verdict"], "unresolved")

    def test_part_c_mechanism_confirmed_and_refuted(self):
        runs_ok = []
        for i, s in enumerate(core.PART_C_SEEDS):
            jitter = 1.0 + 0.02 * i
            for c in core.PART_C_CLIPS:
                runs_ok.append(dict(arm="mom_on", clip=c, seed=s, post_kl=0.010 * jitter, post_p99_ratio_dev=4.0 * c))
                runs_ok.append(dict(arm="mom_off_same_lr", clip=c, seed=s, post_kl=0.002 * jitter, post_p99_ratio_dev=1.0 * c))
                runs_ok.append(dict(arm="mom_off_rms_matched", clip=c, seed=s, post_kl=0.001 * jitter, post_p99_ratio_dev=0.5 * c))
        out_ok = core.score_part_c(runs_ok)
        self.assertEqual(out_ok["verdict"], "confirmed")

        runs_no = []
        for i, s in enumerate(core.PART_C_SEEDS):
            jitter = 1.0 + 0.02 * i
            for c in core.PART_C_CLIPS:
                runs_no.append(dict(arm="mom_on", clip=c, seed=s, post_kl=0.002 * jitter, post_p99_ratio_dev=1.0 * c))
                runs_no.append(dict(arm="mom_off_same_lr", clip=c, seed=s, post_kl=0.005 * jitter, post_p99_ratio_dev=1.5 * c))
                runs_no.append(dict(arm="mom_off_rms_matched", clip=c, seed=s, post_kl=0.002 * jitter, post_p99_ratio_dev=1.0 * c))
        out_no = core.score_part_c(runs_no)
        self.assertEqual(out_no["verdict"], "refuted")

    def test_part_d_reproducible_vs_artefact(self):
        sweeps_pull = [
            dict(tuner="protein", train_seed=760721 + i, winner_clip=0.025 + 0.002 * i, heldout_profit=17.0)
            for i in range(5)
        ] + [
            dict(tuner="random", train_seed=760721 + i, winner_clip=0.2 * (i + 1), heldout_profit=15.0)
            for i in range(5)
        ]
        out_p = core.score_part_d(sweeps_pull)
        self.assertEqual(out_p["verdict"], "reproducible_pull")
        self.assertEqual(out_p["protein_low_clip"]["k"], 5)

        sweeps_art = [
            dict(tuner="protein", train_seed=760721 + i, winner_clip=0.2 + 0.1 * i, heldout_profit=15.0)
            for i in range(5)
        ] + [
            dict(tuner="random", train_seed=760721 + i, winner_clip=0.2 + 0.1 * i, heldout_profit=15.0)
            for i in range(5)
        ]
        out_a = core.score_part_d(sweeps_art)
        self.assertEqual(out_a["verdict"], "shared_seed_artefact")


class TestNumpyComponents(unittest.TestCase):
    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed in this Python")

    def test_post_update_metrics_exact(self):
        import numpy as np

        lp = np.log([[0.25, 0.75], [0.5, 0.5]])
        m0 = core.post_update_metrics_np(lp, lp, lp[:, 0], lp[:, 0], clip=0.025)
        self.assertAlmostEqual(m0["post_kl"], 0.0, places=10)
        self.assertAlmostEqual(m0["post_max_ratio_dev"], 0.0, places=10)
        self.assertAlmostEqual(m0["post_overshoot_frac"], 0.0, places=10)

        old_lp = np.array([[math.log(0.5), math.log(0.5), -math.inf]])
        new_lp = np.array([[math.log(0.6), math.log(0.4), -math.inf]])
        m1 = core.post_update_metrics_np(old_lp, new_lp, np.array([math.log(0.5)]), np.array([math.log(0.6)]), clip=0.05)
        expected_kl = 0.5 * math.log(0.5 / 0.6) + 0.5 * math.log(0.5 / 0.4)
        self.assertAlmostEqual(m1["post_kl"], expected_kl, places=8)
        self.assertAlmostEqual(m1["post_max_ratio_dev"], 0.2, places=8)
        self.assertAlmostEqual(m1["post_overshoot_frac"], 1.0, places=8)

    def test_protein_tuner_seeds_produce_distinct_initial_proposals(self):
        first_draws = []
        for ts in core.PART_D_TUNER_SEEDS:
            tuner = core.make_tuner("protein", seed=ts, costs=[500 * core.STEPS_PER_UPDATE])
            init4 = tuner.ask(4)
            self.assertEqual(len(init4), 4)
            first_draws.append(tuple(round(x, 6) for t in init4 for x in t["exponents"]))
        self.assertEqual(len(set(first_draws)), 5)


if __name__ == "__main__":
    unittest.main()

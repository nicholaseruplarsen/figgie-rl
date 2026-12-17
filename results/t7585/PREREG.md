# T-7585: opponent-pool randomisation and run-length ablation (sealed 2026-12-17, before any run)

Follow-up to Feynman's 17 Dec review (ticket T-7585, Elad, coordinator Geoff). Nothing in this file has been run.
No new run of either study exists when this commit is made.

## Held-out audit: what is already done

The non-RL belief-plugin bound is done and is not rerun here (T-7569, Douglas, `results/t7569/RESULT.md` on
branch `saved/douglas/t7569-oracle-plugin-2026-12-16`). On T_heldout the fixed FairValue trader given the true goal
suit earns +58.05 ± 1.30 $/game over its hand prior. With the best transferable belief (the domain-randomised
encoder, +0.27 bits) it earns +0.84 ± 0.52. So a perfect read is worth about $58 a game there, and today's read
recovers about 1.4% of it. The open question is whether RL training can close part of that gap, which is what
study A asks.

## Study A: opponent-pool randomisation during RL training, tested on T_heldout

Hypothesis. The frozen-encoder arms collapse on T_heldout partly because the policy only ever trained against the
T_clean trio. Training against the broad domain-randomised pool should make both the policy and its belief use more
robust there.

Arms (new runs, 16). base_cc and slot_dr, width 512, seeds 301–308, 1000 updates, 64 envs, p_sp 0, batched
opponents on. Training seats come from `--heur-pool dr`: each seat is from the T_clean trio with probability 0.3,
else uniform over the 18-agent DR pool in `figgie/rl/train.py` (`DR_POOL`, the same distribution
`scripts/unseen_adapt.py` fit the DR encoder on). The pool holds no T_heldout-only agent (PotMM, TheHoarder), no
ValueMM-family quoter and no T_eval quoter, checked by `tests/test_t7585_pool.py`. AdaptiveMM is in the pool, as in
every earlier pool, so T_heldout stays two-thirds unseen. Both arms start from the same tclean BC net as their
existing counterparts (`--init-pool tclean`). slot_dr reads `results/unseen_adapt/encoders/dr.pt`.

Comparators (existing, not rerun). base_cc h512 s301–308 from the T-5894 confirm (commit 8f4acea) and slot_dr h512
s301–308 from unseen_adapt Stage B (f13816c). Both trained on the tclean pool with the same recipe.

Eval. T_heldout (primary), T_clean_rs, T_clean, T_eval. 1000 deals each from the confirm block (600k + 10k·(seed mod
100)), the same deals as the comparators, so every contrast is paired deal by deal within a seed.

## Study B: run-length ablation, 2000 vs 1000 updates

Hypothesis. The T-5894 arm gaps are not an artefact of stopping at 1000 updates. Training profit was still rising
at update 1000 in every arm (last-300-update slope, h128, 8 seeds, per 1000 updates: base_cc +9.1, slot +6.8,
m2 +10.5, oracle +40.5), so longer runs raise every arm. The question is whether the gaps between arms move.

Cost check. It is cheap enough. h128 is the faster width (107–131 min per 1000 updates on the confirm hosts). 16
runs of 2000 updates is about 70 GPU-hours, roughly 10 h of wall clock at 16 concurrent on one A800, at $0.

Arms (new runs, 16). base_cc, slot_pool, m2_pool, oracle, width 128, seeds 301–304, 2000 updates, otherwise the
sealed T-5894 recipe (64 envs, p_sp 0, `--heur-pool tclean`, pool_quotes_trades encoder). Each run trains from the
BC init, not from the 1000-update checkpoint.

Comparators (existing). The same arm, width and seed at 1000 updates from the T-5894 confirm. Eval on the same
confirm-block deals, T_clean_rs primary.

## Analysis (fixed now)

The unit is the seed. Per seed, take the mean over the 1000 shared deals of the paired per-deal difference. Each
interval below is a 90% t interval over seeds (8 seeds in A, 4 in B). For study B's gap contrasts the per-seed value
is (arm − base_cc at 2000) − (arm − base_cc at 1000). Scoring: Winkler interval score at α = 0.1 (width, plus
20 × the miss distance when the observed mean falls outside) and the error of the stated median. A script that only
reads `result.json` files will be committed before any result is opened.

## Sealed predictions

Each prediction is for the observed seed-mean of the contrast. Pilot CI is the full width of the 90% t interval of
the named existing estimate. Ratio is sealed width over pilot CI width. A ratio above 4 is flagged.

| id | contrast (table) | median | 90% interval | width | pilot (90% t CI) | pilot width | ratio |
|---|---|---|---|---|---|---|---|
| A1 | base_cc[dr] − base_cc[tclean] (T_heldout) | +1.0 | [−2.5, +4.5] | 7.0 | slot_pool − base_cc T_heldout h512, +0.12 ± 1.94 (noise scale of a paired same-seed contrast) | 3.88 | 1.8 |
| A2 | slot_dr[dr] − slot_dr[tclean] (T_heldout) | +1.0 | [−2.5, +4.5] | 7.0 | slot_dr − slot_pool T_heldout h512, +1.94 ± 1.24 | 2.48 | 2.8 |
| A3 | slot_dr[dr] − base_cc[dr] (T_heldout) | +2.0 | [−1.5, +5.5] | 7.0 | slot_dr − base_cc T_heldout h512 (tclean pool), +2.06 ± 1.97 | 3.94 | 1.8 |
| A4 | base_cc[dr] − base_cc[tclean] (T_clean_rs) | −1.5 | [−6.0, +3.0] | 9.0 | slot_dr − slot_pool T_clean_rs h512, +3.67 ± 3.09 | 6.18 | 1.5 |
| B1 | base_cc 2000 − 1000 (T_clean_rs) | +3.0 | [−2.0, +8.0] | 10.0 | base_cc h128 training slope per 1000 updates, +9.1 ± 4.0 | 8.04 | 1.2 |
| B2 | slot_pool 2000 − 1000 (T_clean_rs) | +2.0 | [−4.0, +8.0] | 12.0 | slot_pool h128 slope, +6.8 ± 5.8 | 11.62 | 1.0 |
| B3 | m2_pool 2000 − 1000 (T_clean_rs) | +4.0 | [−5.0, +13.0] | 18.0 | m2_pool h128 slope, +10.5 ± 9.6 | 19.16 | 0.9 |
| B4 | oracle 2000 − 1000 (T_clean_rs) | +18.0 | [+6.0, +30.0] | 24.0 | oracle h128 slope, +40.5 ± 7.2 | 14.30 | 1.7 |
| B5 | change in slot_pool − base_cc gap (T_clean_rs) | −1.0 | [−8.0, +6.0] | 14.0 | slot and base_cc slope CIs in quadrature | 14.11 | 1.0 |
| B6 | change in m2_pool − base_cc gap (T_clean_rs) | +1.0 | [−9.0, +11.0] | 20.0 | m2 and base_cc slope CIs in quadrature | 20.77 | 1.0 |

No interval is wider than 4× its pilot CI, so none is flagged. The study B medians sit well below the linear slope
because training curves bend down and training profit is on the tclean training table, not T_clean_rs. That shrink
is a judgement, not a measurement. A1 has no direct pilot, because base_cc has never trained on the DR pool, so its
pilot is the noise scale of a paired T_heldout contrast at the same width.

## Decision rules

A. If the A3 interval (90% t over 8 seeds) lies above 0, report that a policy trained on the randomised pool with
the DR encoder beats card-counting PPO on T_heldout. If A1 includes 0, report that pool randomisation alone does not
help base_cc there. If A4 lies below 0, report the in-distribution cost.

B. If the B5 and B6 intervals both include 0, report that the T-5894 arm gaps hold at 2000 updates. If either
excludes 0, report the T-5894 gap as specific to 1000 updates. If B4 excludes 0 but B1 does not, report that only
the oracle was still learning.

## Provenance and gates

The runner refuses a dirty or unpushed commit and stamps the commit it starts on, one commit per study. Before the
first run the box runs `pytest tests/test_t7585_pool.py tests/test_t5894_prov.py`. Preempted or failed runs are
relaunched unchanged. All runs on $0 compute only, never on wsl2. The encoder and BC checkpoints are not in git and
must be present on the box (`results/unseen_adapt/encoders/dr.pt`, `checkpoints/t5894/bc_h{128,512}_tclean.pt`).

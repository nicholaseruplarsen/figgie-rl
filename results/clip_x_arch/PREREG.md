# T-7798: clip coefficient × belief interface, preregistered 2026-12-23 before any training run

The branch is not on a remote at launch. The seal is the sha256 of this file, the scorer and the runner, posted on the
T-7798 board thread and registered with Compute before the boxes start.

## Amendment before any training run (2026-12-23)

The first version had seeds 501–504. The platform power rule refused to seal it (P(inconclusive) 0.53 > 0.5 at margin
2.0), so seeds 505 and 506 were added. Forecasts are unchanged.
The platform margin is defined as the expected 95% half-width over paired seeds, so it moved with the design from 2.0
to 1.63 (2.0 × √(4/6), the conservative bound), as ruled by Demis (CRO) on 2026-12-23. The evaluation block moved from 2,800,000 to
3,000,000 because T-7799 had reserved 2,810,000–2,889,999 on its own branch. The only outcomes seen are from the smoke
run (development deals and 3 training updates).

## Question

T-7607 found that PPO clip 0.0125 beat 0.2 by $5.18 per game [3.97, 6.39] on the Yang (2026) PPO arm. That study trained
with lr 1.09e-4, AdamW and self-play 0.3, and evaluated against FairValue, Bayesian and MarketMaker. This study asks
whether the effect holds under the paper's training recipe, across three belief interfaces and three opponent tables.

## Design

Arms: `base_cc` (Yang (2026) PPO), `slot_pool` (Valuation Slots), `m2_pool` (Belief Hypernetwork), h = 512.
Clips: 0.2 and 0.0125. Training seeds: 501–506, fresh. 36 runs, all trained here. No earlier run is reused.
Recipe: T-5894 confirm (BC init `bc_h512_tclean.pt`, pool `tclean`, no self-play, 1000 updates, 64 envs × 256 steps,
lr 2.5e-4). Only the clip differs between the two cells of a pair. Input hashes are in `inputs.json`.
Evaluation: the final checkpoint only, on Matched (`T_clean_rs`), Legacy (`T_eval`) and Unseen (`T_heldout`),
4000 deals per table per seed from the block 3,000,000–3,059,999. Cells that share a seed share deals.

## Analysis (`scripts/clip_score.py`, run once after all 36 runs finish)

Every contrast is profit at 0.0125 minus profit at 0.2, paired on seed and deals. The unit is the training seed.

- Primary: per table, the difference averaged over the three arms within each seed, t interval with df = 5, Holm over
  the 3 tables. A table counts as a gain or a loss only if it survives Holm, otherwise it is unresolved.
- Secondary: the 9 arm × table cells, Holm over 9.
- Exploratory: interaction (arm difference minus `base_cc` difference), profit levels, training profit, and whether
  each upper 95% bound lies below the $5.18 of T-7607.

Six seeds still give a wide interval, so an unresolved result does not show that the effect is zero.

## Forecasts ($ per game, pooled over arms)

| Table | Point | 80% range | P(effect > 0) |
|---|---|---|---|
| Matched | +1.0 | −2 to +4 | 0.65 |
| Legacy | +1.0 | −2 to +5 | 0.65 |
| Unseen | +0.5 | −2 to +3 | 0.6 |

Per arm on Matched: `base_cc` +0.5, `slot_pool` +1.5, `m2_pool` +1.5. Probability that at least one table shows a gain
after Holm: 0.25.

## Amendment, 2026-12-23 19:20Z: some evals move to a second host

Reason: each eval took about 2.0 h on the two rented boxes, and their fixed $3 limits end before all 36 finish.
Missing cells are evaluated on tsinghua-gpu (CPU) from the boxes' synced final checkpoints, with the same sealed
`scripts/clip_run.py eval` at commit 731e66c, the same deals and tables. Before any of them count, the first 50 deals
per table of one landed box cell must match the box JSON exactly. If a cell finishes on both hosts, the box copy counts
and the two must match. Made before any profit was aggregated or compared.

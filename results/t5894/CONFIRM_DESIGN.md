# T-5894 confirm: sealed design (draft for Geoff, not launched)

Sealed 2026-11-25 from the pilot at 9624eda (56 runs, seeds 201/202, 1000 updates, 64 envs). Confirm seeds are unseen.

## What the pilot found

On T_eval (FairValue, Bayesian, MarketMaker), slot_exog and m2 beat base_cc by about +20 chips at every width. On T_clean (Bayesian, fig.AdaptiveMM, PPO_REF), the table whose opponents don't reveal hands through quotes, the same gain is +2.1 (slot−base, mean over widths). The oracle is +58 over base_cc on both tables and the placebo equals base_cc, so the ceiling and the floor are both in place. The slot gain on T_eval is mostly quote leakage. The confirm tests that.

| contrast (mean over 4 widths, 2 seeds) | T_eval | T_clean | pooled seed SD on T_clean |
|---|---|---|---|
| slot_exog − base_cc | +21.2 | +2.1 | 3.4 |
| slot_exog − raw_bneck16 | +20.9 | +0.4 | 4.8 |
| m2 − slot_exog | −1.0 | −3.1 | 3.3 |
| m2 − base_cc | +20.2 | −1.0 | 4.4 |
| raw_exog − base_cc | −1.0 | +0.9 | 3.2 |
| raw_bneck16 − base_cc | +0.3 | +1.8 | 4.8 |
| oracle − base_cc | +58.1 | +58.5 | 4.8 |
| base_cc − oracle_placebo | +0.5 | +0.5 | 6.7 |

The pilot shows no width trend in any contrast.

## Design

- Arms: base_cc, raw_exog, raw_bneck16, slot_exog, m2, oracle, oracle_placebo (7).
- Widths: 128 and 512. There is no width trend, so two widths halve the cost while still covering the default width and the batched-opponent path.
- Seeds: 301–308 (8 per arm and width). The largest pooled seed SD among the primary contrasts is 4.8, which needs 7 seeds for a ±5 half-width. One more seed covers part of the error in a 2-seed SD estimate. The placebo floor (SD 6.7, needs 10) gets the same 8 seeds, and its interval is reported as-is.
- Training: 1000 updates, 64 envs, the same as the pilot.
- Eval: T_clean (primary), T_eval and T_heldout. 1000 deals each from the confirm block 600k, shared by all arms and seeds (CRN).
- Compute: 112 runs, about 1.3 h each, on course GPUs 2 and 3 only if they are free at launch, never more than 2. Roughly 30–40 h wall clock, run in tmux and released when the queue ends. No paid compute.
- Provenance: the runner refuses an unpushed or dirty commit and stamps the commit it starts on. Every seed writes its own rsrun records, ingested on wsl2 with rs-ingest.
- No prediction is probe-scored, so no known-answer canary is needed.

## Analysis (fixed now)

The unit is the seed. For each contrast and width, take the mean over the 1000 shared deals of the paired per-deal difference, per seed. Then form a 95% t interval over the 8 seeds. The pooled estimate averages the two widths per seed and forms a t interval over those 8 seed means. The deal bootstrap is reported beside it only for scale.

## Sealed predictions (T_clean unless stated, pooled over widths, 95% CI)

| id | contrast | predicted mean lies in | rule |
|---|---|---|---|
| P1 | slot_exog − base_cc | [−3, +7] | primary |
| P2 | slot_exog − raw_bneck16 | [−5, +5] | primary (Geoff/Demis control) |
| P3 | m2 − slot_exog | [−8, +2] | |
| P4 | m2 − base_cc | [−6, +4] | |
| P5 | raw_exog − base_cc | [−4, +6] | |
| P6 | oracle − base_cc | [+48, +68] | ceiling |
| P7 | base_cc − oracle_placebo | [−5, +5] | floor |
| P8 | slot_exog − base_cc on T_eval | [+15, +27] | leak persists |

Decision rule: if the P1 interval includes 0 while the P8 interval excludes it, the report says plainly that slot_exog's T_eval gain is quote leakage and not belief use. If P6 fails (oracle − base_cc below +30 on T_clean), the table can't detect hidden-info use and the middle arms are not interpreted.

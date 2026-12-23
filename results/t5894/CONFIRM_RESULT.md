# T-5894 confirm: sealed result (112 of 112 runs)

All 112 runs of the sealed CONFIRM_DESIGN (rev 2) at commit 8f4acea: 7 arms × widths {128, 512} × seeds 301–308,
block confirm (600k), p_sp = 0, 1000 updates, 64 envs. Every result.json carries provenance commit 8f4acea,
resumed = false, block confirm, updates 1000 and p_sp 0 (checked by script over all 112).

Where they ran:
- 38 runs on four Vast RTX 3090 boxes on 2026-12-03 (tenant geoff, torch 2.6.0+cu124). That covers h512 for
  seeds 301, 303, 305 and 307, h128 for seed 307, and h128 base_cc, oracle and oracle_placebo for seed 301.
- 74 runs on the Group 39 course server (tsinghua-gpu, A800 GPUs 6 and 7, 2 × 8 concurrent runs at 3 CPUs each,
  torch 2.5.1+cu124) on 2026-12-04, 17:24 to 04:09 CST. That covers seeds 302, 304, 306 and 308 in full and
  the rest of h128 for 301, 303 and 305. Training took 90–142 min per run. 0 failures, 0 retries.
  Logs are in `confirm_optA/tsinghua_logs/`.

Only one seed × width cell mixes hosts: h128 seed 301 (3 arms on Vast, 4 on the course server). Every other
paired contrast compares runs from the same host and torch build.

Spend for the confirm: $8.26 on Vast (including $0.67 on failed launches). The course server cost nothing.

## Sealed predictions (T_clean_rs, pooled over the two widths, 95% t interval over 8 seeds)

Script: `scripts/t5894_analyze.py results/t5894/confirm_optA` (`|pooled|T_clean_rs` rows and the
`oracle(h512)-oracle(h128)|T_clean_rs` row of `confirm_optA_summary.txt`).

| id | contrast | sealed interval | mean | ±95% | 95% CI | seed SD | in sealed interval |
|---|---|---|---|---|---|---|---|
| P1 | slot_exog − base_cc | [+4, +20] | +9.93 | 2.35 | [+7.6, +12.3] | 2.81 | yes |
| P2 | slot_exog − raw_bneck16 | [+3, +17] | +8.75 | 2.83 | [+5.9, +11.6] | 3.38 | yes |
| P3 | m2 − slot_exog | [−4, +12] | +8.26 | 2.09 | [+6.2, +10.4] | 2.50 | yes |
| P4 | m2 − base_cc | [+8, +26] | +18.19 | 2.55 | [+15.6, +20.7] | 3.05 | yes |
| P5 | raw_exog − base_cc | [−4, +6] | +2.81 | 2.75 | [+0.1, +5.6] | 3.29 | yes |
| P6 | oracle − base_cc | [+65, +93] | +77.46 | 5.40 | [+72.1, +82.9] | 6.46 | yes |
| P7 | base_cc − oracle_placebo | [−5, +5] | +0.80 | 1.29 | [−0.5, +2.1] | 1.55 | yes |
| P8 | oracle(h512) − oracle(h128) | [+5, +22] | +16.52 | 6.04 | [+10.5, +22.6] | 7.22 | yes |

8 of 8 point estimates lie in their sealed intervals.

## Decision rule, applied

- P1 and P2 intervals both lie strictly above 0. So, as sealed: structured belief input gains on a table where
  quotes don't leak the goal and seat order carries no information, and the gain is not explained by the 16-wide
  bottleneck.
- P6 is +77.5, far above +30, so the table detects hidden-info use and the middle arms are interpretable.
- The P7 interval includes 0, so oracle_placebo is a valid floor.

Beyond the sealed rows: slot_exog − raw_exog is +7.12 ± 2.17, and raw_bneck16 − base_cc is +1.18 ± 1.60. The
structured arms recover about 13% (slot_exog) and 23% (m2) of the oracle − base_cc gap of +77.5.

## Interim look (added 2026-12-18)

The results were looked at once before all runs were in. When the Vast budget ran out, 38 of 112 runs had finished, and
their analysis was committed on 2026-12-04 at 01:50 CET (6c020fc). It covered h512 on T_clean_rs for seeds 301, 303, 305
and 307. The pooled 8-seed contrasts could not be scored.

| id | contrast, h512 only | 4-seed mean ± 95% |
|---|---|---|
| P1 | slot_exog − base_cc | +13.3 ± 5.5 |
| P2 | slot_exog − raw_bneck16 | +13.1 ± 7.7 |
| P3 | m2 − slot_exog | +10.5 ± 9.4 |
| P4 | m2 − base_cc | +23.8 ± 6.9 |
| P5 | raw_exog − base_cc | +4.3 ± 9.2 |
| P6 | oracle − base_cc | +91.1 ± 6.7 |
| P7 | base_cc − oracle_placebo | +0.2 ± 5.0 |
| P8 | oracle(h512) − oracle(h128) | +19.7 from 2 seeds, not assessable |

The other 74 runs were launched after this look, so whoever decided to finish had seen promising numbers. The design
left no room to stop early or add seeds: seeds, arms, contrasts and pooling had been fixed at 8f4acea, and all 112
runs finished as sealed. The final pooled P1 (+9.93) is lower than the interim one mostly because it adds h128.

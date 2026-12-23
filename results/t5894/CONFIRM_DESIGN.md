# T-5894 confirm: sealed design, revision 2 (sealed, approved by Geoff 2026-12-03)

Revised 2026-12-03 from the Option A pilot (28 runs: 7 arms, widths 128 and 512, seeds 201 and 202, 1000 updates,
64 envs, on compute-01). Revision 1 (2026-11-25, pilot at 9624eda) is superseded. Confirm seeds are unseen.

## What changed since revision 1

- Belief encoder. All four belief-input arms (raw_exog, raw_bneck16, slot_exog, m2) now read
  `results/t5894/pool_enc/encoders/pool_quotes_trades.pt`, trained on matched-pool games. The old tclean encoder read
  +0.94 bits over the hand prior on the fixed-order T_clean table but only +0.21 to +0.26 once the three heuristics sat
  in random seats (enc_fragility k=0, iid and table seating). It had learned the fixed seat order of the eval table.
  The pool encoder reads +0.70 to +0.77 at k=0 in every seating (cyclic, iid, table).
- Training opponents. p_sp = 0, so no PFSP snapshot seats. Each opponent seat is an independent uniform draw from
  {Bayesian, AdaptiveMM, PPO_REF} (iid, so a table can repeat a heuristic). This was chosen over a random permutation
  of the three because it is the training pool the encoder was fit on.
- Primary table. T_clean_rs: the T_clean opponents with their seat order shuffled per deal (`seat_table`,
  `random.Random(g*7919+13)`, EGO's seat kept at g mod 4). The fixed-order T_clean, T_eval and T_heldout are still
  reported.
- Revision 1's claim that slot_exog's gain on T_clean is small (+2.1) and that its T_eval gain is quote leakage came
  from the order-dependent tclean encoder and is withdrawn. With the pool encoder, slot_exog − base_cc is +12.3 on
  T_clean_rs.

## What the pilot found

The table shows T_clean_rs, pooled over the two widths: per seed, the mean of the two widths' paired per-deal
differences, then a 95% t interval over the 2 seeds. The deal bootstrap half-width per seed and width is 3–5 chips.

| contrast | mean | ±95% (2 seeds) | seed SD | h128 | h512 |
|---|---|---|---|---|---|
| slot_exog − base_cc | +12.3 | 31.6 | 3.5 | +10.8 | +13.8 |
| slot_exog − raw_bneck16 | +10.0 | 15.7 | 1.7 | +9.8 | +10.3 |
| slot_exog − raw_exog | +11.0 | 15.9 | 1.8 | +9.5 | +12.6 |
| m2 − slot_exog | +4.8 | 45.1 | 5.0 | +5.2 | +4.4 |
| m2 − base_cc | +17.1 | 13.5 | 1.5 | +16.0 | +18.2 |
| raw_exog − base_cc | +1.3 | 15.7 | 1.8 | +1.3 | +1.3 |
| raw_bneck16 − base_cc | +2.3 | 16.0 | 1.8 | +1.1 | +3.6 |
| oracle − base_cc | +79.2 | 27.2 | 3.0 | +71.4 | +87.0 |
| base_cc − oracle_placebo | +0.2 | 6.6 | 0.7 | +2.1 | −1.6 |
| oracle(h512) − oracle(h128) | +13.3 | 10.0 | 1.1 | | |

On the fixed-order T_clean the same contrasts are within 2.5 chips of these (slot − base +10.0, m2 − base +16.2,
oracle − base +80.1), so the trained agents do not lean on seat order. On T_eval slot − base is +8.4 and m2 − base is
+3.6. The only width effect is the oracle's. Every other arm's h512 − h128 is within ±2.4 chips (m2 −0.1 with seed
SD 9.1).

Starting profits of the BC nets (bc_start, 1000 deals): h128 T_clean_rs −0.9 / −1.3, h512 −3.7 / −1.4 (seeds
201 / 202), T_eval 13–15. Every arm's gain is over a start near zero.

Drift check (enc_fragility, block 780k, p_seat 0.5, 2000 games). The pool encoder, scored on games where each
opponent seat is with probability 0.5 a trained base_cc h128 s201 net, in bits over the hand prior at t239 (ECE):

| policy seats k | n | u500 snapshot | final snapshot |
|---|---|---|---|
| 0 | 259 | +0.74 (0.05) | +0.74 (0.05) |
| 1 | 705 | +0.61 (0.07) | +0.60 (0.07) |
| 2 | 756 | +0.65 (0.04) | +0.53 (0.06) |
| 3 | 280 | +0.64 (0.04) | +0.31 (0.15) |
| all | 2000 | +0.64 (0.04) | +0.55 (0.07) |

The placebo stays at −0.01. The read degrades as the trained policy moves away from the BC net, mainly at k=3.
At p_sp = 0 no training or eval table has policy seats, so this does not touch the confirm. PFSP snapshot seats
would need a re-fit encoder.

## Design

- Arms: base_cc, raw_exog, raw_bneck16, slot_exog, m2, oracle, oracle_placebo (7). The belief arms use
  pool_quotes_trades.pt.
- Widths: 128 and 512, identical runner flags at both.
- Seeds: 301–308 (8 per arm and width). The largest pooled seed SD among the primary contrasts is 5.0 (m2 − slot),
  which needs 7 seeds for a ±5 half-width. The eighth seed covers part of the error in a 2-seed SD. m2 − slot at
  h512 alone has seed SD 10.9 and will not reach ±5 per width, so it is interpreted pooled only.
- Training: 1000 updates, 64 envs, p_sp = 0, iid opponent seating, batched opponents on, heur pool tclean.
- Eval: T_clean_rs (primary), T_clean, T_eval, T_heldout. 1000 deals each from the confirm block 600k
  (`--block confirm`, deals 600k + 10k·(seed mod 100)), shared by all arms and both widths within a seed (CRN).
- Launch order: seed by seed (all 14 runs of 301, then 302, ..., 308). All 8 seeds run to completion, with no early
  stopping. Preempted or infra-failed runs are relaunched unchanged.
- Compute: 112 runs of about 70 min each, two at a time on compute-01 GPU 1 (free tier, lending window weekdays
  09–17). About 65 h of wall clock, so roughly 8 weekdays. No paid compute.
- Provenance: the runner refuses an unpushed or dirty commit and stamps the commit it starts on. Every run writes its
  own rsrun records.
- No prediction is probe-scored. The encoder is frozen, so no new canary is needed.

## Analysis (fixed now)

The unit is the seed. For each contrast, width and table, take the mean over the 1000 shared deals of the paired
per-deal difference, per seed. The pooled estimate averages the two widths per seed and forms a 95% t interval over
the 8 seeds. The width contrast oracle(h512) − oracle(h128) pairs the two widths of the same seed on the same deals.
The deal bootstrap is reported beside it only for scale. Script: `scripts/t5894_analyze.py` (the `|pooled|` and
`(h512)-(h128)` rows).

## Sealed predictions (T_clean_rs, pooled over widths, the point estimate lies in the interval)

| id | contrast | predicted mean lies in | rule |
|---|---|---|---|
| P1 | slot_exog − base_cc | [+4, +20] | primary |
| P2 | slot_exog − raw_bneck16 | [+3, +17] | primary (Geoff/Demis control) |
| P3 | m2 − slot_exog | [−4, +12] | |
| P4 | m2 − base_cc | [+8, +26] | |
| P5 | raw_exog − base_cc | [−4, +6] | |
| P6 | oracle − base_cc | [+65, +93] | ceiling |
| P7 | base_cc − oracle_placebo | [−5, +5] | floor |
| P8 | oracle(h512) − oracle(h128) | [+5, +22] | sealed width effect |

Decision rule. "Interval" below means the 8-seed 95% t confidence interval of the pooled contrast. If the P1 and P2
intervals both exclude 0 and lie strictly above it, the report says that structured belief input gains on a
table where quotes don't leak the goal and seat order carries no information, and that the gain is not explained by
the 16-wide bottleneck. If P1 includes 0, the pilot gain was seed noise and the report says so. If P6 falls below
+30, the table can't detect hidden-info use and the middle arms are not interpreted. If the P7 interval excludes 0, the placebo
is not a valid floor and P1 is reported against both base_cc and oracle_placebo.

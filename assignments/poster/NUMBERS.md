# Where every poster number comes from

`python3 assignments/poster/trace_numbers.py` reads every value printed on the poster, recomputes it from the raw
saved file and prints match or mismatch. Its output is `trace_output.txt`. `make_charts.py` draws the charts from the
same raw files. Nothing was trained or evaluated for the poster.

"Runs" means `results/t5894/confirm_optA/<arm>_h{128,512}_s{301..308}/result.json` on this branch.
"f708f3f" is the tip of `saved/douglas/t7569-oracle-plugin-2026-12-16` on the private remote.
Gains are paired on the same 1,000 deals, averaged over widths 128 and 512 within each seed. Intervals are
95% t intervals over 8 seeds (7 degrees of freedom), not corrected for multiple comparisons.

Poster names: Belief Hypernetwork = `m2_pool`, Valuation Slots = `slot_pool`, Concatenated = `raw_exog_pool`,
Compressed = `raw_bneck16_pool`, agent shown the goal suit = `oracle`, card-counting agent = `base_cc`.

## Benchmark ($/game over the card-counting agent)

| Number | Table | Source | Seeds | Interval | Planned in advance |
|---|---|---|---|---|---|
| +18.19 ± 2.55 Hypernetwork | familiar (`T_clean_rs`) | Runs | 301–308 | 95% t | yes, P4 |
| +9.93 ± 2.35 Slots | familiar | Runs | 301–308 | 95% t | yes, P1 |
| +2.81 ± 2.75 Concatenated | familiar | Runs | 301–308 | 95% t | yes, P5 |
| +1.18 ± 1.60 Compressed | familiar | Runs | 301–308 | 95% t | no |
| +77.46 ± 5.40 shown the goal suit | familiar | Runs | 301–308 | 95% t | yes, P6 |
| 23.5% ± 3.1% Hypernetwork share of that gain | familiar | Runs, ratio per seed | 301–308 | 95% t | no |
| +3.36 ± 4.19 Hypernetwork | A (`T_eval`) | Runs | 301–308 | 95% t | no |
| +10.20 ± 4.20 Slots | A | Runs | 301–308 | 95% t | no |
| +6.62 ± 4.28 Concatenated | A | Runs | 301–308 | 95% t | no |
| +4.04 ± 1.79 Compressed | A | Runs | 301–308 | 95% t | no |
| +0.18 ± 1.49 Hypernetwork | B (`T_heldout`) | Runs | 301–308 | 95% t | no |
| +0.40 ± 1.73 Slots | B | Runs | 301–308 | 95% t | no |
| +0.02 ± 2.31 Concatenated | B | Runs | 301–308 | 95% t | no |
| −1.41 ± 1.29 Compressed | B | Runs | 301–308 | 95% t | no |

The plan (P1 to P8) is `results/t5894/CONFIRM_DESIGN.md`.

## Fixed trading rule on Table B ($/game over the same rule using its own hand)

The rule is the Fair Value trader, with no learned policy. The two numbers use different deals.

| Number | Source | Seeds | Interval |
|---|---|---|---|
| 58.05 ± 1.30 told the suit | f708f3f `out/t7569/k1.json` to `k8.json` | 8 blocks of 1,000 deals (2,010,000–2,010,999 up to 2,080,000–2,080,999) | 95% t over blocks |
| 1.15 ± 0.40 best learned belief | `fixed_rule_profits.json`, mode `trk` minus `expert:hand` | 8 blocks of 1,000 deals (seeds 301–308) | 95% t over blocks |

`fixed_rule_profits.json` holds the per-game Table B profits, copied unchanged from the 32 raw evaluation files, with
each file's sha256. The raw files (80 MB, git-ignored) are not in any branch. They are on the Mac in
`/Users/nicho/scratch/2026-12-11/un/eval_fv`, and all 33 hashes match the list taken on the machine that ran them.

"At most" covers the three learned beliefs tried on this table: 0.84 ± 0.52, 1.12 ± 0.25 and 1.15 ± 0.40.

## Follow-up section

| Number | Source | Seeds | Interval |
|---|---|---|---|
| +5.18 [3.97, 6.39] low over standard clip | `results/t7607/scores.json`, `scores.A.primary` | 5 per value, 4,000 deals | 95% |
| 257 search trials | `assignments/final/figures/hyperparam_trials.csv`, sweep and replication rows | | |
| +2.27, +6.61 (inside the Fair Value figure) | `results/t7585/c1_score.json` | 301–308, 4,000 deals | 95% t over seeds |
| cue recall (inside the same figure) | `results/cue_recall_v2/probe.json` | 3 | none |
| +4.28 [0.82, 7.75] gated head, matched | `results/t7766/summary.json`, `primary.P1` | 301–308 | 95% t |
| 6.94 [3.51, 10.38] loss, legacy | `results/t7766/summary.json`, `primary.P2` | 301–308 | 95% t |
| 1 of 12 runs | `results/t7768/summary.json`, `manipulation.rows`, obs skill above 0.05 | | |
| 3,000 updates, oracle gains on all three tables | commit 4411044 `results/t7767/interim.json` (private remote), `primary` | 2 | 95% |

## Setup facts

| Fact | Source |
|---|---|
| 12, 8, 10 and 10 cards, goal suit has the colour of the 12-card suit, $10 a card, $200 pot | `figgie/engine.py`. The poster shows one example deck, the goal suit can also have 10 cards. |
| 128 raw numbers, 16 learned numbers | `scripts/t5894_ladder.py` `BNECK`: inputs 85 to 213 are compressed to 16 |
| Two of three opponents never trained against, on both tables | `figgie/rl/neon_belief.py` (`TABLES`) against `figgie/rl/train.py` (`HEUR_POOLS["tclean"]`: Bayesian, Adaptive Market Maker, reference PPO). Table A seats Fair Value, Bayesian, Market Maker. Table B seats Adaptive Market Maker, Pot Market Maker, The Hoarder. |
| Eight seeds, two network sizes, 1,000 deals each | Runs |
| One look after four of eight seeds | commit 6c020fc, 2026-12-04: the first upload has 38 of 112 runs, with seeds 301, 303, 305 and 307 at width 512, and an interim table (`CONFIRM_PARTIAL.md`). `CONFIRM_RESULT.md` on this branch does not mention it. |

## Left out or doubted

- "+18.19 at h=512" is wrong. +18.19 averages both widths. At width 512 the gain is +22.90 ± 3.17.
- The paper says every frozen-belief design is within ±0.40 of the baseline on Unseen Opponents. Compressed is
  −1.41 ± 1.29, so that sentence holds only for the other three.
- The paper calls only Table B unseen, yet Table A also has two of three opponents outside the training pool.
  Valuation Slots keep their gain there, so the poster shows both tables.
- 0.84 ± 0.52 is not the best learned belief on this rule. 1.15 ± 0.40 is.
- Cut from v4: Hanabi, the cross-game sweep, the scaling law, "360 runs" and the compute cost.

## HTML poster (`poster.html`, `build_poster_html.py`)

The build reads these raw files, draws the charts from them, and stops if a number in the running text differs.

| Panel | Source |
|---|---|
| Benchmark | `results/t5894/confirm_optA/*/result.json`, paired per seed, averaged over both widths |
| Fixed rule and cue recall | `results/t7585/c1_score.json` (Slots gain is C1a + C1d), `results/cue_recall_v2/probe.json` (`mingru@239`, 3 seeds) |
| Clip | `results/t7607/scores.json`, `scores.A` |
| Longer training | `results/t7767/final.json`, 2 seeds, exploratory. The Unseen drops have intervals that include zero. |
| Diverse opponents | `results/t7799/score.json`, `contrasts` |
| Two fixes | `results/t7766/summary.json`, `results/t7768/summary.json` |
| Clip × interface | T-7798, pending. The slot is marked in `poster.html`. |

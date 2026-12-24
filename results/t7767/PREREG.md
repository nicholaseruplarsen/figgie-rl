# T-7767: training four Figgie policies to saturation (written 2026-12-22, before any run)

No training, evaluation or GPU run of this study exists when this file is committed. The scorer has only read made-up
numbers (`scripts/t7767_synth.py`).

## Question

The paper trains every policy for 1000 updates. Study B of T-7585 (h128, 4 seeds) went on to 2000, and the Goal-Aware Oracle
gained another +26.82 a game on Matched opponents (90% interval 19.06 to 34.57). Slots gained +4.20 and the Hypernet +2.01,
both unresolved. Have the 1000-update policies stopped changing, and if not, how much profit is left?

## Runs

Arms base_cc (Yang 2026 PPO), slot_pool (Valuation Slots), m2_pool (Belief Hypernetwork) and oracle (Goal-Aware Oracle), hidden
size 512, seeds 401 and 402, 8 runs. The seeds are new, so the networks are independent of the paper's. All settings are those
of the paper's h512 runs: 64 environments, 256 steps, Adam at a constant 2.5e-4, tclean opponents, no self-play, from
the same behaviour-cloned start.

Runs start from that start and not from the old 1000-update checkpoints, which hold weights only. Continuing them would reset
Adam and put an artificial jump into the KL curve. Each run goes to 6000 updates and saves its weights every 250.

A run may pause and resume, also on another machine. latest.pt holds weights, Adam state and random states every 50 updates. The
games in progress are not saved, so a resumed run starts new games with new deals (new environment seeds). It is the same
training process, but not bit-identical to an unpaused run. Hosts and resumes are logged.

## Horizon

The interim analysis is at H = 3000. If some run has not reached 3000 by 06:00 UTC on 2026-12-23, H is the largest multiple of 250
that all 8 runs have reached, and at least 1500. The rule reads update counts only (`horizon` in `t7767_core.py`), never
profit. If no H of at least 1500 exists then, the interim waits until the runs reach one. Training continues to 6000 whatever the
interim shows, and the final analysis is at 6000. If the budget ends earlier, the final horizon is the largest common snapshot
above 3000, reported as a shortened run.

Fallback on the free course card: the same 8 runs, commands and rule. Only H changes. Arms and seeds are not dropped.

## Confirmatory endpoints

1. The oracle's profit at H minus its profit at 1000 updates, on Matched, Legacy and Unseen (3 endpoints).
2. log10 of each arm's last 250-update KL drift against the 0.01 tolerance (4 endpoints, one per arm). Above 0.01 the policy is still
   moving at H, below it the policy is inside the tolerance. This is a threshold reading of the seed mean, not a significance test.

The same gains for base_cc, slot_pool and m2_pool (9 numbers) are reported with intervals and scored as forecasts, but they are
descriptive. They get no test, no verdict and no registry seal. The first version of this file (commit 217c313) called all 12 gains primary with
Holm over 12. The registry refused that before any run, because my own forecasts give those nine a power below 8% at 2 seeds. With
Holm over the oracle's three, simulated power is 0.97 on Matched, 0.70 on Unseen and 0.60 on Legacy. The compute cap of 8 runs
rules out more seeds.

The final analysis repeats this for 6000 minus 3000. 6000 minus 1000 is secondary. Both checkpoints of a run play the same 1000 deals
per seed and table, greedy, from the unopened block 2,610,000 to 2,629,999 (`docs/TEST_BLOCKS.md`). The unit is the seed.

Two seeds give one degree of freedom per arm, where a t interval is 12.7 standard errors wide. I therefore pool the within-arm
variance over the 4 arms of a table (4 degrees of freedom, t = 2.776). This assumes equal variances across arms, which 2 seeds cannot
test. "Still improving" needs a Holm-adjusted p below 0.05 over the oracle's three endpoints and a positive interval. Otherwise the
oracle is unresolved.

Reach. Deal noise alone gives SD 2.05 per seed (paired per-deal SD about 65). With an assumed SD of 5 for the gain of one seed,
which is a guess informed by the oracle's 6.6 in Study B, the 95% half-width is 9.8 before Holm. Only the oracle is likely to
clear that. **An unresolved gain is not evidence of saturation**, and no equivalence claim is possible at 2 seeds.

## Saturation diagnostics (per run, every 250 updates)

1. Policy KL drift, the primary saturation metric: KL(policy at t || policy at t - 250) per decision, averaged over the fixed
   states of 32 Matched games (deals 2,700,000 on) played by the common starting policy. The trigger is Page's CUSUM on
   log(0.01 / KL) with slack 0.1 and threshold 1.0. It fires after about two checkpoints at half the tolerance. 0.01 nats
   bounds the mean total variation by 7.1% (Pinsker). Tolerances 0.03 and 0.1 are reported as sensitivity.
2. Rolling slope of profit over 3 checkpoints, with 95% intervals across seeds, on training profit in 250-update blocks (about
   16,000 games each) and on greedy play of 300 fixed deals (2,690,000 on). The second is too noisy to resolve a slope and is shown
   for completeness.
3. Fit of R(t) = Rinf - a t^-beta to the training blocks, with a 90% profile interval for the headroom, against wall hours. It is flagged
   "not identified" when beta is at the grid edge.
4. Policy entropy, value loss and explained variance, to tell convergence from an entropy collapse.

A run counts as saturated at the first update where two triggers have both fired: the KL trigger above, and a sequential test on
training profit. That test compares "level" with "rising by $1 per 250 updates", the unknown level projected out, maximised over
the start (Page), threshold 4.5, only on blocks after update 1000. In simulation (`t7767_calibrate.py`, block SD 1.2) it fires falsely
in 2.5% of runs over 20 blocks when the gain is $1, and a median 1500 updates after profit goes flat. A slower gain of $0.5 would be called flat
in most runs. An arm counts as saturated when both seeds do. No run stops early.

A constant learning rate leaves a floor under the KL. The lag exponent log2(KL at lag 500 / KL at lag 250) tells the cases apart:
2 is steady motion, 1 a random walk, 0 jitter around a fixed policy. The KL between the two seeds at equal t gives the scale.
The last two lags are repeated on states that the policy at H visits.

## Forecasts

`predictions.json` has a median and 90% interval for the 12 gains (3000 minus 1000) and for log10 of the last KL drift per arm. For
another pair of updates the median scales with the log of their ratio and the widths stay. Gains are scored by hit rate, mean IS90
and relative Winkler score against a "no change" interval of ±5.8 (1.645 · 5 / √2). I expect no arm to count as saturated by
3000.

## Controls

1. A run refuses to start without a clean pushed commit whose code hash matches. "unknown" is refused.
2. Oracle placebo, per seed and checkpoint: the same oracle network, shown a random suit per game instead of the goal, on the same
   Matched deals. It must earn less than the oracle in every case. If not, the oracle rows are not interpreted.
3. A/A: every primary evaluation repeats its first 8 deals and must match exactly. KL of a policy against itself must be 0.
4. The scorer refuses gaps in the logs, other deals, other weights, mixed commits and smoke runs. A failed run is resumed or rerun with the
   same seed, never replaced.

## What could mislead

- Two seeds. A shared shift of both seeds is invisible.
- Training profit comes from the sampling policy, the primary endpoint from greedy play.
- The KL bank holds states of the starting policy. Drift on states that later policies visit may differ, hence the second bank.
- 1000 updates here are new networks. They need not reproduce the paper's Table 1 seeds.

Evaluator (sha256 of t7767_score.py, t7767_core.py, t7766_core.py and placebo_gate.py joined): a03437ae0ad6882ff1733eadb9542c70547d03384711d692ffc072cd139aaf49

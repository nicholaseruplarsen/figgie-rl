# T-7766 amendment 1: a placebo draw that is new for every deal (2026-12-22)

Written after the first placebo gate and before any training or any evaluation on the test block. The question, arms, primary
endpoints, margins, forecasts, seeds and evaluator are unchanged. The evaluator hash and Trackinizer seals #7545, #7546 and
#7547 still hold.

## What happened

The first gate ran at commit 83fd293 and was inconclusive, so nothing trained. Its numbers are in `gate1/gate.json`:
mean placebo p[goal] minus 0.25, with 98.33% intervals over 2000 games.

| table | offset | interval |
|---|---|---|
| Matched | +0.0151 | [0.0021, 0.0281] |
| Legacy | +0.0174 | [0.0031, 0.0317] |
| Unseen | +0.0091 | [-0.0051, 0.0234] |

## Cause

The placebo permuted the suits of the belief by a hash of the player's own dealt hand and seat. Only about 1000 such keys
exist (487 in the 2000 gate deals), so the draws repeat and do not average out. A check that only deals cards found the goal
suit left in place in 29.1% of the gate deals and 28.0% of 100,000 other deals, where 25% is right. In those games the placebo
is the true belief about the goal. The three tables share deals and draws, so they are one piece of evidence and not three.

The design had a second flaw. The policy sees its own hand, so it could have learned to undo a permutation fixed by that
hand. More gate deals would not have fixed either flaw.

## Changes

1. The permutation now hashes all four dealt hands and the seat. The policy never sees the other three hands. On the same
   100,000 other deals the goal suit stays in place in 25.0%, with 98,979 distinct keys. Two unit tests cover the uniform
   rate and the independence from the player's own hand.
2. The gate runs again on deals no gate has used, 250 to 999 of each seed's 1000 in the 2,520,000 block: 750 per seed, 6000
   per table. The margin stays ±0.02 and k stays 3. The expected half-width is 0.008. The first gate's games are not pooled in.
   If this gate does not pass, the study stops with that as its result.
3. The result files of the first gate stay where they are, and every run of the study now comes from this amendment's commit
   into a new output directory.

Execution details, with no effect on the design. Up to 16 trainings run at once on one card. The number of worker processes per
training does not change its random numbers, because every environment has its own seed. Seeds 301-304 and 305-308 may each run on
a rented machine, as the preregistration already allows for whole seed blocks. Each machine first repeats the smoke test and
stops unless both comparators reproduce 20 of 20 earlier profits.

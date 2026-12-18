# Cue recall, version 2: prereg

Written 2026-12-18 by Elad (T-7585), before any game of this version was recorded. The seal is the commit that adds
this file, pushed to figgie-rl-neon before the run. The design is not blind: version 1's numbers (one training seed)
were known and set the medians below.

Version 1 (run f6197c77, job 5ee6fb51, code dc4dc72) stays `invalid`. A pass here is a new result.

## Question

A random cue in {0, 1, 2, 3} is added to the decision-0 input of recorded games. Can a trained memory core's state
still tell which cue it was at decisions 60, 120 and 239?

## Step 1: exact leak check

`scripts/cue_recall_v2.py leak` re-records version 1's 2,000 games (indices 0 to 1,999, cue seed 0) and records the fresh
games. For both sets it requires:

- every input after decision 0 is byte-identical with and without the cue
- the memoryless core's state at decisions 1, 60, 120 and 239 is byte-identical with and without the cue
- the cue changes the decision-0 input in every game

If the states are byte-identical at decision 1, they can't hold the cue, so version 1's 27.0% was chance. If any check
fails, the test is invalid and the probe does not run.

The re-recording uses today's code. The flow features and the recording script's game seeds are unchanged since dc4dc72,
but version 1 saved no inputs, so identity with its recorded arrays can't be shown.

## Step 2: probe on fresh games

- Games: indices 1,000,000 to 1,009,999 (engine seeds 1,050,000 to 1,059,999), not used by any earlier recording.
- Recorder: none_s0. Cue seed 7585. Probe: the 5-fold cross-validated linear probe of version 1.
- Nets: the saved none, minGRU and GRU checkpoints in runs/memory, training seeds 0, 1 and 2. Version 1 used one seed.
- Random-init minGRU and GRU (init seeds 0, 1, 2) are reported as a floor and decide nothing. The transformer is left out
  because its 128-decision window makes it a different question.

## Gate, from `scripts/placebo_gate.py`

- Placebo: memoryless accuracy minus 25%, for 3 seeds at decisions 1, 60, 120 and 239, so 12 checks.
- Harm margin: 3 points. Version 1's surprise was 2.0 points, and the smallest late memory effect in it was 16.4.
- Intervals are at level 1 − 0.05/12, so a harmless gate fails at most 5% of the time. At 10,000 games the half-width is
  about 1.24 points, so a core at chance should pass.
- Positive control: all nine trained nets read the cue at decision 0 with more than 40% accuracy.
- A failed leak check, control or placebo makes every verdict `invalid`. An inconclusive placebo makes them inconclusive.

The unit is a game. Cross-validated predictions share training folds, so games are only nearly independent.

## Verdicts

There are 18 intervals (2 cores, 3 decisions, 3 seeds), each at level 1 − 0.05/18. For each core and decision:

- `carries the cue` if all three seeds' intervals lie above 28%
- `does not carry the cue` if all three lie below 28%
- `unresolved` otherwise

| id | accuracy, mean of 3 seeds | median | 90% interval |
|---|---|---|---|
| R1 | minGRU at decision 60 | 70% | [52, 82] |
| R2 | GRU at decision 60 | 65% | [44, 80] |
| R3 | minGRU at decision 239 | 54% | [35, 68] |
| R4 | GRU at decision 239 | 40% | [27, 55] |

## What it can't show

The policies never trained with a cue. A pass shows that the trained core carries an input forward, not that the policy
uses it. Three training seeds support a statement about these nets, not about the training recipe in general.

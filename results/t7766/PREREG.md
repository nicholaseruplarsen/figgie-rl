# T-7766: frozen Valuation Slots with a gated residual belief head (written 2026-12-22, before any run)

No training, evaluation or GPU run of this study exists when this file is committed. The scorer has only read made-up
numbers (`scripts/t7766_synth.py`).

## Question

In the paper's Table 1 (h512, seeds 301-308) the Belief Hypernet earns more than Valuation Slots against the opponents it
trained with (+32.29 against +21.75 a game) and less against Legacy (+6.35 against +10.58) and Unseen opponents (+3.70
against +5.06). Can one model keep both advantages, if a trained Slots policy is frozen and only a zero-initialised
bilinear belief head is trained on top, scaled by the confidence of the belief?

The premise is weaker than the point estimates suggest. Hypernet minus Slots over the 8 seeds is +10.54 ± 4.10 on Matched,
but -4.23 ± 4.62 on Legacy and -1.36 ± 1.93 on Unseen (95% t intervals). The out-of-distribution advantage of Slots is not
itself significant.

## Design

logits = Slots(x) + g(p) · hyp(z) b(p), where z is the frozen trunk state, b the belief features and
g = 1 - H(p)/log 4, exactly 0 at a uniform p. The base (encoder, trunk, actor, critic) is frozen. A zero-initialised value
head on (z, b) trains with the policy head, about 2.1M trainable parameters in total.

| arm | belief the head reads | gate |
|---|---|---|
| gated | encoder posterior p | g(p) |
| ungated | p | 1 |
| gated_temper | log prior + (1 - u²)(log p - log prior), u = H(p)/log 4, prior = exact hand posterior | g(p) |
| gated_placebo | p with its suits permuted by one uniform draw per game | g(p) |

The form 1/T(u) = 1 - u² was chosen without a pilot. The placebo has the same entropy, gate, head size and extra training
as gated, but its belief is blind to the goal. Gated minus placebo is therefore the part due to the belief. Gated minus
Slots also contains 1000 extra updates and whatever a goal-blind head can learn.

Each arm trains for 1000 updates (64 environments, 256 steps, lr 2.5e-4, tclean pool, no self-play) from the same-seed Slots
checkpoint. Comparators are the existing slot_pool and m2_pool h512 checkpoints from commit 8f4acea, checked by sha256
(`manifest.json`) and by reproducing their first 20 earlier profits exactly.

Evaluation is greedy on deals 2,410,000 + 10,000·(seed - 301), an unopened block (`docs/TEST_BLOCKS.md`): 1000 deals per seed on
Matched (T_clean_rs) and Legacy (T_eval), 4000 on Unseen (T_heldout). All six models play the same deals.

## Seeds, order and the interim look

The analysis is at 8 seeds, 32 runs. Runs go in whole seed blocks, 301-304 first. A seed block (4 trainings and 6
evaluations) stays on one machine, and different blocks may use different machines. One look is planned when seeds 301-304
are complete. It is reported as interim, with 95% intervals and no verdicts, and seeds 305-308 run whatever it shows. At 4
seeds the expected half-widths are 5.1 (Matched), 5.0 (Legacy) and 2.2 (Unseen), so it can only show a large effect. If seeds
305-308 never run, the study stays unresolved and is reported as such.

## Primary endpoints

The unit is the seed: the mean over shared deals of the paired profit difference, gated minus Slots, with a 95% t interval
over 8 seeds.

| id | opponents | claim | yes if | no if |
|---|---|---|---|---|
| P1 | Matched | gated earns more than Slots | lower end > 0 | upper end < 0 |
| P2 | Legacy | gated loses less than the Hypernet's own deficit | lower end > -4.23 | upper end < -4.23 |
| P3 | Unseen | the same | lower end > -1.36 | upper end < -1.36 |

"Both advantages in one model" needs all three to be yes, so no multiplicity correction is applied to that joint claim.
Each alone is reported as a single endpoint. Anything else is unresolved.

Secondary, reported with 95% intervals and no correction: gated - ungated, temper - gated, gated - placebo and gated -
Hypernet on each table. If gated - placebo on Matched is not above 0, a P1 yes is not credited to the belief.

Reach. The pilot seed SDs of Hypernet minus Slots are 4.90, 5.53 and 2.31, of which 2.41, 1.74 and 1.46 is deal noise at
1000 deals. Here both models share a base, so I assume half the between-seed part. That is an assumption, not a
measurement. It gives planned SDs 3.22, 3.15 and 1.37 and half-widths 2.69, 2.63 and 1.14. Unseen uses 4000 deals because at 2000
my own forecast made P3 more likely than not to be unresolved. It is still close: P(unresolved) is 0.23, 0.42 and 0.48.

## Forecasts

`predictions.json` holds a median and 90% interval for the 3 primary and 12 secondary contrasts. Widths come from the planned
SDs plus my uncertainty about the effect. Scoring is the mean IS90, the relative Winkler score against a "no effect"
interval of the pilot's own 90% half-width (3.28, 3.70, 1.55), and the hit rate.

## Gates

1. A run refuses to start without a clean pushed commit whose code hash matches. "unknown" is refused.
2. Before any training, the frozen Slots policy plays 250 deals per seed and table (2,520,000 block) while the placebo belief
   watches. Per-game mean placebo p[goal] must lie within 0.25 ± 0.02 on all 3 tables (`placebo_gate.py` v3, k = 3). Fail or
   inconclusive stops the study until an amendment. Per-seed values are logged.
3. A run whose frozen base moved, whose evaluation did not use its final checkpoint, or whose comparator does not reproduce
   makes the scorer refuse. Failed runs are rerun with the same seed, never replaced.

## Saturation log (reported only, no run stops early)

Every 250 updates: KL(new || old) on the fixed states of 32 games, greedy profit on the same 200 Matched deals, its slope over 3
checkpoints, policy entropy, value loss and explained variance. At the end: a power-law fit of the headroom (also on
50-update training blocks, flagged when not identified), CUSUM on KL and on profit gains, and an SPRT of +1 a game per 250
updates against 0. Consecutive gains share a checkpoint, so its error rates are nominal.

## What could mislead

- The gate measures confidence, not correctness. The encoder was overconfident on Unseen (-0.07 bits against the hand prior,
  calibration error 0.25), so the gate may stay open where it should close. The gate's mean per table is logged.
- Seeds 301-308 are the paper's networks. New deals test new games, not new networks.
- One of the three Unseen opponents (AdaptiveMM) is in the training pool.
- A gain on Matched may be longer training. The placebo arm controls for that.

Evaluator (sha256 of t7766_score.py, t7766_core.py and placebo_gate.py joined): bc52d01206b3c12d17c3f1da84b7f03ced92a38e27477983f2641a465736ba67

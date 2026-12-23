# T-7768: does a world model help Figgie PPO against unseen opponents? (written 2026-12-22, before any run)

No training, evaluation or GPU run of this study exists when this file is committed. The scorer has only read made-up
numbers (`scripts/t7768_synth.py`).

## Question

In the drone-racing world-models project, agents that learned a latent dynamics model kept flying under a severe layout
shift where recurrent PPO did not, although both did equally well on the standard track. Does learning market dynamics
likewise help a Figgie policy against opponents it never trained with?

Two mechanisms could carry such a gain. Predicting the future could shape a better state, or the model could be used to look
ahead when acting. They are tested apart: the first by training, the second by evaluation of the same checkpoints.

## Design

The policy is unchanged: encoder, GRU state z, actor and critic, with Valuation Slots or the Belief Hypernet. A small GRU
(width 256) starts from (z_t, a_t) and rolls 8 ticks forward without seeing any later observation or action. At each step
k it predicts the change of 52 public market inputs since t (all quotes, last prices, trade counts, net buys per opponent) and the
training reward, and at k = 8 the policy's own later state z (taken from the rollout, no gradient). Targets are divided by
running standard deviations. The three mean squared errors weigh the same, and their mean enters the PPO loss with
coefficient 0.5. This is the auxiliary world-model loss. The horizon, width and coefficient were chosen without a pilot.

| arm | backbone = comparator | world-model targets |
|---|---|---|
| slots_wm | slot_pool | the real future |
| slots_wm_shuf | slot_pool | whole target rows dealt to random (time, game) positions |
| hyper_wm | m2_pool | the real future |
| hyper_wm_shuf | m2_pool | shuffled |

The shuffled arm is the placebo. It has the same network, parameters, loss form, target marginals and compute, but nothing
about the state or action predicts its targets. The shuffle has its own random generator, so both arms start from the same
weights and random streams. With coefficient 0 the trainer reproduces model-free PPO bit for bit (unit test on made-up
observations).

Lookahead (`_plan`) needs no training. While more than 8 ticks remain, the final checkpoint re-ranks its 5 most likely legal
actions by log pi(a) + Q(a)/0.5, where Q is the predicted 8-tick discounted reward plus the critic at the predicted state, in reward
units ($10). It is evaluated for slots_wm, slots_wm_shuf and hyper_wm.

An explicit opponent latent is left out. The GRU state already reads the opponents' order flow over the whole game, and a
separate latent would add a second change to the same arm.

Each arm trains exactly as its comparator did: h512, 1000 updates, 64 environments x 256 steps, lr 2.5e-4, tclean pool, no
self-play, same behaviour-cloned start. Comparators are the existing slot_pool and m2_pool h512 checkpoints of commit
8f4acea, checked by sha256 and by reproducing their first 20 earlier profits (`results/t7766/manifest.json`).

Evaluation is greedy on deals 2,610,000 + 10,000 (seed - 301), an unopened block (`docs/TEST_BLOCKS.md`): 1000 deals per seed
on Matched (T_clean_rs) and Legacy (T_eval), 4000 on Unseen (T_heldout). All models of a seed play the same deals.

## Runs and fallback

| block | arms | seeds | trainings |
|---|---|---|---|
| A | slots_wm, slots_wm_shuf | 301-304 | 8 |
| B | hyper_wm, hyper_wm_shuf | 301-304 | 8 |
| C | slots_wm, slots_wm_shuf | 305-308 | 8 |

Blocks run in the order A, B, C. The full design is all three. The free-card fallback is A and B, or A alone if capacity is
shorter. Scoring starts once, when all planned blocks are done or at 06:30 UTC on 2026-12-23, whichever is first. A block
that is incomplete by then is left out whole. So Slots is scored on 8 seeds with A and C, on 4 with A alone, and Hypernet on
4 or not at all. Which seeds count depends on completion only, and no evaluation profit is read before scoring. If A is incomplete, scoring waits for it.
Runs finished later are reported as a separate, unsealed addition.

## Primary endpoints, both on Unseen

The unit is the seed: the mean over shared deals of the paired profit difference, with a 95% t interval.

| id | contrast | claim | yes if | no if |
|---|---|---|---|---|
| P1 | slots_wm - slot_pool | a gain above $5 | lower end > 5 | upper end < 5 |
| P2 | slots_wm - slots_wm_shuf | a gain above $5 | lower end > 5 | upper end < 5 |

Why $5 and not 0. The drone result that motivates this study was several-fold, so a large gain is the claim to test. $5 would about
double what Slots earns on Unseen (5.06), and is about 8% of the $61.8 that knowing the goal suit adds over the base policy there.
A primary against 0 was drafted first (commit 9bbb3aa). The registry refused it: with my forecast and 4 seeds it would be
inconclusive with probability 0.93, and no affordable number of seeds changes that. The margin was then changed, with the
forecasts left as they were. No run existed.

The sign is still reported, as a secondary reading of the same two intervals. "Helps" needs both lower ends above 0, "hurts" both upper
ends below 0, and "does not help" one upper end below 0. Both contrasts are needed because P1 alone could be any auxiliary loss, and P2
alone could be a harmful placebo. No multiplicity correction is applied, since the joint claims need both. If the sign is unresolved, the
answer is "unresolved", with "a gain of $5 or more is excluded" added when an upper end is below 5.

Other secondary contrasts, with 95% intervals and no correction: the same two contrasts on Matched and Legacy, both for the Hypernet on all
three tables, and plan minus no plan for three models on all three tables.

Reach. The pilot is the seed-level difference Hypernet minus Slots over seeds 301-308, which compares two independently
trained networks as here. Its SD is 4.90 (Matched), 5.53 (Legacy) and 2.31 (Unseen) at 1000 deals. On Unseen 1.46 of that is deal noise, so
4000 deals give a planned SD of 1.93.

| table | planned SD | 95% half-width, 4 seeds | 8 seeds | effect found with 80% power, 4 seeds | 8 seeds |
|---|---|---|---|---|---|
| Matched | 4.90 | 7.8 | 4.1 | 9.9 | 5.6 |
| Legacy | 5.53 | 8.8 | 4.6 | 11.1 | 6.3 |
| Unseen | 1.93 | 3.1 | 1.6 | 3.9 | 2.2 |

Four seeds can only show a large effect. An unresolved sign there is not evidence of no effect.

## Forecasts

`predictions.json` holds a median and 90% interval for the 2 primary and 19 secondary contrasts. Each half-width is 1.645
times the root sum of squares of the planned standard error at 4 seeds and my own uncertainty about the effect ($3, $3, $1.5 for
training contrasts and $5, $4, $2.5 for planning, on Matched, Legacy and Unseen). Planning contrasts share a network, so I assume half the
pilot SD, which is an assumption and not a measurement. Scoring is the mean IS90 (Winkler interval score), the relative Winkler score
against a "no effect" interval of the pilot's own 90% half-width, and the hit rate. I expect little: +0.3 and +0.5 on the primaries.

## Checks and logs

1. A run refuses to start without a clean pushed commit whose code hash matches. "unknown" is refused.
2. Manipulation check, per seed: world-model skill on the market inputs over the last 100 updates, 1 - squared error / squared error
   of the mean drift at each horizon. It must be above 0.05 for every real run and below 0.05 for every shuffled run. If not, the
   answer is "not a test", whatever the profits. It is measured on training rollouts, whose rows are reused for 4 epochs.
3. Transfer of the world model (reported only): skill over "no change" at horizons 1 to 8 on 100 development games per seed on
   each table. This tells whether the dynamics model itself carries over to unseen opponents.
4. The scorer refuses if a comparator does not reproduce, an evaluation did not use its final checkpoint, or commits differ.
   Failed runs are rerun with the same seed, never replaced. Placebo values are logged per seed.
5. Saturation, no run stops early: policy KL drift on a fixed state bank every 50 updates, and every 250 updates greedy profit on
   200 Matched deals, slope, power-law headroom, CUSUM and SPRT, as in T-7766. Also the policy's gradient norm before clipping.

## What could mislead

- Seeds 301-308 are the paper's networks. New deals test new games, not new comparator networks.
- The comparators were trained earlier, maybe on another card. The shuffled arm is the control trained with this code.
- The auxiliary gradient shares the policy's clipping budget, so either arm can lose PPO signal. P1 would show that as a loss.
- The model predicts the future under the current policy, given only the first action. Its Q values are not off-policy safe.
- One of the three Unseen opponents (AdaptiveMM) is in the training pool.

Evaluator (sha256 of t7768_score.py, t7768_core.py, t7766_core.py and placebo_gate.py joined): dee347480879c2a250ecd1cb9dae587af0d28e8997da1526badd4f5181fd50a5

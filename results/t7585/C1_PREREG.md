# T-7585 C1: what the pool encoder is worth to a trader that never learned (preregistration)

Sealed 2026-12-18, before any game of this study was played. The commit that adds this file is the seal.

## Question

slot_pool and m2_pool earn more than base_cc on T_clean_rs after PPO training with the pool encoder. How much does the
same encoder earn for a fixed trader with no learning?

## Design

- Trader: FairValue with edge 2, the CS224R script. It values suit s at 10 times its goal probability.
- Beliefs, all on the same deals, seats and opponent seeds: `hand` (its own prior from the starting hand), `pool`
  (`pool_quotes_trades.pt`, stepped every tick by the featurizer slot_pool uses), `oracle` (the true goal) and `wrong`
  (a fixed wrong suit). `plain` is FairValue without the wrapper.
- Policies: the saved T-5894 base_cc, slot_pool and m2_pool checkpoints at h128, 1000 updates, seeds 301–308. Width
  512 exists too. h128 is used because the main analysis already evaluates it on this block, so C1 says nothing about width.
- Table T_clean_rs. Deals: the T-7585 fresh block, 4000 for each seed label 301–308, 1,110,000 to 1,183,999.
- Estimand: the mean over 8 blocks of the paired difference in $/game, with 90% and 95% t intervals (df 7).
- There is one encoder, and the fixed trader has no training seed. Its interval covers deals only. The policy contrasts
  cover deals and policy training seeds. None of them covers retraining the encoder.

## Predictions

| id | contrast | median | 90% interval |
|---|---|---|---|
| C1a | FairValue with pool belief − FairValue with hand prior | +2.5 | [−0.5, +6.0] |
| C1b | slot_pool − FairValue with pool belief | +21.0 | [+17.0, +25.0] |
| C1c | m2_pool − FairValue with pool belief | +27.0 | [+22.5, +31.5] |
| C1d | (slot_pool − base_cc) − C1a | +5.0 | [+1.0, +9.0] |

What I knew when I wrote them, all from the 600k block: base_cc 12.84, slot_pool 20.36 and m2_pool 26.33 $/game,
FairValue −3.42 with the hand prior, +1.39 ± 0.60 more with the DR encoder, and +72.90 ± 1.10 more with the true goal (that
one on T-7569's own block). FairValue with the pool encoder has not been run on T_clean_rs. The pool encoder's read of
the goal was already measured there with FairValue in the seat, at +0.39 bits over the hand prior, against +0.54 for the DR
encoder. C1a is therefore a guess near the DR result, with room for a better or worse payoff.

## Reading rules, fixed now

- C1a: the belief pays without learning if the 90% interval is above 0, costs money if it is below 0, and is
  unresolved otherwise.
- C1d: PPO turned the encoder into more money than the fixed trader did if the 90% interval is above 0. Below 0 means
  less. Otherwise unresolved. An unresolved result is not evidence that the two are equal.
- C1b and C1c compare whole agents. They mix the belief with everything else PPO learned, so they do not measure what the
  belief is worth.
- FairValue is one script. A small C1a would say this script cannot use a partial belief, not that no script can.

## Validity

- `hand` must equal `plain` on every deal. One difference and the scorer refuses.
- The 95% interval of `oracle` − `hand` must be above 0 and that of `wrong` − `hand` below 0. Otherwise the run is
  invalid and gets reported as such.
- `scripts/t7585_fairvalue.py score` checks every file's block, deals, seed, encoder hash and training recipe, and
  prints nothing if one is wrong.

## Order

The FairValue part can be scored as soon as it is in, because it opens no policy result. C1b, C1c and C1d read fresh-block
results of T-5894 checkpoints that the main T-7585 analysis also uses, so the scorer refuses them until that analysis
has been scored. C1 shares the fresh block with that analysis, so the two are not independent confirmations.

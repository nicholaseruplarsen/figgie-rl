# T-7833 preregistration: self-play and the fast-C sweep on Figgie

Sealed 2026-12-25, before any training run of the study. `inputs.json` holds the sha256 of this file and of the code
and checkpoints it depends on; the runner refuses a non-smoke run whose files differ.

## Question
Fixed-pool PPO gains almost nothing at the Unseen table. Does 4-seat self-play with a belief head trained on self-play
data do better there? Second: do lower PPO clip values or another width change the fixed-pool result?

## Runs
- Self-play (JAX): arms `sp` (belief loss 0.5), `sp_noaux` (0), `sp_league` (0.5, a quarter of games against uniformly
  drawn past selves), `sp_scratch` (0.5, random initial weights; the others start from the h512 BC file). h 512,
  4096 games per update, one whole 960-turn game per update, 500 updates, lr 2.5e-4, clip 0.2, 4 epochs of 8
  minibatches. Seeds 601-606. 24 runs.
- Fast-C sweep (PyTorch PPO, C engine, the T-7798 recipe: base_cc, BC init, tclean pool, 1000 updates, 64 x 256):
  h512 at clip 0.0015625, 0.003125, 0.00625, 0.0125; h128, h256, h1024 at clip 0.0125. Seeds 501-506. 42 runs.
  The C trainer draws opponents from its own stream, so its h512 / 0.0125 cell is not a replication of T-7798.

## Evaluation
Final: 4000 deals per table per seed, argmax ego, paired deals (common random numbers), tables Matched
(`T_clean_rs`), Legacy (`T_eval`), Unseen (`T_heldout`). Deals are block 3000000-3059999, already opened by T-7798:
never trained on, but not fresh, so results are paired comparisons with T-7798 on reused deals. Seed 60k plays the
deals of seed 50k. Baseline: T-7798 `base_cc` clip 0.2, its saved per-deal profits.

## Tests (t over 6 seeds, two-sided, `scripts/t7833_core.py`)
- Primary, one test: `sp` minus baseline on Unseen.
- Secondary, Holm within each family: the other 11 self-play contrasts; 9 clip contrasts (lower clip minus 0.0125 at
  h512); 9 width contrasts (width minus h512 at clip 0.0125).

## During training (descriptive, no test)
About 20 dev evals per run on deals 3100000-3100199, disjoint from the final block: profit and win share per table,
trades per game, and for self-play the belief head's information gain over card counting at Unseen. Nothing is
selected or stopped on them: every run trains to the end and the final checkpoint is evaluated.

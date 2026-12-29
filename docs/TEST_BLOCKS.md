# Evaluation deal blocks

A deal block is a test block only for the first study that opens it. After that it is development data, and results on
it are exploratory. `scripts/deal_blocks.py` reads the table below, and `scripts/t5894_ladder.py` refuses
`--block confirm` unless the study owns an unopened test block that holds every deal it asks for.

How to use it:

1. Before a study seals its design, add a row with status `reserved`, the study's ticket and deals no row covers.
2. Run with `--block confirm --study T-XXXX`.
3. When a result on the block is opened, set the status to `opened` with the date. The owner can finish that study on
   it. Every other study has to take a new block.
4. `development` means no study may use the block as a test.

A deal g is played with engine seed 1,000,000 + g. Per-seed blocks start at first deal + 10,000·(seed mod 100 − 1) for
seeds x01 to x08, and the row gives the whole span. Dates are when results were committed or posted. They were
reconstructed on 2026-12-18 from script headers, result files and git history, so rows before T-7585 may miss an informal
look. Training and recording deals are listed because they must not be reused as test deals.

| first | last | tables | seeds | studies that opened it | opened | status |
|---|---|---|---|---|---|---|
| 50000 | 59999 | probe table | none | T-7585 cue recall v2 (recording indices 1000000 to 1009999) | not opened | reserved |
| 100000 | 105299 | midterm tables | any | causal test, E2, cc_check, belief-value, belief-v2 pilots | 2026-11 | development |
| 110000 | 122999 | belief-v2 E and A | one run | belief-v2 | 2026-11 | development |
| 190000 | 259999 | T_eval, T_probe, T_heldout | none | Neon-E1 and its pilot, Neon-E2a pilot, belief-v2 training | 2026-11-20 | development |
| 300000 | 321999 | T_eval, T_probe, T_heldout | none | Neon-E2a | 2026-11-20 | development |
| 370000 | 410399 | T_eval, T_probe, T_heldout | Neon-E2b seeds | Neon-E2b and its pilots | 2026-11-20 | development |
| 510000 | 589999 | T_clean, T_clean_rs, T_eval, T_heldout | 201-208 | T-5894 pilot | 2026-12-03 | development |
| 610000 | 689999 | T_clean, T_clean_rs, T_eval, T_heldout | 301-308 | T-5894, whitebox, unseen-adapt, figgie-abh, T-7585 (secondary) | 2026-12-04 | development |
| 700000 | 789999 | T_clean, matched pool | none | T-5894 encoder diagnostics, gate, training and fragility | 2026-11-30 | development |
| 850000 | 862999 | T_clean_rs, T_eval, T_heldout | none | unseen-adapt stage A | 2026-12-07 | development |
| 910000 | 989999 | T_clean_rs | 301-308 | whitebox fit, unseen-adapt DR training (920000 on) | 2026-12-05 | development |
| 1110000 | 1183999 | T_clean_rs, T_heldout | 301-308 | T-7585 | not opened | reserved |
| 2010000 | 2080999 | T_clean_rs, T_eval, T_heldout | 1-8 | T-7569 | 2026-12-16 | development |
| 2110000 | 2110199 | T_clean_rs, T_eval, T_heldout | 1 | T-7569 pilot | 2026-12-16 | development |
| 2200000 | 2299999 | vs FV + Bayes + MM | 760701-760725 | T-7607 | not opened | reserved |
| 2410000 | 2489999 | T_clean_rs, T_eval, T_heldout | 301-308 | T-7766 | not opened | reserved |
| 2500000 | 2539999 | T_clean_rs, T_eval, T_heldout | 301-308 | T-7766 | 2026-12-22 (training curves, KL bank, placebo gate, smoke) | development |
| 2610000 | 2689999 | T_clean_rs, T_eval, T_heldout | 301-308 | T-7768 | 2026-12-22 | opened |
| 2690000 | 2699999 | T_clean_rs, T_eval, T_heldout | 401-402 | T-7767 | 2026-12-22 (profit curve, smoke) | development |
| 2700000 | 2739999 | T_clean_rs, T_eval, T_heldout | 301-308, 401-402 | T-7767, T-7768 | 2026-12-22 (world-model accuracy check, smoke, T-7767 KL bank) | development |
| 2810000 | 2889999 | T_clean_rs, T_eval, T_heldout | 301-308 | T-7799 | 2026-12-24 | opened |
| 3000000 | 3059999 | T_clean_rs, T_eval, T_heldout | 501-506 | T-7798 | 2026-12-24 | opened |
| 2900000 | 2900039 | T_clean_rs, T_eval, T_heldout | 501-506 | T-7798, T-7833 (smoke) | 2026-12-25 | development |
| 3100000 | 3100199 | T_clean_rs, T_eval, T_heldout | all | T-7833 (in-training dev evals) | 2026-12-25 | development |
| 7600000 | 7600999 | JAX training streams (root key 7600000 + seed) | 601-606, 798 | E3-Kyle | not opened | reserved |
| 7700000 | 7709999 | JAX reset keys, smoke and pilot | 798 | E3-Kyle | not opened | reserved |
| 7710000 | 7719999 | JAX reset keys, synthetic development | 601-606 | E3-Kyle | not opened | reserved |
| 7800000 | 7859999 | final deals: JAX reset keys and engine deals | 601-606 | E3-Kyle | not opened | reserved |

T-7585 covers its main analysis and C1, the FairValue comparison sealed in `results/t7585/C1_PREREG.md`.

Seeds 301–308 are also used up as training seeds for a fresh claim about the T-5894 arms. A new block tests new deals, and
it does not make the old trained networks independent.

Deals 2,200,000 to 2,299,999 are reserved by T-7607 on its own branch, so T-7766 starts above them.
Its test block has 1000 deals per seed on T_clean_rs and T_eval, and 4000 on T_heldout.

T-7768 draws its learning curves and its KL state bank on the T-7766 development deals 2,500,000 to 2,510,031. On T_heldout both studies
play 4000 deals per seed, on the other tables 1000.

T-7767 and T-7768 reserved overlapping blocks on parallel branches. T-7767's test deals, 2,610,000 to 2,610,999 and 2,620,000 to 2,620,999,
are also the test deals of T-7768 seeds 301 and 302, which was scored first (2026-12-22, 22:38 UTC). The block is therefore T-7768's in the
table, and by the rule above the T-7767 results on it are exploratory. The two studies are not independent evidence.

E3-Kyle's rows cover two generators. In JAX a number is a reset key, `jax_env.reset(PRNGKey(n))`. In the C engine deal n
is played with seed 1,000,000 + n, so its final deals use engine seeds 8,800,000 to 8,859,999. None of these numbers
falls in another row, before or after the offset.

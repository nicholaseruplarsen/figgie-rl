# Preregistration for T-7607: Figgie PPO Clip Study

Date sealed: 2026-12-20
Ticket: T-7607
Author: Wolfgang (for Geoff, course 80245013)
Branch: `wolfgang/t7607-clip-study` on `private` (`figgie-rl-neon`)

## Research question

When a hyperparameter sweep lands on an extreme setting, is it a real discovery or a tuning artefact? In our exploratory E1 sweep on Figgie PPO, PROTEIN's top trials clustered at clip coefficients of 0.025 to 0.028 (against the 0.025 search floor and 0.2 PPO default), reaching $18.44 per game on trial 3. All four E1 PROTEIN cells shared that same trial 3 draw because they used tuner seed 0. Random search over 49 AdamW trials showed no low-clip advantage (rank correlation +0.03, best $16.90 at clip 0.8). Furthermore, E1 PROTEIN varied training length across 500, 1000, and 2000 updates (8.2M to 32.8M steps), while random search ran every trial for 1000 updates (16.4M steps), confounding training length with tuner.

This preregistration seals a four-part confirmatory study (Parts A to D) on Figgie only. All training and evaluation settings, fresh seeds, fresh deal blocks, hypotheses, primary contrasts, multiplicity rules, and decision rules (including unresolved) are fixed here before any run launches.

## Exact E1 baseline settings sealed at launch

Every training and evaluation command prints a JSON manifest of all sealed settings and asserts exact equality before running. Any mismatch aborts with a non-zero exit code.

| Setting | Sealed E1 value | Source |
|---|---|---|
| Architecture (`--arch`) | `none` | `none-protein-adamw/trial_003/rsrun/run.json` |
| Flow features (`--flow`) | `True` | `trial_003/rsrun/run.json` |
| Window (`--window`) | `128` | `trial_003/rsrun/run.json` |
| Initial checkpoint (`--init`) | `checkpoints/bc_none.pt` | SHA-256 `73bab7d4a9cdceb32f3812597d62dc28925aa826307c48ce307aa8557faa07df` |
| Self-play fraction (`--p-sp`) | `0.3` | `trial_003/rsrun/run.json` |
| Potential shaping (`--beta`) | `0.5` | `trial_003/rsrun/run.json` |
| Lift alpha (`--lift-alpha`) | `0.1` | `trial_003/rsrun/run.json` |
| PFSP warm-up (`--warmup`) | `50` | `trial_003/rsrun/run.json` |
| PFSP snapshot interval (`--snap-every`) | `20` | `trial_003/rsrun/run.json` |
| Discount (`--gamma`) | `0.995` | `trial_003/rsrun/run.json` |
| Parallel envs (`--envs`) | `32` | `trial_003/rsrun/run.json` |
| Rollout steps (`--steps`) | `512` (16,384 steps per update) | `trial_003/rsrun/run.json` |
| TBPTT chunk (`--chunk`) | `32` | `trial_003/rsrun/run.json` |
| Gradient accumulation (`--accum`) | `4` (4 optimizer steps per epoch) | `trial_003/rsrun/run.json` |
| PPO epochs (`--epochs`) | `4` (16 optimizer steps per update) | `trial_003/rsrun/run.json` |
| Optimizer (`--opt`) | `adamw` (`betas=(0.9, 0.999)`, `eps=1e-5`, `weight_decay=0.0`) | `iig/tune/optim.py` |
| Worker threading | `--procs 2 --threads 1 --mp-start fork` (3 threads/run) | `trial_003/rsrun/run.json` |
| Evaluation matchup | `PPO` (seat 0, deterministic argmax) vs `FairValue + Bayesian + MarketMaker` | `scripts/pilot_eval.py`, `trial_003/eval.json` |
| Evaluation games | `4000` paired deals per checkpoint | `trial_003/eval.json` |

Base trial 3 hyperparameters held fixed whenever not varied:
`ent = 0.007250354`, `lam = 0.9895201`, `vf = 1.016596`, `max_grad_norm = 0.9221907`, `lr = 0.0001086885`, `clip = 0.02812486`.

## Training length control

In E1 `none-protein-adamw`, shorter 500-update runs (8.192M steps) averaged $15.71 per game (max $18.44), compared with $13.97 at 1000 updates (16.384M steps) and $9.91 at 2000 updates (32.768M steps). To eliminate the training-length confound completely:

- Parts A and C fix training length at 500 updates (8.192M steps), matching trial 3.
- Part B trains every retested config for 1000 updates (16.384M steps) and saves both the 500-update checkpoint (`ckpt_u500.pt`) and the 1000-update checkpoint (`final.pt`). Primary Part B scoring compares all 12 configs at equal 500 updates. Secondary scoring repeats the comparison at equal 1000 updates.
- Part D equalises training length at 500 updates (8.192M steps) for every trial in both PROTEIN and Random, with 12 trials per sweep (batch size 2, 98.304M steps per sweep). Both per-trial length and total step budget are matched identically across tuners.

## Fresh seeds and reserved deal blocks

Deal block `2200000` to `2299999` is reserved exclusively for T-7607 in `docs/TEST_BLOCKS.md` and verified at launch via `scripts/deal_blocks.py`.

| Usage | Game offset | Deals (inclusive) | Count |
|---|---|---|---|
| Parts A, B, C confirm evaluation | `2200000` | `2200000..2203999` | 4,000 |
| Part D tuner internal evaluation | `2210000` | `2210000..2213999` | 4,000 |
| Part D winner held-out confirmation | `2220000` | `2220000..2223999` | 4,000 |

All training and tuner seeds are fresh and unused in any prior Figgie study:

- Part A primary curve (`lr = 1.086885e-4`): training seeds `760701, 760702, 760703, 760704, 760705` (5 seeds).
- Part A off-center heatmap rows (`lr = 3.5e-5` and `lr = 3.5e-4`): training seeds `760701, 760702, 760703` (3 seeds).
- Part B retest: training seeds `760711, 760712, 760713` (3 seeds).
- Part C mechanism: training seeds `760701, 760702, 760703` (3 seeds, paired with Part A's `mom_on` runs at `lr = 1.086885e-4` and `clip in {0.00625, 0.025, 0.2}`).
- Part D tuner replication: 4 tuner seeds `76071, 76072, 76073, 76074` paired 1-to-1 with 4 training seeds `760721, 760722, 760723, 760724` for both PROTEIN and Random.

## Variance and power justification

Two existing Figgie datasets provide between-seed variance estimates for `arch=none` against `FV + Bayes + MM`:

1. `dba4179f` (`none_s1..s3`, 3 seeds, 3,000 games each): scores $14.45, $13.13, $10.22 per game, total sample SD $2.16 per game, per-game SD $65.83. Subtracting 3,000-game eval variance ($1.20^2$) gives an implied true between-seed SD of $\sigma_{\text{seed}} \approx \$1.80$ per game.
2. `t5894/confirm_optA` (8 seeds on `T_clean`, 1,000 games): total SD $2.16 (h=128) and $1.85 (h=512) with eval SE $1.70, giving $\sigma_{\text{seed}} \approx \$1.33$ per game.

At 4,000 games per eval, $\text{SE}_{\text{eval}} = 65.83 / \sqrt{4000} = \$1.04$ per game. Combining with $\sigma_{\text{seed}} = \$1.80$ gives a conservative single-run SD of $\sigma_{\text{total}} = \sqrt{1.80^2 + 1.04^2} = \$2.08$ per game (we plan with $\$2.20$). With paired deals across arms on each seed, a two-arm within-seed difference has $\sigma_{\text{diff}} \le \$3.00$ per game.

- In Part A, the primary contrast pools low clip (`0.00625, 0.0125, 0.025`) against standard clip (`0.2, 0.4`) across 5 seeds, giving $\text{SE} \approx \$0.95$ per game and 80% power to detect a $\$2.7$ per game effect at $\alpha = 0.05$. The single-point contrast `clip=0.025` vs `clip=0.2` across 5 seeds has $\text{SE} \approx \$1.34$ per game (80% power for $\$3.8$ per game).
- In Part B, comparing the mean of 4 PROTEIN top configs against 4 Random top configs across 3 seeds (12 runs per tuner) has $\text{SE} \approx \$1.0$ per game (80% power for $\$2.8$ per game).
- In Part C, post-update policy movement (KL and max ratio change) is measured across 500 updates per run with near-zero measurement noise, giving $>99\%$ power to detect a $>2\times$ reduction in overshoot with 3 seeds. Profit contrasts across 3 seeds have $\text{SE} \approx \$1.73$ per game.
- In Part D, 4 independent sweeps per tuner test whether PROTEIN's low-clip landing is reproducible (e.g. 4/4 vs 0/4 gives exact Fisher $p = 0.029$) and estimate the distribution of winning clip coefficients.

## Part A: Clip response curve and clip by learning-rate heatmap

### Design

Vary `clip` across 7 geometrically spaced values `{0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2, 0.4}` and `lr` across 3 values `{3.5e-5, 1.086885e-4, 3.5e-4}` around trial 3's winning settings, all for 500 updates. Primary row (`lr = 1.086885e-4`): 5 seeds (35 runs). Off-center rows (`lr = 3.5e-5` and `3.5e-4`): 3 seeds (42 runs). Total: 77 runs.

### Primary contrast and decision rule

The unit of analysis is the seed. For each seed $s \in \{760701..760705\}$ on the primary row (`lr = 1.086885e-4`), define the paired low-vs-standard clip advantage:

$$\Delta_A(s) = \frac{1}{3}\sum_{c \in \{0.00625, 0.0125, 0.025\}} R(c, s) - \frac{1}{2}\sum_{c \in \{0.2, 0.4\}} R(c, s)$$

Compute the mean $\bar{\Delta}_A$, a two-sided paired $t$-interval ($df = 4$), and a two-sided paired $t$-test $p_A$. Set the practical equivalence margin at $\delta_A = \$1.50$ per game.

- Discovery (low-clip advantage confirmed): Holm-adjusted $p_A < 0.05$ and $\bar{\Delta}_A > 0$ with the lower bound of the 95% CI above $0$.
- Artefact (no low-clip advantage): the entire 95% CI for $\bar{\Delta}_A$ lies below $+\delta_A$ (either $\bar{\Delta}_A$ is equivalent to zero within $[-\delta_A, +\delta_A]$, or standard clip beats low clip with upper 95% CI bound $< 0$).
- Unresolved: the 95% CI straddles both $0$ and $+\delta_A$, or $p_A \ge 0.05$ while the upper 95% CI bound exceeds $+\delta_A$.

Secondary outputs: full 7-point response curve with 95% CIs, pairwise `clip=0.025` vs `clip=0.2` contrast, and the $7 \times 3$ clip by learning-rate heatmap to test whether low clip acts as an effective step-size substitute (diagonal ridge in clip $\times$ lr).

## Part B: Retest and regression to the mean

### Design

Retest 12 E1 configs on 3 fresh seeds (`760711..760713`) and 4,000 fresh deals (`2200000..2203999`), running 1000 updates with a saved 500-update checkpoint (`ckpt_u500.pt`) and a 1000-update checkpoint (`final.pt`). Total: 36 runs (72 evaluated checkpoints).

| Group | E1 id | E1 score | E1 steps | clip | lr | ent | lam | vf | max_grad_norm |
|---|---|---|---|---|---|---|---|---|---|
| PROTEIN top 1 | 3 | 18.44 | 8.2M | 0.02812486 | 1.086885e-4 | 0.007250354 | 0.9895201 | 1.016596 | 0.9221907 |
| PROTEIN top 2 | 13 | 17.84 | 16.4M | 0.025 | 3.125e-5 | 0.002792044 | 0.9822037 | 0.2028294 | 0.8665472 |
| PROTEIN top 3 | 6 | 17.73 | 8.2M | 0.025 | 1.059827e-4 | 0.007077816 | 0.99375 | 0.6414418 | 1.938144 |
| PROTEIN top 4 | 18 | 17.66 | 8.2M | 0.025 | 3.125e-5 | 0.001367591 | 0.9936486 | 0.09715413 | 0.5757302 |
| PROTEIN mid 1 | 20 | 16.28 | 32.8M | 0.025 | 6.107956e-5 | 0.002125204 | 0.99375 | 0.3323016 | 2.101851 |
| PROTEIN mid 2 | 9 | 15.82 | 8.2M | 0.025 | 4.60082e-5 | 0.02566174 | 0.9803766 | 0.5013835 | 3.202489 |
| Random top 1 | 41 | 16.90 | 16.4M | 0.8 | 3.125e-5 | 0.01 | 0.9875 | 0.125 | 0.125 |
| Random top 2 | 27 | 16.48 | 16.4M | 0.1 | 1.25e-4 | 0.01 | 0.95 | 0.125 | 2.0 |
| Random top 3 | 6 | 15.92 | 16.4M | 0.2 | 3.125e-5 | 0.005 | 0.975 | 0.25 | 0.0625 |
| Random top 4 | 23 | 15.06 | 16.4M | 0.2 | 5.0e-4 | 0.00125 | 0.9 | 2.0 | 4.0 |
| Random mid 1 | 14 | 8.27 | 16.4M | 0.2 | 1.0e-3 | 0.02 | 0.975 | 2.0 | 0.25 |
| Random mid 2 | 32 | 8.11 | 16.4M | 0.2 | 1.25e-4 | 0.0025 | 0.6 | 0.25 | 4.0 |

### Primary contrast and decision rule

At equal 500 updates (primary), compute the seed-paired difference between the mean of the 4 PROTEIN top configs and the mean of the 4 Random top configs:

$$\Delta_B(s) = \bar{R}_{\text{PROTEIN top 4}}(s) - \bar{R}_{\text{Random top 4}}(s)$$

Report the mean $\bar{\Delta}_B$, paired 95% $t$-interval ($df = 2$), two-sided $p_B$, and the shrinkage (sweep minus retest) of both top-4 groups against their mid-2 controls. Repeat at equal 1000 updates as a secondary check. Equivalence margin $\delta_B = \$1.50$ per game.

- PROTEIN top configs hold a real advantage: Holm-adjusted $p_B < 0.05$ and lower 95% CI bound for $\bar{\Delta}_B > 0$.
- Winner's curse or length artefact: the entire 95% CI for $\bar{\Delta}_B$ lies below $+\delta_B$, or PROTEIN top-4 shrinkage exceeds mid-2 shrinkage by more than the original E1 gap.
- Unresolved: the 95% CI for $\bar{\Delta}_B$ straddles $0$ and $+\delta_B$.

## Part C: Momentum mechanism test

### First-principles step-size control

For a gradient stream $g_t = \mu + \epsilon_t$ with mean $\mu$ and variance $\sigma^2$, Adam's first moment $m_t = (1-\beta_1)\sum_{k \ge 0}\beta_1^k g_{t-k}$ preserves the mean $\mathbb{E}[m_t] = \mu$ (same asymptotic drift per step as $\beta_1 = 0$) while reducing single-step variance by $(1-\beta_1)/(1+\beta_1)$. At $\beta_1 = 0.9$, single-step RMS in the noise-dominated regime is smaller by $\sqrt{0.1/1.9} = 0.229416$, while multi-step random-walk diffusion over $T \gg 10$ steps is unchanged. Inside a single PPO update (16 optimizer steps on correlated rollout data), once samples clip ($|r_t - 1| > \epsilon$), the clipped policy gradient vanishes. With $\beta_1 = 0$, the update stops immediately on clipped samples. With $\beta_1 = 0.9$, the momentum buffer continues moving the policy even when gradients are clipped to zero.

To control fairly for the step-size change when turning momentum off, we bracket $\beta_1 = 0.9$ at $\eta = 1.086885 \times 10^{-4}$ with two $\beta_1 = 0.0$ arms:

1. `mom_on`: $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 1.086885 \times 10^{-4}$ (paired with Part A seeds `760701..760703`).
2. `mom_off_same_lr`: $\beta_1 = 0.0, \beta_2 = 0.999, \eta = 1.086885 \times 10^{-4}$ (matched asymptotic drift and multi-step diffusion).
3. `mom_off_rms_matched`: $\beta_1 = 0.0, \beta_2 = 0.999, \eta_{\text{rms}} = 0.229416\,\eta = 2.4935 \times 10^{-5}$ (matched single-step noise RMS).

### Design and logged diagnostics

Run the $3 \times 3$ factorial over `clip in {0.00625, 0.025, 0.2}` and the 3 optimizer arms across 3 seeds (`760701..760703`) for 500 updates. New runs: 18 (the 9 `mom_on` runs are shared with Part A, which logs the exact same post-update metrics).

After every PPO update (after all 4 epochs finish), run one no-grad forward pass over the rollout batch and log:

- `post_kl`: exact categorical $\mathrm{KL}(\pi_{\text{old}} \| \pi_{\text{new}})$ averaged over all $32 \times 512$ rollout steps.
- `post_max_ratio_dev`: $\max_{t,b} |r^{\text{post}}_{t,b} - 1|$ where $r^{\text{post}} = \exp(\log \pi_{\text{new}}(a|s) - \log \pi_{\text{old}}(a|s))$.
- `post_p99_ratio_dev`: 99th percentile of $|r^{\text{post}}_{t,b} - 1|$.
- `post_mean_ratio_dev`: mean of $|r^{\text{post}}_{t,b} - 1|$.
- `post_overshoot_frac`: fraction of rollout steps with $|r^{\text{post}}_{t,b} - 1| > \epsilon$.
- `clipfrac`: existing per-minibatch clip fraction averaged over the 4 epochs.

### Primary contrast and decision rule

At `clip = 0.00625` and `clip = 0.025`, compute the per-seed mean over updates 51 to 500 (post-warmup) of `post_kl` and `post_p99_ratio_dev / clip` (the overshoot ratio). Primary test $p_C$: paired $t$-test of $\log(\text{post\_kl}_{\text{mom\_on}} / \text{post\_kl}_{\text{mom\_off\_rms}})$ and $\log(\text{post\_kl}_{\text{mom\_on}} / \text{post\_kl}_{\text{mom\_off\_same\_lr}})$ at low clip (`0.00625` and `0.025`), using the max of the two $p$-values (intersection-union test against both step-size controls).

- Momentum-bypass mechanism confirmed: Holm-adjusted $p_C < 0.05$ with `mom_on` producing strictly larger post-update KL than BOTH `mom_off_rms_matched` and `mom_off_same_lr` at low clip (and `post_p99_ratio_dev > 2 * clip` under `mom_on`).
- Mechanism refuted: `mom_on` post-update KL is less than or within 20% of both `mom_off` controls at low clip.
- Unresolved: `mom_on` exceeds `mom_off_rms_matched` but not `mom_off_same_lr` (indicating pure effective-step-size confounding), or the 95% CI crosses the 1.2x threshold.

Secondary output: 4,000-game confirm profit for all 9 cells of the clip $\times$ momentum grid, testing whether turning momentum off alters any low-clip profit effect.

## Part D: PROTEIN tuner-seed replication versus Random

### Design

Run 4 independent PROTEIN sweeps (`tuner_seed in {76071, 76072, 76073, 76074}`) against 4 independent Random sweeps (`tuner_seed in {76071, 76072, 76073, 76074}`), paired with distinct training seeds `760721..760724`, on the exact E1 `ppo_core_space` (`iig/tune/config.yaml`, clip range `[0.025, 1.6]`). Every trial runs for an equalised 500 updates (8.192M steps), 12 trials per sweep (`batch = 2`, 4 initial uniform draws + 4 GP-UCB rounds of 2 for PROTEIN), total 98.304M steps per sweep. Total: 96 runs.

Before launch, a unit test asserts that the 4 initial uniform draws (`n_init = 4`) of PROTEIN are pairwise distinct across all 4 tuner seeds (eliminating E1's shared trial 3). During each sweep, trials are scored on deals `2210000..2213999`. After each sweep finishes, the winning config (1 per sweep, 8 total) is evaluated on the separate held-out block `2220000..2223999`.

### Primary contrast and decision rule

Define a low-clip landing as a sweep winner with `clip <= 0.05` (the bottom octave of the `[0.025, 1.6]` search space, prior uniform probability $1/6 = 0.167$).

Primary test $p_D$: exact two-sided Mann-Whitney U test comparing the 4 winning $\log_2(\text{clip})$ values of PROTEIN against the 4 winning $\log_2(\text{clip})$ values of Random, accompanied by the exact low-clip landing counts ($k_{\text{PROTEIN}}/4$ vs $k_{\text{Random}}/4$) and Clopper-Pearson 95% CIs, plus held-out winner profit difference (PROTEIN minus Random, paired by training seed).

- Reproducible PROTEIN low-clip pull: Holm-adjusted $p_D < 0.05$ with PROTEIN median winning clip $\le 0.05$ and at least 3 of 4 PROTEIN sweeps landing at `clip <= 0.05`.
- Shared-seed artefact: at most 1 of 4 PROTEIN sweeps lands at `clip <= 0.05` and PROTEIN median winning clip $> 0.10$.
- Unresolved: intermediate counts (e.g. 2/4) or $p_D \ge 0.05$ with median winning clip $\le 0.10$.

## Multiplicity control

The four part-level primary tests ($p_A, p_B, p_C, p_D$) form one confirmatory family adjusted by Holm-Bonferroni at family-wise $\alpha = 0.05$. All secondary contrasts (heatmap interaction, pairwise clip contrasts, 1000-update Part B check, Part C profit contrasts, Part D held-out profit) are reported with 95% CIs and labelled secondary or exploratory.

## Compute budget and execution blocks

All runs execute CPU-only on `tsinghua-gpu` via Compute (2 concurrent runs, 3 threads per run = 6 threads total, $\le 8$ thread cap, $\sim 2.5$ GB RAM, $0 cash).

| Block | Runs | Updates/run | Est. wall time (2 concurrent) | Est. core-hours |
|---|---|---|---|---|
| Smoke | 2 | 2 (4 envs x 64 steps) | 2 min | 0.1 |
| A1 (primary clip curve) | 35 | 500 | 25 h | 75 |
| A2 (heatmap off-center lrs) | 42 | 500 | 30 h | 90 |
| C (momentum off arms) | 18 | 500 | 13 h | 39 |
| B (retest 12 configs x 3 seeds) | 36 | 1000 (+500 ckpt) | 47 h | 141 |
| Subtotal Parts A to C | 131 | — | 115 h (4.8 d) | 345 |
| D (4 PROTEIN + 4 Random sweeps) | 96 | 500 | 68 h (2.8 d) | 204 |
| Grand total (A to D) | 227 | — | 183 h (7.6 d) | 549 |

Every block is resumable per run (completed runs with valid `eval.json` and `final.pt` are skipped on restart). Parts A, C, and B run and are scored before Part D launches.

## Addendum 1 (pre-launch, 2026-12-20, following CRO critique)

Sealed before any production run completes and before Part D launches.

1. Part D sample size increased from 4 vs 4 to 5 vs 5 sweeps (tuner seeds `76071..76075` paired with training seeds `760721..760725`, 120 runs total, +24 runs / +17 h wall). Under Holm-Bonferroni across 4 primary tests ($\alpha = 0.05$), rank 1 requires $p \le 0.0125$, which two-sided exact Mann-Whitney U at 4 vs 4 cannot reach (minimum $p = 2/70 = 0.0286$). At 5 vs 5, minimum two-sided $p = 2/252 = 0.00794 < 0.0125$, clearing Holm rank 1. Part D decision thresholds update symmetrically to at least 4 of 5 PROTEIN sweeps landing at `clip <= 0.05` for `reproducible_pull`, and at most 1 of 5 with median winning clip $> 0.10$ for `shared_seed_artefact`.
2. Part A retains its exact primary contrast `mean(clip <= 0.025) - mean(clip >= 0.2)` and adds a secondary descriptive peak/curvature readout (argmax clip and peak-minus-default contrast across all 7 clips) so an interior optimum at `clip = 0.05` or `0.1` is explicitly reported.


## Addendum 2 (2026-12-22, operational, before the wider pool starts and before Part D launches)

Part B has started and none of its results have been synced or scored. The operator accidentally saw 4 Part B profits (see the run record in RESULTS.md), and they played no part in this change. The reason for it is that Compute raised the core limit on `tsinghua-gpu`.

1. The 2-concurrent-runs setting under the compute plan is replaced for the remaining work. Part B may run up to 15 runs at once, and Part D may run its 10 sweeps as up to 10 processes with one sweep each, within the limit Compute sets.
2. The wider Part B pool uses a wrapper outside the repository that calls `execute_run` from commit b183569. The runner and its 2-worker guard stay unchanged. The wrapper is copied into the study record afterwards.
3. Specs, training and evaluation seeds, deal blocks, updates, `procs`, `threads`, scoring rules and the order (Part D launches only after Part B is scored) stay as sealed. Each sweep still runs its own trials in batches of 2, so its proposals see the same history as before.
4. Concurrency should not affect scores. Each run has its own seeds and folder, the environment workers are read in a fixed order, evaluation maps fixed game seeds, the tuner's cost is a fixed step count, and elapsed time is only logged. This comes from reading the code and was not tested by a repeat run.

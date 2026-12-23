# T-7607 results (final)

Scored by the sealed rules in PREREG.md (commits 734a88b and b183569, pushed before any run). Data: Blocks A1 and C (53 runs, finished 2026-12-21T10:14Z) Block A2 (42 runs, finished 2026-12-22T07:30Z), Block B (36 runs, finished 2026-12-22T19:46Z) and Block D (120 runs in 10 sweeps, finished 2026-12-23T01:58Z), all on tsinghua-gpu. The one failure, a missing package in Part D, is described in the run record.

## Part A primary contrast (Block A1, final)

The paired contrast is mean(clip 0.00625, 0.0125, 0.025) minus mean(clip 0.2, 0.4) at lr 1.086885e-4, on 5 seeds and 4,000 fresh deals (2200000 onwards).

It comes to +$5.18 per game, 95% CI [+3.97, +6.39], with p = 0.00029. The Holm-adjusted p is 0.0012. The sealed verdict is **discovery**.

| clip | 0.00625 | 0.0125 | 0.025 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|---|
| mean $/game (n=5) | 20.04 | 19.14 | 18.81 | 17.42 | 15.53 | 13.31 | 15.00 |
| 95% CI | 19.64-20.45 | 18.66-19.62 | 18.13-19.50 | 16.00-18.84 | 14.04-17.02 | 10.87-15.74 | 14.36-15.65 |

The peak sits at the lowest clip tested, below the old 0.025 floor, so the response has no interior peak.

## Part A heatmap (Block A2, secondary, final)

Cells are mean $/game. The lr 1.09e-4 row has 5 seeds and the other two have 3. The last column is the same low-minus-standard contrast as the primary, computed within each row, with an unadjusted paired 95% interval.

| lr | 0.00625 | 0.0125 | 0.025 | 0.05 | 0.1 | 0.2 | 0.4 | low minus standard |
|---|---|---|---|---|---|---|---|---|
| 3.5e-5 | 18.56 | 19.07 | 18.46 | 16.99 | 16.91 | 16.71 | 16.15 | +2.27 [+1.37, +3.16] |
| 1.09e-4 | 20.04 | 19.14 | 18.81 | 17.42 | 15.53 | 13.31 | 15.00 | +5.18 [+3.97, +6.39] |
| 3.5e-4 | 16.47 | 16.96 | 16.89 | 14.83 | 12.93 | 8.76 | 10.75 | +7.01 [-1.86, +15.89] |

Low clip has the higher mean at every learning rate, but the interval at 3.5e-4 includes zero. The difference between the lowest and highest lr rows (-4.75, 95% CI [-12.91, +3.42], n=3) is unresolved, so the data do not establish that the benefit grows with learning rate.

The following cell comparisons were chosen after seeing the scores, so they are exploratory (3 shared seeds, unadjusted). At clip 0.2, cutting lr from 1.09e-4 to 3.5e-5 gains +4.52 [+1.14, +7.90]. That cell still trails clip 0.00625 at lr 1.09e-4 by 3.44 [1.32, 5.56]. Low clip therefore looks like a partial substitute for a smaller step size, not only that. The grid has just three learning rates, so a standard clip with an untested lower or intermediate lr could close more of the gap.

The BC starting checkpoint scores $7.52 per game (95% half-width 2.25 over games, one eval) on the same deals. The low-clip runs score far above it, so they win by learning and not by staying near the starting policy. This eval is exploratory and was added after Part A's primary result.

## Training profit points the other way (exploratory)

This check was added after seeing the training curves. Averaged over the last 100 updates of the 35 primary-row runs, training profit is lower at low clip. The same low-minus-standard contrast as the primary gives -5.20, 95% CI [-6.98, -3.42], n=5.

| clip | 0.00625 | 0.0125 | 0.025 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|---|
| training profit, last 100 updates | 47.34 | 48.01 | 50.15 | 51.67 | 53.40 | 54.33 | 53.07 |
| test-table profit | 20.04 | 19.14 | 18.81 | 17.42 | 15.53 | 13.31 | 15.00 |

The two measures differ in three ways. Training seats are filled from the scripted baselines and, 30% of the time after warm-up, from the run's own past snapshots. The snapshots differ between runs, so each run faces its own opponents. Training play samples actions, and the test plays the most likely action. The data here cannot say which of these causes the reversal. It does mean the Part A discovery is about the fixed test table (FairValue, Bayesian and MarketMaker) under most-likely-action play, and is not shown for other opponents.

## Part B retest (Block B, final)

At the primary length of 500 updates, the four top PROTEIN configs average $17.98 per game on fresh seeds and deals, and the four top random configs average $12.52. The seed-paired difference is +5.46, 95% CI [+3.60, +7.32], n=3, p=0.0062, Holm p 0.019. That Holm value cannot change with Part D, whose smallest possible p is 0.0079.

The sealed rules conflict here. The discovery clause is met. The artefact clause is also met, because PROTEIN's top-4 shrinkage (-0.06) exceeds its mid-2 shrinkage (-2.33) by 2.27, which is more than the original E1 gap of 1.83 between the two tuners' top fours. The prereg text does not say which clause wins. The scorer committed before any run (b183569) checks discovery first, so the scored verdict is **discovery**, and it should be read with the conflict and the checks below.

| config | clip | E1 score | retest at 500 [95% CI] | retest at 1000 [95% CI] |
|---|---|---|---|---|
| PROTEIN top 1 (t3) | 0.028 | 18.44 | 18.27 [17.41, 19.13] | 16.56 [12.96, 20.17] |
| PROTEIN top 2 (t13) | 0.025 | 17.84 | 14.96 [13.30, 16.63] | 18.70 [16.44, 20.96] |
| PROTEIN top 3 (t6) | 0.025 | 17.73 | 19.26 [17.70, 20.83] | 17.08 [15.21, 18.96] |
| PROTEIN top 4 (t18) | 0.025 | 17.66 | 19.42 [18.92, 19.92] | 19.70 [19.55, 19.86] |
| PROTEIN mid 1 (t20) | 0.025 | 16.28 | 19.69 [18.48, 20.89] | 18.71 [16.57, 20.85] |
| PROTEIN mid 2 (t9) | 0.025 | 15.82 | 17.08 [15.92, 18.24] | 16.04 [12.44, 19.64] |
| Random top 1 (t41) | 0.8 | 16.90 | 16.85 [14.83, 18.87] | 18.01 [17.11, 18.91] |
| Random top 2 (t27) | 0.1 | 16.48 | 3.31 [-15.66, 22.28] | 14.57 [12.40, 16.74] |
| Random top 3 (t6) | 0.2 | 15.92 | 14.82 [10.79, 18.85] | 18.24 [16.66, 19.81] |
| Random top 4 (t23) | 0.2 | 15.06 | 15.10 [12.56, 17.63] | 13.81 [7.40, 20.22] |
| Random mid 1 (t14) | 0.2 | 8.27 | 2.06 [-13.03, 17.15] | 6.88 [-13.17, 26.93] |
| Random mid 2 (t32) | 0.2 | 8.11 | 7.58 [1.12, 14.05] | 8.86 [5.69, 12.04] |

The preregistered secondary check at 1000 updates gives +1.86 [-0.09, +3.81], p=0.055, so the advantage is not established at the longer length. All four random top configs were trained for 1000 updates in E1, while three of the four PROTEIN top configs were trained for 500. The primary length therefore suits PROTEIN's configs better.

The following checks were chosen after seeing the scores, so they are exploratory and unadjusted.

- The size of the 500-update gap depends heavily on random top 2, which scored 6.33, -5.37 and 8.98 on the three seeds. Without it the gap is +2.39 [-1.15, +5.93].
- Random's top four gain +3.64 [+0.25, +7.03] from 500 to 1000 updates. PROTEIN's top four gain +0.03 [-0.35, +0.42].
- With each config scored at the retest length closest to its E1 length, the gap is +2.76 [+0.27, +5.24].
- PROTEIN's top four do not beat its own mid two: -0.41 [-1.51, +0.70] at 500 updates and +0.64 [-0.88, +2.16] at 1000. All six share a clip near 0.025, so PROTEIN's ranking within that region did not repeat.

Together these support the low-clip region PROTEIN found, mostly as faster learning at 500 updates, and give no support for its winner over its other low-clip trials. Part B compares whole configs that differ in more than clip, so only Part A isolates clip.

## Part C momentum (Block C plus 9 shared A1 runs, final)

The intersection-union test compares log KL ratios at clip 0.00625 and 0.025:

- Momentum on against momentum off at the same lr gives -0.18, 95% CI [-0.26, -0.11]. Momentum on moves the policy about 17% less, not more.
- Momentum on against the RMS-matched arm gives +1.81, 95% CI [+1.67, +1.94].

The sealed verdict is **unresolved**, because the IUT needs both ratios above 0.

| arm | clip | $/game | post-update KL | p99 ratio dev / clip |
|---|---|---|---|---|
| mom_on | 0.00625 | 20.15 | 4.1e-4 | 15.8 |
| mom_off_same_lr | 0.00625 | 20.19 | 5.6e-4 | 18.3 |
| mom_off_rms_matched | 0.00625 | 16.43 | 4.3e-5 | 4.9 |
| mom_on | 0.025 | 18.93 | 6.6e-4 | 4.6 |
| mom_off_same_lr | 0.025 | 18.84 | 7.3e-4 | 5.0 |
| mom_off_rms_matched | 0.025 | 17.61 | 1.3e-4 | 1.9 |
| mom_on | 0.2 | 12.19 | 1.6e-3 | 0.8 |
| mom_off_same_lr | 0.2 | 15.52 | 3.0e-3 | 1.1 |
| mom_off_rms_matched | 0.2 | 15.69 | 2.6e-4 | 0.3 |

The following reading is exploratory and not sealed. At low clip the policy moves 16 to 18 times past the clip boundary per update, with or without momentum. Turning momentum off at the same lr leaves profit unchanged (20.19 against 20.15). So Adam momentum is not what lets low clip work in Figgie. The overshoot comes from the 16 optimiser steps per update. Low clip still cuts post-update KL by about 4 times compared with clip 0.2.

## Part D tuner replication (final)

Five PROTEIN and five random sweeps, 12 trials each at 500 updates, with tuner seeds 76071 to 76075. The sealed verdict is **unresolved**.

Clip at or below 0.05 won in 2 of 5 PROTEIN sweeps [5%, 85%] and 2 of 5 random sweeps [5%, 85%] (Clopper-Pearson 95% intervals). Median winning clip is 0.3409 for PROTEIN and 0.1000 for random. The exact Mann-Whitney test on winning clip gives p = 0.8333, or 0.833 after the Holm correction.

Secondary, unadjusted: held-out winner profit, PROTEIN minus random, is -0.89 [-3.67, 1.88] per game, paired by training seed (n=5).

| Tuner | Tuner seed | Winning clip | Winning lr | Sweep score | Held-out profit |
|---|---|---|---|---|---|
| PROTEIN | 76071 | 0.3409 | 3.13e-05 | 10.48 | 9.55 |
| PROTEIN | 76072 | 0.0431 | 1.18e-04 | 16.29 | 16.71 |
| PROTEIN | 76073 | 1.2188 | 5.45e-05 | 16.47 | 16.39 |
| PROTEIN | 76074 | 0.0250 | 3.13e-05 | 16.58 | 16.60 |
| PROTEIN | 76075 | 1.0931 | 1.16e-04 | 14.61 | 15.11 |
| Random | 76071 | 1.6000 | 6.25e-05 | 13.78 | 13.63 |
| Random | 76072 | 0.8000 | 6.25e-05 | 15.24 | 14.98 |
| Random | 76073 | 0.0250 | 1.25e-04 | 17.72 | 18.37 |
| Random | 76074 | 0.0250 | 1.25e-04 | 15.48 | 16.22 |
| Random | 76075 | 0.1000 | 5.00e-04 | 14.42 | 15.63 |

Random search had a higher chance of trying low clip. It draws clip from seven fixed values, two of which are at or below 0.05, while low clip is one sixth of the continuous range PROTEIN draws from. The prereg quotes only the one sixth. This biases the comparison against finding a pull.

The following counts were chosen after seeing the scores, so they are exploratory. Low clip made up 9 of PROTEIN's 60 trials and 15 of random's 60. After the first four trials of each sweep, which PROTEIN also draws at random, the counts are 6 of 40 and 10 of 40. Five of PROTEIN's six come from one sweep (76074). Nothing here points to a pull toward low clip, but five sweeps per tuner cannot rule one out.

## Final Holm correction

| Part | raw p | Holm p | verdict |
|---|---|---|---|
| A | 0.00029 | 0.0012 | discovery |
| B | 0.00622 | 0.0187 | discovery |
| C | 0.00948 | 0.0190 | unresolved |
| D | 0.83333 | 0.8333 | unresolved |

Figures: figs/fig1_partA_clip_curve_heatmap.png, figs/fig2_partB_sweep_vs_retest.png, figs/fig3_partC_momentum_mechanism.png and figs/fig4_partD_tuner_replication.png. All scores are in scores.json.

## Run record

On 2026-12-22 at 13:44Z the operator running Part B (Vera) printed the runner log during a progress check and saw the final profit of the first 4 finished Part B runs (protein_top1_t3 seeds 760711, 760712 and 760713, and protein_top2_t13 seed 760711). The prereg allows no interim looks. The values were not passed to the study author or anyone else, and nothing was changed because of them. The remaining Part B runs, seeds and scoring rules stay as sealed. Later progress checks only count files and START/END lines.

Part D keeps its sealed order: it launches after Part B is scored. Compute offered room to run it early, and that was declined so that no prereg deviation is needed. If the 10 sweeps are split over several processes, that changes only wall time, because each sweep has its own tuner, seeds and output folder, and the tuner's cost input is a fixed step count and not measured time.

Part B finished at about 19:46Z on 2026-12-22 with 36 of 36 runs complete. Two runs that had just started were set aside and retrained from scratch when the pool was widened to 15. The runs were paused several times for server load, which affects logged wall times only. The pool wrapper is kept as b_wide_wrapper.py. It is a record, and it also imports a process-listing helper that exists only on the server.

Part D launched at 19:48Z on 2026-12-22 as 10 processes. At about 21:51Z all 5 PROTEIN sweeps stopped because the server's Python environment lacked scikit-learn, which the tuner first needs at trial 5. Each had 4 of 12 trials recorded, all of them the initial uniform draws. The 5 random sweeps kept running. The study author, who had seen no Part D result, chose to resume the 5 sweeps with the same commit, seeds and command, and with scikit-learn 1.9.1 in a separate folder. The E1 record does not state its scikit-learn version. 1.9.1 was the newest stable release when E1 ran, so the match is inferred. Before the restart the operator is to confirm that the replayed tuner proposes the same first 4 settings as the recorded ones.

Correction to the version above, made before the restart: scikit-learn 1.9.1 needs Python 3.11 or newer and the study environment is Python 3.10.12, so the sweeps resume with 1.7.2. The operator reports that 1.7.2 and 1.9.1 proposed identical settings in 20 synthetic sweeps of 12 trials run through the study's own tuner, with the same numpy (2.2.6) and scipy (1.15.3). The operator also reports that the replayed ids, exponents and settings match the recorded rows for trials 0 to 3 in all 5 sweeps, and that numpy, torch and scipy still load from the shared environment.

The 5 sweeps restarted at 21:58:14Z and all 10 sweeps ended with exit code 0 at 01:58:16Z on 2026-12-23. The operator reports that all 536 synced files match the server by SHA-256. The scikit-learn comparison is kept in sklearn_check/, where the two synthetic outputs are byte-identical. No Part D score was seen by the study author before all 10 sweeps had ended.

After Part D was scored, only the plotting code for figure 4 changed, to separate tied points and fix a label overlap. scores.json was byte-identical before and after. An independent recalculation from the raw files gave the same winners, held-out profits, interval and p value. The p value counts 210 of the 252 possible splits, with ties at the 0.025 floor given average ranks.

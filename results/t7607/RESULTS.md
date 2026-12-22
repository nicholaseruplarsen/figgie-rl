# T-7607 results (in progress)

Scored by the sealed rules in PREREG.md (commits 734a88b and b183569, pushed before any run). Data: Blocks A1 and C (53 runs, finished 2026-12-21T10:14Z) and Block A2 (42 runs, finished 2026-12-22T07:30Z) on tsinghua-gpu, 0 failures.

## Part A primary contrast (Block A1, final)

The paired contrast is mean(clip 0.00625, 0.0125, 0.025) minus mean(clip 0.2, 0.4) at lr 1.086885e-4, on 5 seeds and 4,000 fresh deals (2200000 onwards).

It comes to +$5.18 per game, 95% CI [+3.97, +6.39], with p = 0.00029. The provisional Holm-adjusted p is 0.0012 (multiplied by 4, the most conservative case). The sealed verdict is **discovery**.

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

## Pending

- Part B retest.
- Part D tuner replication.
- The final Holm correction across all 4 parts.

Figures: figs/fig1_partA_clip_curve_heatmap.png and figs/fig3_partC_momentum_mechanism.png.

## Run record

On 2026-12-22 at 13:44Z the operator running Part B (Vera) printed the runner log during a progress check and saw the final profit of the first 4 finished Part B runs (protein_top1_t3 seeds 760711, 760712 and 760713, and protein_top2_t13 seed 760711). The prereg allows no interim looks. The values were not passed to the study author or anyone else, and nothing was changed because of them. The remaining Part B runs, seeds and scoring rules stay as sealed. Later progress checks only count files and START/END lines.

Part D keeps its sealed order: it launches after Part B is scored. Compute offered room to run it early, and that was declined so that no prereg deviation is needed. If the 10 sweeps are split over several processes, that changes only wall time, because each sweep has its own tuner, seeds and output folder, and the tuner's cost input is a fixed step count and not measured time.

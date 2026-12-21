# T-7607 results (in progress)

Scored by the sealed rules in PREREG.md (commits 734a88b and b183569, pushed before any run). Data: Blocks A1 and C on tsinghua-gpu, 53 runs, 0 failures, finished 2026-12-21T10:14Z.

## Part A primary contrast (Block A1, final)

The paired contrast is mean(clip 0.00625, 0.0125, 0.025) minus mean(clip 0.2, 0.4) at lr 1.086885e-4, on 5 seeds and 4,000 fresh deals (2200000 onwards).

It comes to +$5.18 per game, 95% CI [+3.97, +6.39], with p = 0.00029. The provisional Holm-adjusted p is 0.0012 (multiplied by 4, the most conservative case). The sealed verdict is **discovery**.

| clip | 0.00625 | 0.0125 | 0.025 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|---|
| mean $/game (n=5) | 20.04 | 19.14 | 18.81 | 17.42 | 15.53 | 13.31 | 15.00 |
| 95% CI | 19.64-20.45 | 18.66-19.62 | 18.13-19.50 | 16.00-18.84 | 14.04-17.02 | 10.87-15.74 | 14.36-15.65 |

The peak sits at the lowest clip tested, below the old 0.025 floor, so the response has no interior peak. The heatmap rows for lr 3.5e-5 and 3.5e-4 wait on Block A2. That row will test whether low clip only acts as a step-size cut.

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

- Block A2 (heatmap rows).
- Part B retest.
- Part D tuner replication.
- An exploratory BC-init eval on the same deals.
- The final Holm correction across all 4 parts.

Figures: figs/fig1_partA_clip_curve_heatmap.png (heatmap partial) and figs/fig3_partC_momentum_mechanism.png.

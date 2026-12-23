# What did the pool belief earn?

On 22 December 2026 we scored once, after all 32 replacement runs and all evaluations arrived. The 24 void runs are excluded. Values are dollars per game with 90% intervals. The saved A/B tables apply the classification fixed at 8d9e689 to the scorer's status field. Estimates and prediction checks are unchanged.

## FairValue (C1, gate passed)

Giving the fixed trader the pool belief instead of its hand prior earned **+2.27 [1.96, 2.57]**. The slot PPO gain over its baseline exceeded that gain by **4.35 [2.92, 5.78]**. The whole slot and m2 agents beat belief-equipped FairValue by 20.85 and 28.56. Those comparisons include everything else PPO learned. All four predictions landed inside their intervals.

## Opponent randomisation (exploratory)

On held-out opponents, randomising training opponents reduced profit by 3.53 [1.35, 5.71] for base_cc and 2.31 [1.52, 3.10] for slot_dr. The first estimate missed its prediction. Four base_cc seeds mix hosts. Restricting to the four same-host seeds gives −1.75 [−5.24, 1.75], leaving attribution uncertain. With both trained under randomisation, slot_dr beat base_cc by 3.18 [1.54, 4.83].

## Training longer (exploratory)

From update 1,000 to 2,000 the oracle gained 26.82 [19.06, 34.57]. The change in the slot advantage over base_cc was +3.91 [−0.84, 8.65] against a ±2.50 margin. For m2 it was +1.71 [−1.14, 4.56] against ±4.50. Both remain unresolved across four seeds, including when compared with separate older runs.

[All contrasts, 90% and 95% intervals, host sensitivity and development results](score.json) · [FairValue estimates and controls](c1_score.json) · [Exposure and design](PREREG.md)

# T-7799: training against diverse opponents did not show a gain on Unseen

The study was scored once on 2026-12-24 with `scripts/fcp_score.py` over the 48 files in `evals/`. `PREREG.md` has the
design and deviations. `score.json` has every number. The table shows profit per game against matched-pool training: the
mean paired difference over 8 seeds with a 95% t interval.

The `fcp` pool mixes randomised heuristic bots with the learner's own past snapshots.

| Arm | Matched | Legacy | Unseen (primary) |
|---|---|---|---|
| Valuation Slots | -3.43 [-5.82, -1.04] | +4.88 [+2.12, +7.64] | -2.02 [-4.13, +0.08] |
| Belief Hypernetwork | -4.32 [-7.78, -0.85] | +7.21 [+4.78, +9.64] | +1.12 [-1.13, +3.37] |

Two secondary results are exploratory, because there are many secondary contrasts:

- Diverse bots without self-history lowered the Unseen profit of Valuation Slots by 2.84 [1.76, 3.93].
- Under `fcp`, the Belief Hypernetwork beat Valuation Slots on Unseen by 2.00 [0.74, 3.27].

The Valuation Slots runs for `dr` and `fcp` come from T-7585. The `matched` runs come from the unseen-adaptation study.
The new Belief Hypernetwork runs trained on other hosts, so their contrasts against `matched` include any host effect.

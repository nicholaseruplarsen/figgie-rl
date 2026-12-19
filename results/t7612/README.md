# Belief designs and tuner trials, redrawn from saved data (T-7612)

Everything here is recomputed from saved files. Nothing was trained or evaluated. Captions are in `captions.md`.

    python scripts/t7612_extract.py --iig <iig-belief> --protein <e1> --random <e1_random> --leaderboard <json>
    python scripts/t7612_figures.py && python scripts/t7612_report.py

## Inventory of plotted cells

| game | design | arm | no-belief baseline | seeds | oracle | evaluation opponents | source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Figgie, width 512, familiar opponents | Concat-Belief | `raw_exog_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h512_s<seed>/result.json` |
| Figgie, width 512, familiar opponents | Valuation-Slots | `slot_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h512_s<seed>/result.json` |
| Figgie, width 512, familiar opponents | Belief-Hypernet | `m2_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h512_s<seed>/result.json` |
| Figgie, width 128, familiar opponents | Concat-Belief | `raw_exog_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h128_s<seed>/result.json` |
| Figgie, width 128, familiar opponents | Valuation-Slots | `slot_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h128_s<seed>/result.json` |
| Figgie, width 128, familiar opponents | Belief-Hypernet | `m2_pool` | `base_cc` | 301 302 303 304 305 306 307 308 | `oracle`, trained | T_clean_rs heuristic table, 1,000 deals per seed | `results/t5894/confirm_optA/<arm>_h128_s<seed>/result.json` |
| Liar's Dice, 300 updates | Concat-Belief | `rawbel` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/liars_s<seed>.json` |
| Liar's Dice, 300 updates | Valuation-Slots | `vi` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/liars_s<seed>.json` |
| Liar's Dice, 300 updates | Belief-Hypernet | `m2` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/liars_s<seed>.json` |
| Liar's Dice, 300 updates | Belief-Mixture Heads | `m1` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/liars_s<seed>.json` |
| Liar's Dice, 900 updates | Concat-Belief | `rawbel` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/long/liars_s<seed>.json` |
| Liar's Dice, 900 updates | Valuation-Slots | `vi` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/long/liars_s<seed>.json` |
| Liar's Dice, 900 updates | Belief-Hypernet | `m2` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/long/liars_s<seed>.json` |
| Liar's Dice, 900 updates | Belief-Mixture Heads | `m1` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/long/liars_s<seed>.json` |
| Hanabi 2p, self-play | Concat-Belief | `concat` | `plain` | 0 1 2 3 4 | `oracle`, trained | itself (self-play), 10,000 games | `iig-belief@7de56ef:results/large_iig/runs/<arm>_s<seed>.json` |
| Hanabi 2p, self-play | Valuation-Slots | `slots` | `plain` | 0 1 2 3 4 | `oracle`, trained | itself (self-play), 10,000 games | `iig-belief@7de56ef:results/large_iig/runs/<arm>_s<seed>.json` |
| Hanabi 2p, self-play | Belief-Hypernet | `hyper` | `plain` | 0 1 2 3 4 | `oracle`, trained | itself (self-play), 10,000 games | `iig-belief@7de56ef:results/large_iig/runs/<arm>_s<seed>.json` |
| Leduc poker | Concat-Belief | `rawbel` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/leduc_s<seed>.json` |
| Leduc poker | Valuation-Slots | `vi` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/leduc_s<seed>.json` |
| Leduc poker | Belief-Hypernet | `m2` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/leduc_s<seed>.json` |
| Leduc poker | Belief-Mixture Heads | `m1` | `base` | 0 1 2 3 4 | `truth`, trained | the game module's fixed scripted opponent, 20,000 games | `iig-belief@7de56ef:results/leduc_s<seed>.json` |
| Adaptive RPS | Concat-Belief | `Concat-Belief` | `Blind` | 0 2 3 4 5 | zero regret, exact | style-switching opponents, 5 suites (3 in distribution, 2 held out) | `iig-belief@7de56ef:results/ood_arch_sweep/raw/adaptive_rps_s<seed>_<suite>.json` |
| Leduc, switching | Concat-Belief | `Concat-Belief` | `Blind` | 0 1 2 3 4 | zero regret, exact | style-switching opponents, 5 suites (3 in distribution, 2 held out) | `iig-belief@7de56ef:results/ood_arch_sweep/raw/leduc_s<seed>_<suite>.json` |
| Liar's Dice, switching | Concat-Belief | `Concat-Belief` | `Blind` | 0 1 2 3 4 | zero regret, exact | style-switching opponents, 5 suites (3 in distribution, 2 held out) | `iig-belief@7de56ef:results/ood_arch_sweep/raw/liars_s<seed>_<suite>.json` |
| Hanabi, 2 players | Concat-Belief | `concat` | `plain` | 0 1 2 3 4 | none | unseen trained partners and 5 scripted partners | `iig-belief@7de56ef:results/hanabi_ood/runs/eval_s<seed>.json` |
| Hanabi, 2 players | Belief-Hypernet | `hyper` | `plain` | 0 1 2 3 4 | none | unseen trained partners and 5 scripted partners | `iig-belief@7de56ef:results/hanabi_ood/runs/eval_s<seed>.json` |
| Hanabi, 3 players | Belief-Hypernet | `hyper` | `plain` | 0 1 2 3 4 | none | unseen trained partners and 5 scripted partners | `iig-belief@7de56ef:results/multiplayer_hanabi_liars/hanabi_3p_eval_s<seed>.json` |
| Hanabi, 4 players | Belief-Hypernet | `hyper` | `plain` | 0 1 2 3 4 | none | unseen trained partners and 5 scripted partners | `iig-belief@7de56ef:results/multiplayer_hanabi_liars/hanabi_4p_eval_s<seed>.json` |

## Is the baseline the same network without the belief?

| game | what the baseline shares with the design |
| --- | --- |
| Figgie, width 512, familiar opponents | same cloned start network, width and 1000 updates, hand prior instead of the learned belief |
| Figgie, width 128, familiar opponents | same cloned start network, width and 1000 updates, hand prior instead of the learned belief |
| Liar's Dice, 300 updates | same pretrained network and the same extra updates, value inputs fed the card-counting prior |
| Liar's Dice, 900 updates | same pretrained network and the same extra updates, value inputs fed the card-counting prior |
| Hanabi 2p, self-play | same seeded recurrent network without the belief inputs, whose added weights start at zero |
| Leduc poker | same pretrained network and the same extra updates, value inputs fed the card-counting prior |
| Adaptive RPS | same Concat head, trained with the belief input and its values fixed to the uniform prior |
| Leduc, switching | same Concat head, trained with the belief input and its values fixed to the uniform prior |
| Liar's Dice, switching | same Concat head, trained with the belief input and its values fixed to the uniform prior |
| Hanabi, 2 players | same seeded recurrent network without the belief inputs, whose added weights start at zero |
| Hanabi, 3 players | same seeded recurrent network without the belief inputs, whose added weights start at zero |
| Hanabi, 4 players | same seeded recurrent network without the belief inputs, whose added weights start at zero |

In Figgie, Leduc and Liar's Dice the baseline keeps a card-counting prior, so the gain is that of a learned belief.

## Values

Means over seeds with 95% t intervals. The share is computed within each seed and then averaged.

| game | design | seeds | gain, raw units | oracle gain, raw units | % of oracle gain |
| --- | --- | --- | --- | --- | --- |
| Figgie, width 512, familiar opponents | Concat-Belief | 8 | 4.851 [0.802, 8.900] | 87.441 [80.219, 94.663] | 5.4 [1.0, 9.7] |
| Figgie, width 512, familiar opponents | Valuation-Slots | 8 | 12.356 [8.839, 15.872] | 87.441 [80.219, 94.663] | 14.1 [10.5, 17.8] |
| Figgie, width 512, familiar opponents | Belief-Hypernet | 8 | 22.896 [19.730, 26.063] | 87.441 [80.219, 94.663] | 26.1 [23.5, 28.8] |
| Figgie, width 128, familiar opponents | Concat-Belief | 8 | 0.779 [-1.458, 3.015] | 67.477 [61.839, 73.115] | 1.1 [-2.3, 4.4] |
| Figgie, width 128, familiar opponents | Valuation-Slots | 8 | 7.513 [5.127, 9.899] | 67.477 [61.839, 73.115] | 11.1 [7.6, 14.6] |
| Figgie, width 128, familiar opponents | Belief-Hypernet | 8 | 13.485 [9.681, 17.290] | 67.477 [61.839, 73.115] | 20.1 [14.4, 25.8] |
| Liar's Dice, 300 updates | Concat-Belief | 5 | -0.052 [-0.155, 0.052] | 0.481 [0.361, 0.601] | -11.6 [-36.1, 13.0] |
| Liar's Dice, 300 updates | Valuation-Slots | 5 | -0.050 [-0.152, 0.052] | 0.481 [0.361, 0.601] | -11.4 [-36.0, 13.3] |
| Liar's Dice, 300 updates | Belief-Hypernet | 5 | 0.036 [-0.172, 0.244] | 0.481 [0.361, 0.601] | 3.0 [-39.2, 45.1] |
| Liar's Dice, 300 updates | Belief-Mixture Heads | 5 | 0.170 [0.027, 0.313] | 0.481 [0.361, 0.601] | 33.0 [12.3, 53.7] |
| Liar's Dice, 900 updates | Concat-Belief | 5 | 0.008 [-0.017, 0.032] | 0.418 [0.368, 0.469] | 1.7 [-3.9, 7.2] |
| Liar's Dice, 900 updates | Valuation-Slots | 5 | 0.009 [-0.019, 0.037] | 0.418 [0.368, 0.469] | 2.1 [-4.3, 8.5] |
| Liar's Dice, 900 updates | Belief-Hypernet | 5 | 0.051 [0.034, 0.068] | 0.418 [0.368, 0.469] | 12.2 [8.2, 16.2] |
| Liar's Dice, 900 updates | Belief-Mixture Heads | 5 | 0.116 [0.057, 0.175] | 0.418 [0.368, 0.469] | 28.3 [11.9, 44.7] |
| Hanabi 2p, self-play | Concat-Belief | 5 | -0.522 [-1.835, 0.791] | 5.532 [4.296, 6.768] | -10.7 [-37.6, 16.3] |
| Hanabi 2p, self-play | Valuation-Slots | 5 | -1.495 [-2.628, -0.361] | 5.532 [4.296, 6.768] | -29.7 [-54.9, -4.4] |
| Hanabi 2p, self-play | Belief-Hypernet | 5 | 3.627 [1.250, 6.003] | 5.532 [4.296, 6.768] | 65.2 [29.3, 101.2] |
| Leduc poker | Concat-Belief | 5 | 0.014 [-0.010, 0.038] | 0.604 [0.563, 0.644] | 2.2 [-1.5, 5.9] |
| Leduc poker | Valuation-Slots | 5 | 0.022 [-0.008, 0.053] | 0.604 [0.563, 0.644] | 3.6 [-1.1, 8.3] |
| Leduc poker | Belief-Hypernet | 5 | 0.009 [-0.008, 0.026] | 0.604 [0.563, 0.644] | 1.5 [-1.2, 4.2] |
| Leduc poker | Belief-Mixture Heads | 5 | 0.022 [-0.006, 0.051] | 0.604 [0.563, 0.644] | 3.6 [-0.8, 8.0] |
| Adaptive RPS | Concat-Belief | 5 | 0.307 [0.299, 0.316] | 0.411 [0.403, 0.418] | 74.9 [74.0, 75.7] |
| Leduc, switching | Concat-Belief | 5 | 0.040 [0.036, 0.043] | 0.154 [0.146, 0.161] | 25.7 [24.2, 27.2] |
| Liar's Dice, switching | Concat-Belief | 5 | 0.031 [0.028, 0.033] | 0.042 [0.041, 0.043] | 73.3 [67.6, 78.9] |
| Hanabi, 2 players | Concat-Belief | 5 | 0.437 [-0.382, 1.256] |  |  |
| Hanabi, 2 players | Belief-Hypernet | 5 | 5.204 [4.405, 6.003] |  |  |
| Hanabi, 3 players | Belief-Hypernet | 5 | 3.213 [2.245, 4.182] |  |  |
| Hanabi, 4 players | Belief-Hypernet | 5 | 4.026 [3.097, 4.955] |  |  |

## Figgie against new opponents

The Figgie rows above use the familiar opponents of `T_clean_rs`. This is Belief-Hypernet's gain over the same baseline,
in dollars per game with 95% intervals over 8 seeds, on the two tables with new opponents. Averaged over the widths,
neither gain can be told apart from zero.

| table | width 128 | width 512 | mean of both widths |
| --- | --- | --- | --- |
| `T_eval` | 0.93 [-4.43, 6.29] | 5.78 [1.76, 9.80] | 3.36 [-0.83, 7.54] |
| `T_heldout` | 1.61 [-0.58, 3.80] | -1.24 [-3.43, 0.96] | 0.18 [-1.31, 1.68] |

## Names

Designs are named by mechanism. For Leduc and Liar's Dice the leaderboard calls `vi` Concat-Belief and `m1`
Valuation-Slots. Here `vi` is Valuation-Slots, because it puts the learned belief into the value inputs as Figgie's slot
arm does. `m1` is Belief-Mixture Heads, a vote over frozen heads that were trained on the true hidden state.

## Left out

| leaderboard game | design | why |
| --- | --- | --- |
| adaptive_rps, leduc_ns, liars_dice_ns, liars_dice_3p, liars_dice_4p | AdaShare-BeliefBank | a parameter-free best-response rule, so there is no same network without a belief |
| hanabi, hanabi_3p, hanabi_4p | AdaShare-BeliefBank | a parameter-free best-response rule, so there is no same network without a belief. Its nearest ablation, V0-Greedy, still uses a count belief |
| adaptive_rps, leduc_ns, liars_dice_ns | Belief-Hypernet | its trained head differs from the only belief-free head (Blind is a Concat head), so no matched baseline was trained |
| adaptive_rps, leduc_ns, liars_dice_ns | Valuation-Slots | its trained head differs from the only belief-free head (Blind is a Concat head), so no matched baseline was trained |
| liars_dice_3p, liars_dice_4p | Belief-Hypernet | no belief-free head was trained, RPPO is a different recurrent network, and Concat-Shuf is the trained head evaluated on shuffled beliefs |
| liars_dice_3p, liars_dice_4p | Concat-Belief | no belief-free head was trained, RPPO is a different recurrent network, and Concat-Shuf is the trained head evaluated on shuffled beliefs |
| figgie | ABH | a belief swapped into a frozen policy or a rule trader at test time, not a trained design |
| figgie, adaptive_rps, hanabi, leduc, liars_dice, hanabi_3p, hanabi_4p, leduc_ns, liars_dice_3p, liars_dice_4p, liars_dice_ns | Baseline | a control or rule used as a floor, not a belief design |
| adaptive_rps, leduc_ns, liars_dice_ns, liars_dice_3p, liars_dice_4p | PPO | RPPO is a different recurrent network, so it is not the matched baseline |
| generals | all designs | its leaderboard holds no belief design and no matched pair |

Not trained or not evaluated: Valuation-Slots for Hanabi with unseen partners (2, 3 and 4 players) and Concat-Belief for
3 and 4 player Hanabi. No cell was dropped for having under 3 seeds. These other arms of plotted games were also left out:

| game | arm | why |
| --- | --- | --- |
| figgie | slot_dr, m2_dr | same designs with an encoder trained on a wider opponent pool |
| figgie | raw_bneck16_pool | Concat-Belief with a learned 16-unit bottleneck |
| leduc, liars_dice | bayes, vi_full, online, raw, m1_e2e | other belief sources or encoder-state inputs for a plotted design |
| hanabi | hyper_adashare | the trained hypernetwork with its belief swapped at test time |

## Why Belief-Hypernet leads Baseline on the leaderboard

The lead is 0.327 on average over 11 shared games. Scores there are (score - floor) / (PPO - floor).

| game | Belief-Hypernet | Baseline | difference | share of the lead |
| --- | --- | --- | --- | --- |
| liars_dice_4p | `belief_hypernet` 1.542 | `uniform` 0.000 | +1.542 | 42.9% |
| liars_dice_3p | `belief_hypernet` 1.364 | `uniform` 0.000 | +1.364 | 37.9% |
| figgie | `m2_pool-h512` 1.616 | `oracle_placebo-h128` 0.982 | +0.634 | 17.6% |
| hanabi | `hyper` 2.709 | `v0greedy` 2.635 | +0.074 | 2.1% |
| liars_dice | `m2-long` 1.143 | `placebo-long` 1.085 | +0.057 | 1.6% |
| hanabi_3p | `hyper` 1.481 | `v0greedy` 1.480 | +0.002 | 0.0% |
| liars_dice_ns | `Belief-Hypernet` 2.014 | `Mix` 2.016 | -0.003 | -0.1% |
| leduc | `m2` 1.006 | `blind` 1.010 | -0.004 | -0.1% |
| adaptive_rps | `Belief-Hypernet` 1.103 | `Mix` 1.108 | -0.005 | -0.1% |
| hanabi_4p | `hyper` 1.777 | `v0greedy` 1.805 | -0.028 | -0.8% |
| leduc_ns | `Belief-Hypernet` 1.164 | `Mix` 1.199 | -0.036 | -1.0% |

Liar's Dice with 3 and 4 players gives 81% of the lead. The
Baseline row there is `uniform`, a random player that is also the floor, so it scores 0 by construction. Over the other
9 games the lead is 0.077. With the shuffled-belief control `Concat-Shuf1` as the Baseline in those two
games, the lead over all 11 games is 0.063. The cause is the choice of baseline. The normalisation
only sets its size, because a random player is worth 0 and PPO is worth 1. Figgie gives most of the rest, and
that row compares a width 512 Hypernet with a width 128 Baseline.

The leaderboard's Baseline is not one network. It is a rule or a control that changes from game to game, as the entries
above show. The matched baselines in the inventory replace it in the figures.

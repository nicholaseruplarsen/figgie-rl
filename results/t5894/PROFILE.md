# T-5894 profile (2026-11-24, course server GPU 2, A800 80GB, torch 2.5.1+cu124, commit 14fe37f)

One PPO update (256 steps, 4 epochs), random init, PFSP pool pre-filled with 8 learner snapshots (p_sp 0.3).
Shares are of update wall time. Rollout watts are the mean nvidia-smi draw (idle card 58-63 W, cap 400 W).

| arm | hidden | params | envs | env step | policy fwd | PPO fwd/bwd | steps/s | rollout W |
|---|---|---|---|---|---|---|---|---|
| base_cc | 128 | 0.16M | 32 | 73% | 17% | 8% | 5386 | 64 |
| base_cc | 1024 | 7.7M | 32 | 91% | 5% | 3% | 1121 | 69 |
| m2 | 128 | 0.69M | 32 | 82% | 12% | 5% | 2584 | 63 |
| m2 | 1024 | 11.9M | 32 | 94% | 3% | 2% | 704 | 67 |
| base_cc | 128 | 0.16M | 256 | 83% | 11% | 4% | 18551 | 63 |
| base_cc | 1024 | 7.7M | 256 | 96% | 2% | 2% | 3146 | 67 |
| m2 | 1024 | 11.9M | 256 | 95% | 2% | 3% | 2235 | 66 |

Every one of the 32 configs (4 arms x 4 widths x 2 layouts, profile.json) is env-step bound (73-96%).
The GPU never leaves idle power during rollouts (63-70 W).

Inside the env step (cProfile of one worker, envprof_*.json), the PFSP pool opponents' per-tick batch-1 CPU forward
(PolicyAgent.act) takes 57% at hidden 128 and 85% at hidden 1024, plus rebuilding opponent nets each episode
(about 10% at 1024). The learner featurizer, legal_mask and exog encoder take most of the rest. The game engine
rules and heuristic bots are under about 15%.

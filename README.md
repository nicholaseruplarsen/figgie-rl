# figgie-rl

One shared Figgie engine (standard rules, CS224R 240-tick / 257-action discretisation) with
agents re-implemented from four public sources, a reproduction of the CS224R PPO+PFSP agent,
and a mixed-table tournament (P&L with CIs, Elo, TrueSkill).

| Source | Agents | Status |
|---|---|---|
| [CS224R "RL for Figgie"](https://cs224r.stanford.edu/projects/pdfs/Daniel%20Li%20Yang%20submission_416100137/CS224R_Project_Report-5.pdf) | Random, FairValue, Conservative, MarketMaker, Bayesian, PPO | reimplemented from the report |
| [mneha05/figment](https://github.com/mneha05/figment) (MIT) | Fundamental, BayesianMM, AdaptiveMM, Momentum, Random | decisions identical to original |
| [revilo-25/Figgie-bot](https://github.com/revilo-25/Figgie-bot) | PotMM, HandMM, FlowMM, FixedSpread, Momentum, controls | decisions identical to original |
| [0xDub/figgie-auto](https://github.com/0xDub/figgie-auto) | Tilt, Spread, Seller, Noisy, PickOff, Hoarder, Mantis | reimplemented, code review only |

Results: see [RESULTS.md](RESULTS.md).
See `DESIGN.md` for rules, every guessed detail, and provenance.

```bash
python -m pytest -q tests
python scripts/verify_ports.py       # needs the source repos cloned into third_party/
python scripts/tournament.py --tables 3000
./scripts/train_all.sh
```

## C engine and self-play

`figgie/c_engine` is a bit-exact C port of the engine, the observation and the six scripted bots (built with gcc on
first import). Self-play uses `figgie/selfplay/jax_run.py`, where the env and the policy both run jitted on the device:

```python
import jax
from figgie.selfplay import jax_run
from figgie.selfplay.c_torch import Policy

w = jax_run.from_torch(Policy().state_dict())
carry = jax_run.init(jax.random.PRNGKey(0), 16384)
carry, data = jax_run.collect(w, carry, 128)   # fields [T, games, ...], with deck and goal labels
```

Steps/s on one RunPod A40 with 6 vCPU, 16,384 games (JAX: median of 7 runs; C + PyTorch: median of 3):

| Matmul precision | JAX | C env + PyTorch |
|---|---|---|
| float32 | 12.6M | 1.18M (1.22M with `torch.compile`) |
| TF32 (JAX's default) | 16.2M | 1.32M (1.30M with `torch.compile`) |

Under TF32 the recorded values and log-probabilities differ from a float32 recompute by about 1e-4.
`python -m scripts.bench_selfplay` repeats the measurement.
It times rollouts only, with an untrained policy and no learner update.

All games in a JAX batch start and end together, so 128 steps cover 32 of a game's 240 ticks. Collect 960 steps, one whole
game, if every training batch should contain all phases and the final reward.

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

## Play

Play a game in the browser against the three most profitable agents from the tournament (`fig.AdaptiveMM`, `fig.BayesianMM`, `Bayesian`):

```bash
python scripts/play.py
```

Open the printed URL (http://127.0.0.1:8766). You sit at seat 0. Pick a suit with `1`–`4` or the arrow keys, set the price with `↑`/`↓`, then `b` bid, `a` ask, `l` lift, `h` hit, `c` cancel the suit's quotes, `x` cancel everything. Space pauses and `.` steps one tick. Orders go through `Game.apply` on your turn in the next tick, and the agents see the same `Obs` as in the tournament.

Swap opponents with `--opponents` (any registry name or `PPO-v1`, `PPO-v2`, `PPO-v2-long`, `PPO-noBC`), change the pace with `--tick 0.3`, or start paused with `--paused`. `--reload` restarts the server when a Python file changes, and the page is re-read from `scripts/play_web/index.html` on every load.

```bash
python scripts/play.py --opponents fig.AdaptiveMM PPO-v2 Bayesian --reload
```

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

### Opponent-hand belief (PBS)

`figgie/pbs.py` defines a 20-number belief (goal suit, the three opponents' suit counts, and per suit whether some
opponent holds at least as many cards as you), its targets, the valuation slots priced with it, and its loss.
`figgie/selfplay/pbs_torch.py` and `pbs_jax.py` hold the policy with its belief head, valuation slots and hypernetwork.
The hidden hands reach only the loss, through `label`:

```python
from figgie.pbs import PBSLossConfig
from figgie.selfplay import jax_run, pbs_jax
from figgie.selfplay.pbs_torch import PBSPolicy

w = jax_run.from_torch(PBSPolicy().state_dict())
carry = jax_run.init(jax.random.PRNGKey(0), 1024)
h0 = carry["h"]
carry, data = jax_run.collect(w, carry, 960, forward=pbs_jax.forward, label=pbs_jax.labels)
update = pbs_jax.make_update(tx, rl_loss, PBSLossConfig(pbs_loss_coef=0.5))   # tx: optax; rl_loss(logits, value, data)
w, opt_state, stats = update(w, opt_state, data, h0)
```

With the C env, use `Rollout(policy, envs, steps, label=pbs_torch.labels)`, then
`pbs_torch.co_training_loss(policy, data, rollout.start_state, rl_loss)`.

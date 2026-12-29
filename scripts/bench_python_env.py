"""Run with python -m scripts.bench_python_env. One step is one learner turn."""
import argparse
import random
from time import perf_counter

from figgie.rl.env import FiggieEnv
from figgie.rl.neon_belief import make_opp
from scripts.neon_e2b_train_eval import seat_table


def episode(table, deal):
    seats = seat_table(table, deal)

    def opponents(_rng):
        names = [name for name in seats if name != "EGO"]
        agents = [make_opp(name, deal * 10 + i)
                  for i, name in enumerate(seats) if name != "EGO"]
        return names, agents

    env = FiggieEnv(opponents)
    rng = random.Random(deal)
    _, mask = env.reset(deal_seed=1_000_000 + deal, seat=seats.index("EGO"))
    steps = 0
    while True:
        action = int(rng.choice(mask.nonzero()[0]))
        _, mask, _, done, info = env.step(action)
        steps += 1
        if done:
            return steps, info["profit"]


def benchmark(deals):
    for table in ("T_clean_rs", "T_eval", "T_heldout"):
        episode(table, deals)
        start = perf_counter()
        results = [episode(table, g) for g in range(deals)]
        elapsed = perf_counter() - start
        steps, profits = zip(*results)
        print(table, deals, sum(steps), f"{elapsed:.3f}s",
              f"{sum(steps)/elapsed:.1f} SPS", "total profit", sum(profits), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deals", type=int, default=100)
    args = parser.parse_args()
    if args.deals < 1:
        parser.error("--deals must be positive")
    benchmark(args.deals)

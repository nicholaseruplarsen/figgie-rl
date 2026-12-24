"""Error rates and delay of the T-7767 triggers on simulated blocks (no Figgie data). Prints one JSON line per case."""
import json
import random
from statistics import median

import t7767_core as C


def rate(gain, sd, n_blocks, reps=2000, seed=1):
    r, at = random.Random(seed), []
    for _ in range(reps):
        a = C.flat_cusum([(C.START + 250 * i, gain * i + r.gauss(0, sd)) for i in range(1, n_blocks + 1)])["at"]
        if a:
            at.append(a - C.START)
    return dict(true_gain=gain, block_sd=sd, blocks=n_blocks, trigger_rate=len(at) / reps, median_delay_updates=median(at) if at else None)


if __name__ == "__main__":
    for g in (1.0, 0.5, 0.0):
        for sd in (0.8, 1.2, 2.4):
            for n in (8, 20):
                print(json.dumps(rate(g, sd, n)))

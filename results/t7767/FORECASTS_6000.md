# T-7767: forecasts for update 6000

Written on 2026-12-23 after the interim at 3000 was scored. base_cc and oracle have already trained to about update 3950, and I have
read nothing from any run past update 3000. PREREG.md is unchanged. The final analysis, its tests and its scorer (`--final`, commit
f8cb5ab5) stay as sealed there, and the scorer still grades the rescaled forecasts in `predictions.json`. The forecasts here
(`predictions_6000.json`) are extra and separate. They test why the interim forecasts missed.

## Why the KL drift was 7 to 14 times larger than forecast

I assumed drift would shrink as profit flattened. Two explanations remain.

1. The constant learning rate keeps the policy wandering, so drift stays level however long it trains.
2. The policies converge slowly, so drift keeps falling and 3000 was only too early.

The cut is half of the interim drift. At or above half at 6000 favours the first, below half favours the second. I expect the first in
all four policies. Neither outcome proves a cause, since that needs a run with a decaying learning rate.

## Why the oracle gained $19.83 on Matched and not $30

I carried over a gain measured at width 128 between updates 1000 and 2000. Two explanations remain.

1. At width 512 the oracle learns faster and is already slowing, so the gain from 3000 to 6000 is small.
2. The trend is as I forecast, about $19 per doubling, and two seeds came out low.

The cut is $12. Below it favours the first, which I expect with a median of $7.

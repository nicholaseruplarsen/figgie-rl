# T-7767: deviations from the plan

PREREG.md stays as sealed. Entries are dated, and state whether any result had been seen.

1. 2026-12-22, 16:30 UTC, before any evaluation existed. The author had seen one training-log line per run, from updates 41 to 58,
   which includes that update's training profit. The evaluator (`follow`) crashed when the main run started,
   because it read a training's `provenance.json` before that training had written it. It had written no evaluation. All evaluations
   now run on another machine, tsinghua-gpu, from a copy of the snapshots, CPU only, with the unchanged code of commit f8cb5ab5.
   Deals, horizon rule, endpoints and scorer are unchanged. Every evaluation runs on that one machine. The process count starts
   at 4 instead of 8 and may be raised to 12. By the code it affects only the random suits of the oracle placebo, and each file records it.
2. 2026-12-22. The clock of that machine is about 7 minutes fast. The horizon deadline is 06:00 real UTC, so `--by` is to be
   given as 06:07 on its clock.
3. 2026-12-22, 20:30 UTC, written before the author read any value of these curves. The readout moved earlier, to 01:00 UTC on
   2026-12-23, when the runs cannot all have reached 3000. A status snapshot at update 2000 is therefore shown first, made by
   `scripts/t7767_status.py`. It holds training profit, entropy, value loss and explained variance from the training logs, and the
   KL drift up to 2000 if that extra probe is ready. It is descriptive: no test, no saturation verdict, no forecast score. It reads
   none of the evaluations on the sealed deals, so no gain from 1000 to H and no placebo. It changes nothing in the plan: the horizon
   rule, endpoints, scorer, forecasts and training stay as sealed, and no run stops because of it. The cost is that the author sees
   training profit and early KL drift before the interim is scored.
4. 2026-12-23, 05:40 UTC. Not a deviation, for the record: all 8 runs reached 3000, so H = 3000. m2_pool s401, m2_pool s402 and slot_pool
   s401 did their last 50, 100 and 50 updates on tsinghua-gpu, resumed with full state (weights, Adam, random states). The other five ran on the rented
   machine only. The interim was scored once, with the sealed scorer unchanged.
5. 2026-12-24, 00:02 UTC, written before the final analysis was scored and before the author read anything past update 3000. All 8 runs
   resumed on 2026-12-23 at 06:12 UTC on tsinghua-gpu card 2 (A800 80GB) with full state, and all reached 6000. A resumed run draws new
   deals by design. Some updates after the last saved checkpoint were trained again: base_cc s401 from 3950 (it had logged 3991), base_cc s402 from 3950
   (3981), oracle s402 from 4000 (4014), slot_pool s402 from 3000 (3009). Oracle s401 resumed at 3950 and the other three at 3000.
6. Same date. Both slot_pool runs stopped twice on 2026-12-23, for about 5 and 28 minutes, because another user's program took the memory
   of card 2. They went back to 5550 (s401) and 5600 (s402), then to 5600 and 5650, and finished on card 0, the same model with the same
   code. No other run moved. The rule that a run keeps its own latest checkpoint is unchanged.
7. 2026-12-24, found after the final analysis was scored, while merging the base branch. The test deals were not unopened. T-7768 reserved an
   overlapping block on a parallel branch, and all 2000 test deals here (2,610,000 to 2,610,999 and 2,620,000 to 2,620,999) are also test deals of
   its seeds 301 and 302. T-7768 was scored on 2026-12-22 at 22:38 UTC, before the interim here. The design, scorer and first forecasts of T-7767
   were sealed before that (f8cb5ab5), its networks are different ones, and T-7768's results were not on this branch, so no
   number here changes. But by the rule in `docs/TEST_BLOCKS.md` a block is a test only for the first study that opens it, so all T-7767
   results on these deals, the oracle's Holm-corrected tests included, are to be read as exploratory. The two studies are not independent evidence, because they share these deals.
8. Same date. The base branch (T-7766 and T-7768 results) was merged in to clear conflicts in `docs/TEST_BLOCKS.md` and the shared trainer.
   Nothing was rerun. The scored runs are those of commit f8cb5ab5.

# T-7768 deviations and disclosures

Kept from the seal (153a978, Trackinizer 7557 and 7558) onward. Seeds, configs, code and registrations are unchanged by everything below.

1. Training profit seen by the operator. At about 16:10 UTC on 2026-12-22 the operator (Karl) checked block A's progress by reading its training log and saw a few per-update training profit values for `slots_wm` and `slots_wm_shuf`, at updates up to about 500. No evaluation output existed. The values were not passed on and no decision used them. The operator now checks progress from update counts only.
2. Launch check skipped on rented boxes. Blocks B and C launch with the compute tool's `--no-smoke`, because its check looks for `results/t7768/summary.json`, which only the scorer writes, on wsl2. The study's own `MODE=smoke` still has to pass on each box before training.
3. Clock offset, not a deviation. The clock on tsinghua-gpu runs 7 min 20 s ahead of UTC, so block A's log timestamps do too. In UTC, as measured by the operator, the smoke ran 14:10:40 to 14:17:03 and block A started at 14:22:48, after the smoke had passed.
4. Rented machines. Blocks B and C ran on rented RTX 4090s ($2.69 and $1.21, including $0.18 for two machines that never started). Block A ran on tsinghua-gpu, free. Every evaluation ran on its own block's machine.
5. Scored once, at 22:38 UTC on 2026-12-22, after all three blocks were verified.
6. After scoring, the base branch (T-7766 results and its placebo change) was merged in to clear a conflict in `docs/TEST_BLOCKS.md`. Nothing was rerun. The scored runs are those of commit 153a9783.

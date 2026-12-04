# T-5894 confirm, partial (38 of 112 runs, interim, not the sealed verdict)

Runs at commit 8f4acea (sealed CONFIRM_DESIGN rev 2), block confirm (600k), p_sp = 0, 1000 updates, 64 envs. All 38
result.json files carry provenance commit 8f4acea and resumed = false. Run 2026-12-03 on four Vast RTX 3090 boxes
(tenant geoff, paid), because compute-01 was unplugged. Each box ran 28 runs, 7 at a time, in seed order (h512 then
h128). On Vast one run took 92–150 min instead of the 85 min seen on compute-01. Each box hit its $1.90 cap before its
second seed began, so geoff's lifetime cap ($28) ran out at 38 runs. Spend for the confirm: $8.26 (including $0.67
on failed launches: two lost hosts, a uv sync hang, a Python 3.8 image).

## Coverage

| seed | h512 | h128 |
|---|---|---|
| 301 | 7/7 | 3/7 (base_cc, oracle, oracle_placebo) |
| 303 | 7/7 | 0 |
| 305 | 7/7 | 0 |
| 307 | 7/7 | 7/7 |
| 302, 304, 306, 308 | 0 | 0 |

The sealed estimand (per seed, mean of the two widths, t interval over 8 seeds) exists for seed 307 only, plus 301
for the three arms above. It can't be scored. P8 (oracle h512 − h128) has 2 seeds.

## Interim: h512 only, 4 seeds (301, 303, 305, 307), T_clean_rs

Paired per-deal means on the shared CRN deals, then a 95% t interval over the 4 seeds. This is one width of the
sealed estimand and half its seeds. Script: `scripts/t5894_analyze.py results/t5894/confirm_optA`
(`|512|T_clean_rs` rows of `confirm_optA_summary.txt`).

| id | contrast | sealed interval | h512 mean | ±95% (4 seeds) | seed SD |
|---|---|---|---|---|---|
| P1 | slot_exog − base_cc | [+4, +20] | +13.3 | 5.5 | 3.5 |
| P2 | slot_exog − raw_bneck16 | [+3, +17] | +13.1 | 7.7 | 4.9 |
| P3 | m2 − slot_exog | [−4, +12] | +10.5 | 9.4 | 5.9 |
| P4 | m2 − base_cc | [+8, +26] | +23.8 | 6.9 | 4.3 |
| P5 | raw_exog − base_cc | [−4, +6] | +4.3 | 9.2 | 5.8 |
| P6 | oracle − base_cc | [+65, +93] | +91.1 | 6.7 | 4.2 |
| P7 | base_cc − oracle_placebo | [−5, +5] | +0.2 | 5.0 | 3.2 |
| P8 | oracle(h512) − oracle(h128) | [+5, +22] | +19.7 (2 seeds) | 87.5 | 9.7 |

At h512 every point estimate P1–P7 lies in its sealed interval, and the P1 and P2 intervals lie above 0. The pilot's
h512 values were slot − base +13.8, m2 − base +18.2, oracle − base +87.0. raw_bneck16 − base_cc is +0.2 ± 5.7.

Finishing the sealed confirm needs the 74 missing runs (seeds 302, 304, 306, 308 in full and the h128 halves of
301, 303, 305). That is about $12–15 at the Vast rates measured here, which is above geoff's cap, or compute-01 when
it returns.

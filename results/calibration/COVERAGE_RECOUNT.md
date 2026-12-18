# Coverage of sealed 90% intervals: recount of "31/40 (78%)"

Recounted 2026-12-18 by Elad (T-7585) from sealed quantiles and recorded outcomes.

The count is right for the five sets it names. It leaves out #6607, a sealed 90% interval that missed, so the full count
is **31 of 41 (76%)**. Keeping only predictions whose run or arm passed its gates leaves **11 of 18 (61%)**, or 11 of 19
(58%) with #6607.

| set | hits | misses | gate |
|---|---|---|---|
| Recall R1, R2 (#5117, #5118) | 2/2 | none | failed (none placebo −1.55, limit ±1) |
| H1 (#5119) | 0/1 | +9.82, interval [−1, +6] | passed |
| Causal, oracle and arm B (#5441, 5442, 5444, 5446, 5448) | 2/5 | #5441 +73.77 [−1, +10], #5446 +11.92 [−1, +7], #5448 +13.24 [+3, +10] | passed |
| Causal, arm A (#5443, 5445, 5447, 5449) | 4/4 | none | failed (placebo +2.16, limit ±1) |
| Neon-E1 (#6705–6713) | 7/9 | #6710 1.08 [0.02, 0.30], #6711 +28.69 [1, 16] | failed |
| Neon-E2a (#6741–6748) | 6/8 | #6742 1.0008 [0.45, 1.00], #6748 −0.13 [0, 10.5] | passed |
| Neon-E2b (#6773–6779) | 7/7 | none | failed (known answer 0.7707, bar 0.80) |
| T-7569 | 3/4 | T_clean_rs +72.90 [74.0, 78.8] | passed |
| **Subtotal, as claimed** | **31/40** | | |
| Belief value (#6607) | 0/1 | −23.14 [−2, +15] | not classified here |
| **Total** | **31/41** | | |

Of the ten misses, seven came in above the interval and three below (#6748, T-7569 on T_clean_rs, #6607).

Left out, with the reason:

- #6780 (E2b's known-answer probe): 0.7707 lies in its interval [0.745, 1.075], but it is the gate that failed.
  Counting it would give 32/42.
- The midterm ranges in `docs/PREREGISTRATION.md`: no coverage level is stated, and two of the four were not blind.
- T-5894 P1–P8: no coverage level is stated.
- E2's P1–P7: E2 never ran.

Predictions within one run share games and arms, so these are not independent trials, and a binomial interval on the
rate would be too narrow.

Sources: `docs/PREREG_FINAL.md`, `runs/prereg-final/belief_sealed.json` (main checkout), `runs/neon_e2a_smoke/sealed_ids.json`
and the `neon_e2a` and `neon_e2b` `summary.json` files (neon worktree), the KB posts for the causal test and Neon-E1,
`results/t7569/RESULT.md` on saved/douglas/t7569-oracle-plugin-2026-12-16, and Table A of the archived combined paper for
the E2b intervals. The E2b intervals are the only ones not checked against a seal file.

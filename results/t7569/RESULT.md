# T-7569 result (scored against the seal in PREREG.md, 7237188)

Run: tsinghua-gpu (Susan), 8 blocks × 1,000 deals from 2,000,001, 6 workers, $0. Files: out/t7569/k1-k8.json.
Mean over 8 blocks of the per-deal paired difference ± 95% t-CI (df 7), $/game.

| contrast | T_clean_rs | T_eval | T_heldout |
|---|---|---|---|
| oracle − hand | +72.90 ± 1.10 | +104.03 ± 1.89 | +58.05 ± 1.30 |
| placebo − hand | −70.22 ± 0.86 | −67.30 ± 0.72 | −40.44 ± 0.73 |
| hand level | −3.42 | −4.91 | +2.75 |

Placebo gate: passes (all three below 0, CIs exclude 0).

| sealed | 90% | observed | hit | Winkler (α 0.1) | median error |
|---|---|---|---|---|---|
| oracle − hand T_heldout | [54.1, 58.9] | 58.05 | yes | 4.8 | 1.55 |
| oracle − hand T_eval | [103.8, 108.6] | 104.03 | yes | 4.8 | 2.17 |
| oracle − hand T_clean_rs | [74.0, 78.8] | 72.90 | no (low) | 26.8 | 3.50 |
| placebo − hand T_heldout | [−42.3, −37.5] | −40.44 | yes | 4.8 | 0.54 |

Decision rule met (T_heldout ≥ +30, CI excludes 0). With a perfect goal read, a fixed trader that has no learning
earns +58 $/game over its hand prior on T_heldout. Fed the DR belief, the same trader earns +0.84 ± 0.52 (figgie-abh,
different deals, seeds 301–308), about 1.4% of that bound. The held-out collapse is in the read, not in policy use.
Provenance: run from a git archive of 7237188, so the provenance field in the JSON is null.

# T-7568 tracker and prediction audit (2026-12-16)

Read-only. No historical record, seal or tracker row was changed. Evidence: `audit.json`, produced by
`python scripts/tracker_audit.py --placebo-evals <causal_placebo/out/evals> --cue-run <cue_recall_run>`.

## 1. Fifteen identical causal placebo summaries

All 15 runs in tracker experiment `tsinghua/figgie/causal` with `placebo = 1` (5 arms × 3 seeds) carry the same
nine `placebo_eval/*` metrics (a_minus_gru 2.156 [1.338, 2.978], b_minus_none −0.581, oracle_minus_none 0.651)
and the same `placebo_eval/gate` tag. That vector is the job-level pooled contrast from `causal_eval@11aa2c3d4ebf`,
not a property of any one run.

The tracker shows a single backfill wrote them. Every one of the 15 metric rows has timestamp
2026-11-20 13:48:05.624 UTC, about 15.5 h after the runs ended (22:11 UTC on 11-19). The writer is not in
figgie-rl at any ref (`git grep placebo_eval/` over all refs finds nothing), and the keys have no `summary.`
prefix, so it was not `rsrun ingest`. It was an ad hoc MLflow write. The platform accepted it without any check.

The per-run numbers do exist and differ (`runs/causal_placebo/out/evals/<arm>_s<k>.json`, 3000 games each):
profit runs from +8.52 (gru_s1) to +15.13 (oracle_s3) $/game, with CI95 half-widths of 2.35 to 2.69. They are in
`audit.json` under `per_run_placebo` as `placebo_run/{profit,ci95,games}`. b_s1 and none_s3 both round to
+9.54. Their per-game outcomes differ and the means are 9.5369 and 9.5444, so this is recorded as a
documented tie, not a copy.

## 2. Cue recall run f6197c77: commit

Tracker run `f6197c771adb…` (`cue_recall_s0_5ee6fb51`, backfill, exploratory) has `rs.commit = unknown`.
provenance fell back to CODE_VERSION. The run has `code_hashes.json` (sha256 `ede933be…`, equal to the run's
`rs.code_hashes_sha`) with 53 file hashes.

Of all commits at every ref, 11 match all 53 files byte for byte. Only two of them predate the run's evaluation
stamp of 2026-11-21T00:12:59Z:

- `dc4dc72` (2026-11-20 20:39:32 +0100, "cue_recall: known-answer tick-0 cue recall test …")
- `985788a` (2026-11-20 20:39:47 +0100, "PREREG_FINAL: record the full-state resume proof")

The code the run used is therefore proven (identical in both). The commit is **not provable**: two candidates
remain, and an uncommitted tree with the same 53 files can't be ruled out. `rs.commit` stays `unknown`. The
evidence is recorded here and in `audit.json` (`cue_recall_commit`).

## 3. T-5894 scoring

The seal (`results/t5894/CONFIRM_DESIGN.md` rev 2, commit 8f4acea, unchanged through 80f06a4) says "predicted
mean lies in". It states no coverage level and no median. So the scores below **assume a 90% level** and use the
midpoint as an **implied median**. They are a convention, not a calibration test. All 8 hit, so each Winkler score
equals the interval width.

| id | sealed | observed | interval score (α = 0.1) | median error | width / (4 × pilot CI full width) ≤ 1? | width / confirm 95% CI width |
|---|---|---|---|---|---|---|
| P1 | [+4, +20] | +9.93 | 16 | −2.07 | 0.25 ok | 3.4 |
| P2 | [+3, +17] | +8.75 | 14 | −1.25 | 0.45 ok | 2.5 |
| P3 | [−4, +12] | +8.26 | 16 | +4.26 | 0.18 ok | 3.8 |
| P4 | [+8, +26] | +18.19 | 18 | +1.19 | 0.67 ok | 3.5 |
| P5 | [−4, +6] | +2.81 | 10 | +1.81 | 0.32 ok | 1.8 |
| P6 | [+65, +93] | +77.46 | 28 | −1.54 | 0.52 ok | 2.6 |
| P7 | [−5, +5] | +0.80 | 10 | +0.80 | 0.76 ok | 3.9 |
| P8 | [+5, +22] | +16.52 | 17 | +3.02 | 0.85 ok | 1.4 |

Mean interval score 16.1. Median absolute median error 1.68 $/game.

No interval trips the 4× rule. The comparable pilot (Option A, 2 seeds) has t(1) intervals whose full widths are
13–90 $/game, so 4× that is a loose bar here. Against the confirm's own 95% CIs the sealed intervals are 1.4–3.9×
wider, which is the sharpness gap the review named.

## 4. Going forward (policy, Demis 2026-12-16)

`scripts/tracker_hygiene.py` (pure, tested in `tests/test_tracker_hygiene.py`):

- `width_check`: a 90% interval wider than 4× its comparable pilot CI full width is **flagged, never rejected**. It
  needs a one-line reason (`flagged_needs_reason` until it has one) and is scored at resolution like any other.
  When there is no comparable pilot the status is `no_pilot`, so the gap is recorded.
- `score_predictions`: interval score and median error beside hit or miss. It marks an assumed level or an implied
  median.
- `find_sibling_duplicates`: identical metric vectors across sibling runs are flagged as `suspicious`. A tie
  documented with a reason is `documented_tie`. Runs never fail on this.
- `split_job_metrics`: job aggregates go on the parent only. A child carrying a parent key raises.
- `check_commit`: a new research run with an unknown or dirty commit raises. Backfills and exploratory runs get
  a warning instead. Wired into `neon_e1_voi._SimpleRSRun`.

Shared-platform gaps (tracker accepts copied aggregates, rsrun accepts `unknown` commits) go to Demis.

# T-7585: opponent-pool randomisation and run-length ablation (sealed 2026-12-17, before any run)

Follow-up to Feynman's 17 Dec review (ticket T-7585, Elad, coordinator Geoff). Nothing in this file has been run.
No new run of either study exists when this commit is made.

## Held-out audit: what is already done

The non-RL belief-plugin bound is done and is not rerun here (T-7569, Douglas, `results/t7569/RESULT.md` on
branch `saved/douglas/t7569-oracle-plugin-2026-12-16`). On T_heldout the fixed FairValue trader given the true goal
suit earns +58.05 ± 1.30 $/game over its hand prior. With the best transferable belief (the domain-randomised
encoder, +0.27 bits) it earns +0.84 ± 0.52. So a perfect read is worth about $58 a game there, and today's read
recovers about 1.4% of it. The open question is whether RL training can close part of that gap, which is what
study A asks.

## Study A: opponent-pool randomisation during RL training, tested on T_heldout

Hypothesis. The frozen-encoder arms collapse on T_heldout partly because the policy only ever trained against the
T_clean trio. Training against the broad domain-randomised pool should make both the policy and its belief use more
robust there.

Arms (new runs, 16). base_cc and slot_dr, width 512, seeds 301–308, 1000 updates, 64 envs, p_sp 0, batched
opponents on. Training seats come from `--heur-pool dr`: each seat is from the T_clean trio with probability 0.3,
else uniform over the 18-agent DR pool in `figgie/rl/train.py` (`DR_POOL`, the same distribution
`scripts/unseen_adapt.py` fit the DR encoder on). The pool holds no T_heldout-only agent (PotMM, TheHoarder), no
ValueMM-family quoter and no T_eval quoter, checked by `tests/test_t7585_pool.py`. AdaptiveMM is in the pool, as in
every earlier pool, so T_heldout stays two-thirds unseen. Both arms start from the same tclean BC net as their
existing counterparts (`--init-pool tclean`). slot_dr reads `results/unseen_adapt/encoders/dr.pt`.

Comparators (existing, not rerun). base_cc h512 s301–308 from the T-5894 confirm (commit 8f4acea) and slot_dr h512
s301–308 from unseen_adapt Stage B (f13816c). Both trained on the tclean pool with the same recipe.

Eval. T_heldout (primary), T_clean_rs, T_clean, T_eval. 1000 deals each from the confirm block (600k + 10k·(seed mod
100)), the same deals as the comparators, so every contrast is paired deal by deal within a seed.

## Study B: run-length ablation, 2000 vs 1000 updates

Hypothesis. The T-5894 arm gaps are not an artefact of stopping at 1000 updates. Training profit was still rising
at update 1000 in every arm (last-300-update slope, h128, 8 seeds, per 1000 updates: base_cc +9.1, slot +6.8,
m2 +10.5, oracle +40.5), so longer runs raise every arm. The question is whether the gaps between arms move.

Cost check. It is cheap enough. h128 is the faster width (107–131 min per 1000 updates on the confirm hosts). 16
runs of 2000 updates is about 70 GPU-hours, roughly 10 h of wall clock at 16 concurrent on one A800, at $0.

Arms (new runs, 16). base_cc, slot_pool, m2_pool, oracle, width 128, seeds 301–304, 2000 updates, otherwise the
sealed T-5894 recipe (64 envs, p_sp 0, `--heur-pool tclean`, pool_quotes_trades encoder). Each run trains from the
BC init, not from the 1000-update checkpoint.

Comparators (existing). The same arm, width and seed at 1000 updates from the T-5894 confirm. Eval on the same
confirm-block deals, T_clean_rs primary.

## Analysis (fixed now)

The unit is the seed. Per seed, take the mean over the 1000 shared deals of the paired per-deal difference. Each
interval below is a 90% t interval over seeds (8 seeds in A, 4 in B). For study B's gap contrasts the per-seed value
is (arm − base_cc at 2000) − (arm − base_cc at 1000). Scoring: Winkler interval score at α = 0.1 (width, plus
20 × the miss distance when the observed mean falls outside) and the error of the stated median. A script that only
reads `result.json` files will be committed before any result is opened.

## Sealed predictions

Each prediction is for the observed seed-mean of the contrast. Pilot CI is the full width of the 90% t interval of
the named existing estimate. Ratio is sealed width over pilot CI width. A ratio above 4 is flagged.

| id | contrast (table) | median | 90% interval | width | pilot (90% t CI) | pilot width | ratio |
|---|---|---|---|---|---|---|---|
| A1 | base_cc[dr] − base_cc[tclean] (T_heldout) | +1.0 | [−2.5, +4.5] | 7.0 | slot_pool − base_cc T_heldout h512, +0.12 ± 1.94 (noise scale of a paired same-seed contrast) | 3.88 | 1.8 |
| A2 | slot_dr[dr] − slot_dr[tclean] (T_heldout) | +1.0 | [−2.5, +4.5] | 7.0 | slot_dr − slot_pool T_heldout h512, +1.94 ± 1.24 | 2.48 | 2.8 |
| A3 | slot_dr[dr] − base_cc[dr] (T_heldout) | +2.0 | [−1.5, +5.5] | 7.0 | slot_dr − base_cc T_heldout h512 (tclean pool), +2.06 ± 1.97 | 3.94 | 1.8 |
| A4 | base_cc[dr] − base_cc[tclean] (T_clean_rs) | −1.5 | [−6.0, +3.0] | 9.0 | slot_dr − slot_pool T_clean_rs h512, +3.67 ± 3.09 | 6.18 | 1.5 |
| B1 | base_cc 2000 − 1000 (T_clean_rs) | +3.0 | [−2.0, +8.0] | 10.0 | base_cc h128 training slope per 1000 updates, +9.1 ± 4.0 | 8.04 | 1.2 |
| B2 | slot_pool 2000 − 1000 (T_clean_rs) | +2.0 | [−4.0, +8.0] | 12.0 | slot_pool h128 slope, +6.8 ± 5.8 | 11.62 | 1.0 |
| B3 | m2_pool 2000 − 1000 (T_clean_rs) | +4.0 | [−5.0, +13.0] | 18.0 | m2_pool h128 slope, +10.5 ± 9.6 | 19.16 | 0.9 |
| B4 | oracle 2000 − 1000 (T_clean_rs) | +18.0 | [+6.0, +30.0] | 24.0 | oracle h128 slope, +40.5 ± 7.2 | 14.30 | 1.7 |
| B5 | change in slot_pool − base_cc gap (T_clean_rs) | −1.0 | [−8.0, +6.0] | 14.0 | slot and base_cc slope CIs in quadrature | 14.11 | 1.0 |
| B6 | change in m2_pool − base_cc gap (T_clean_rs) | +1.0 | [−9.0, +11.0] | 20.0 | m2 and base_cc slope CIs in quadrature | 20.77 | 1.0 |

No interval is wider than 4× its pilot CI, so none is flagged. The study B medians sit well below the linear slope
because training curves bend down and training profit is on the tclean training table, not T_clean_rs. That shrink
is a judgement, not a measurement. A1 has no direct pilot, because base_cc has never trained on the DR pool, so its
pilot is the noise scale of a paired T_heldout contrast at the same width.

## Decision rules

A. If the A3 interval (90% t over 8 seeds) lies above 0, report that a policy trained on the randomised pool with
the DR encoder beats card-counting PPO on T_heldout. If A1 includes 0, report that pool randomisation alone does not
help base_cc there. If A4 lies below 0, report the in-distribution cost.

B. If the B5 and B6 intervals both include 0, report that the T-5894 arm gaps hold at 2000 updates. If either
excludes 0, report the T-5894 gap as specific to 1000 updates. If B4 excludes 0 but B1 does not, report that only
the oracle was still learning.

## Provenance and gates

The runner refuses a dirty or unpushed commit and stamps the commit it starts on, one commit per study. Before the
first run the box runs `pytest tests/test_t7585_pool.py tests/test_t5894_prov.py`. Preempted or failed runs are
relaunched unchanged. All runs on $0 compute only, never on wsl2. The encoder and BC checkpoints are not in git and
must be present on the box (`results/unseen_adapt/encoders/dr.pt`, `checkpoints/t5894/bc_h{128,512}_tclean.pt`).

---

# Amendment 1 (2026-12-18, after launch, before any result was opened by the author)

Requested by Geoff from a review by Feynman that Demis backs. Everything above this line is the original text,
unchanged. Where the two differ, this section governs the analysis and the original analysis is still reported.

## Status when this was written

This amendment was written after the runs started. The grid was launched on tsinghua-gpu from commit 91d1a92 and
reported as running by Daniel (Ops) at 2026-12-18 03:27 UTC. He gave a rough estimate of 12 to 16 hours for all 32
runs, so some runs had probably finished by the time of writing (about 14:20 UTC).

Elad, who wrote this amendment, had opened no result file, training log or profit number from any of the 32 runs. The
folder on wsl2 that finished runs copy to (`~/scratch/2026-12-17/t7585/`) was empty at 14:14 UTC, with a last change at
02:56 UTC. The scorer had only been run on synthetic files.

Not yet confirmed: the runner prints training profit every 50 updates and each run's mean $/game at the end, so whoever
watches the job could have seen numbers. Daniel was asked at about 14:09 UTC who has seen any, which runs are done, and
to stop anyone reading them. His answer will be appended below with its time. If anyone who shaped this amendment saw a
result before it was pushed, every amended analysis is exploratory. The margins, the block and the rules below
were computed only from the saved T-5894 and unseen_adapt results.

## 1. Study B rule: a margin replaces "both intervals include 0"

The original rule read "includes 0" as "the gaps hold". A wide interval includes 0 whatever the truth is, so that rule
could not fail for lack of data. It is replaced.

The margin is one third of the arm's 1000-update gap over base_cc on T_clean_rs at h128, over the 8 confirm seeds.

| id | arm | 1000-update gap (90% t) | seed SD | margin |
|---|---|---|---|---|
| B5 | slot_pool | +7.51 ± 1.91 | 2.85 | ±2.50 |
| B6 | m2_pool | +13.49 ± 3.05 | 4.55 | ±4.50 |

Each arm gets its own verdict from the 90% interval of its gap change. "Holds" needs the interval wholly inside the
margin. "Changed" needs it wholly outside, all above or all below. Anything else is UNRESOLVED. The margins are fixed at
these numbers and do not move with the new data. Seeds 301–304 alone give gaps of +6.58 and +11.83 (thirds 2.19 and
3.94). The 8-seed gap is used because it is the better estimate.

Study B will probably end UNRESOLVED, and no seeds are added. The seed SD of a gap change is not known. Two guesses
bracket it: equal to the seed SD of the gap itself, or √2 times that, which is the case of two unrelated runs.

| arm | margin | 90% half-width, 4 seeds, 1000 deals | 4 seeds, 4000 deals | 8 seeds, 1000 deals |
|---|---|---|---|---|
| slot_pool | 2.50 | 3.4 to 4.8 | 2.6 to 3.7 | 1.9 to 2.7 |
| m2_pool | 4.50 | 5.4 to 7.6 | 4.8 to 6.8 | 3.0 to 4.3 |

"Holds" is out of reach in every four-seed cell, even when the true change is 0, unless the within-run comparison in
item 2 has a smaller seed SD than both guesses. It needs an SD below 2.12 for slot_pool and 3.82 for m2_pool. The
4000-deal column removes the deal noise measured on the confirm deals (2.1 and 2.4 $/game per seed at 1000 deals).

Two other original rules read a null the same way and are changed too. If the A1 interval includes 0, the report says the
effect of pool randomisation on base_cc is unresolved and gives the interval. It does not say that randomisation does not
help. "B4 excludes 0 but B1 does not" no longer supports "only the oracle was still learning". Both are reported as
estimates.

## 2. Run length: update 1000 against update 2000 of the same run

Primary contrast for B1 to B6: `final.pt` (update 2000) minus `snap_mid.pt` (update 1000) of the same run, on the same
deals. The original comparison with the separate T-5894 runs is secondary.

The stand-in was checked in `train_arm_seed` (`scripts/neon_e2b_train_eval.py`) at 91d1a92. `updates` sets the loop's
end, the moment `snap_mid.pt` is written (update 1000 of 2000), the last `latest.pt` save, log lines and metadata. It
enters nothing else. The learning rate (2.5e-4), entropy weight, clip range, lift bonus and discount are constants. No
schedule reads the update number. The snapshot pool starts at update 50 and adds a member every 20 updates, neither of
which depends on the total, and with p_sp 0 no pool member is ever seated. Writing the snapshot draws no random numbers. So the
first 1000 updates of a 2000-update run follow the recipe of a 1000-update run. They are not a bit-for-bit repeat of
the T-5894 run of the same seed, because the process count, hardware and GPU arithmetic differ.

The predictions B1 to B6 keep their sealed medians and intervals, since the quantity predicted is the same.

## 3. A3 is exploratory

The predicted A3 effect is +2.0 and its pilot 90% half-width is 1.97, so the design had little chance of separating the
effect from 0. The pilot is also the same contrast on the same seeds and deals with the other pool. A3 is reported as exploratory
whatever it shows, and the original A3 decision rule supports no confirmatory claim.

## 4. Interval levels

T-5894 and unseen_adapt report 95% t intervals. This seal uses 90%. The T-7585 brief asked for 90% prediction intervals,
and the same level was then used for the confidence intervals. No reason for leaving the 95% level was recorded. Every
contrast is reported at both levels. The study B verdict uses 90%, as stated above.

## 5. Fresh evaluation block

Primary evaluation for every arm, new runs and saved comparators alike: deals 1_100_000 + 10_000·(seed mod 100) onward,
4000 per seed. Seeds 301–308 use 1,110,000–1,113,999 up to 1,180,000–1,183,999. A search of every branch of
figgie-rl-neon found no earlier use of a deal number above 1,000,000. The highest is the whitebox fit block, which
starts at 980,000 for seed 308. The
engine seeds (1,000,000 + deal) and the opponent seeds (10·deal + seat) do not overlap earlier ones either.

Width 512 runs are evaluated on T_heldout and T_clean_rs where a contrast needs them, and width 128 runs on T_clean_rs.
The sealed medians and intervals are scored on this block first. The originally sealed analysis on the 600k block is
still run and reported, labelled development evidence, because T-5894, the zero-shot encoder swap, Stage B and the
whitebox study have all opened those deals. The margins in item 1 come from the 600k block.

Evaluation code: `scripts/t7585_fresh_eval.py`. It prints no profits. The trained weights were chosen without this block,
but the predictions were written knowing the comparators' 600k results.

## 6. Reused comparators and hosts

The comparators are not new training runs. Their trained weights are reused, so a lucky or unlucky comparator seed
carries into every contrast that uses it, and a fresh evaluation block does not remove that.

- base_cc h512 (A1 and A4): seeds 301, 303, 305 and 307 trained on Vast RTX 3090s with torch 2.6.0, and 302, 304, 306
  and 308 on the A800 server with torch 2.5.1. This matches `CONFIRM_RESULT.md` and each result's provenance.
- slot_dr h512 (A2): all 8 seeds trained on the A800 server with torch 2.5.1, at commit e705ff8. The original text names
  f13816c, which is the commit that stored the results.
- h128 (secondary study B contrast): among seeds 301–304, only base_cc and oracle at seed 301 ran on Vast. So the
  seed 301 gaps for slot_pool and m2_pool there mix hosts. The primary within-run contrast does not.

The new runs are all on the A800 server, so A1 and A4 mix a pool effect with a host difference on four seeds. Sensitivity
check: A1 and A4 again on seeds 302, 304, 306 and 308 only, beside the 8-seed result. With 4 seeds it can show a
large host effect and cannot rule out a small one.

## 7. Scorer

`scripts/t7585_score.py` refuses the whole analysis, and prints no number, if any file's arm, hidden, seed, updates,
envs, steps, p_sp, heur_pool, init_pool, deals, block or commit differs from the sealed recipe. New runs must carry
commit 91d1a92, which differs from the seal f0e2f5e only by the first scorer. A field absent from result.json is read from
the run's recorded config and refused if it is in neither. One exception: the saved comparators never recorded init_pool,
because the option did not exist. Its value comes from `results/t7585/comparator_recipe.json`, which cites the line of
code at each commit that fixes it. That file is never used for a new run.

## Correction to Amendment 1, item 5 (2026-12-18, after approval, before any result was opened)

Item 5 says no earlier study used a deal number above 1,000,000. That is wrong, and the approved text is left as it was.
The search pattern missed numbers that start with 2. T-7569 (`scripts/t7569_oracle_plugin.py`) used deals
2,010,000–2,080,999, and its pilot used 2,110,000–2,110,199.

The block is unchanged because nothing overlaps. Its deals end at 1,183,999 and its engine seeds at 2,183,999, while
T-7569's engine seeds start at 3,010,000. Its opponent seeds run from 11,100,000 to 11,839,993, and T-7569's start at
20,100,000. A wider search over the scripts of every branch found no other study above 1,000,000.

## Deviation: 24 runs trained with the wrong self-play share (2026-12-19, before any result was opened by the author)

This prereg fixes p_sp 0 for both studies. The runner's default is 0.3, and the launch script did not pass `--p-sp`.
Daniel (Ops), who launched the grid, found this and reported it in a message that Elad read at about 07:57 UTC on 2026-12-19. All 24
finished runs record p_sp 0.3: the 16 h512 runs of study A, and base_cc and oracle at h128 for seeds 301–304.

The original seal (f0e2f5e, 2026-12-17) fixes the value in two places, quoted here:

- Line 21, study A: "Arms (new runs, 16). base_cc and slot_dr, width 512, seeds 301–308, 1000 updates, 64 envs, p_sp 0,
  batched".
- Line 45, study B: "sealed T-5894 recipe (64 envs, p_sp 0, `--heur-pool tclean`, pool_quotes_trades encoder)."

The other 8 runs (slot_pool and m2_pool at h128, seeds 301–304) failed because their encoder file was missing on the
box. Daniel has since copied it there and reports sha256 24999df8019a99a3af3ae3e84deaa1a190843fc453e1f96c96a0c4ee161d6639,
which matches the copy on wsl2.

Decision, made without seeing a result:

- All 24 are rerun at p_sp 0 and the 8 are launched at p_sp 0, from commit 91d1a92, each into a new empty folder.
  Seeds, arms, updates, deals, margins and rules do not change.
- The 24 runs at 0.3 are void for this prereg. The comparators trained at p_sp 0, and item 2 of Amendment 1 also relies
  on p_sp 0. The scorer already refuses a file with any other value.
- They are kept in a separate folder and stay unopened until the sealed analysis has been scored. Any later use is a
  separate exploratory analysis.

Two provenance steps were also missed in the first launch. Only `tests/test_t7585_pool.py` was run, not
`tests/test_t5894_prov.py`, and the runs used `--allow-unpushed` because the box copy has no git folder. The relaunch
runs both test files and uses a `PROVENANCE.json` that passes the runner's own check, without that flag.

The relaunch also passes `--batched on` for every run. The first launch left it on auto, which is off at h128. The six
T-5894 h128 comparators on wsl2 recorded it on, and study B keeps the T-5894 recipe. The two paths are tested to play
the same (`tests/test_remote_opp.py`), so this matches the recipe and is not expected to change results.

## Who has seen a result (Daniel's answer, read by Elad at about 08:03 UTC on 2026-12-19)

Daniel's answer, given without any number:

- Daniel saw training output from one run. At about 03:03 UTC on 2026-12-18 Daniel printed the end of the training log of
  base_cc h512 seed 301, which showed training profit, win rate and reward at about updates 27–28 of 1000.
- Between 02:57 and 02:59 UTC that day Daniel saw the evaluation summary of a smoke run (slot_dr h512, seed 999, 2 updates,
  8 deals), which is not one of the 32 and was deleted.
- Daniel displayed no evaluation result from the 24 runs. On 2026-12-19 at about 08:02 UTC Daniel's script loaded their
  result files in full and printed only config fields.
- Daniel sent no number to anyone, before or after Amendment 1 was pushed (792a1ef, 14:19 UTC on 2026-12-18). Daniel knows of
  nobody else who saw one but can't rule it out, because both outputs are in Daniel's chat transcript, which other agents can
  open.
- The Compute lead told Daniel it had opened oracle h128 seed 301 and two failure logs. Daniel does not know whether it
  saw a profit number and has asked it to say so here.

Everything above concerns the 24 void runs and a smoke run. The 32 runs that will be scored had not started when this
was written.

Geoff's rule of 2026-12-18: if Daniel only saw numbers and passed none on, the labels stay. On this answer they stay. Two
confirmations are still open and will be added here before scoring: what the Compute lead saw, and that Geoff, Demis and
Feynman, who shaped the amendment, had seen no number from these runs. If any of them had, every amended analysis
becomes exploratory.

Further answers, added 2026-12-19:

- Compute lead: saw no training or evaluation profit number from the 24 runs and passed none on. Its one look at the run
  folders, at 07:53 UTC on 2026-12-19, listed file names, sizes and times, error lines from logs, and the launch script.
  It opened no result or metrics file, and says "opened" was loose wording. Basis: a keyword search of its transcript.
- Geoff: saw no T-7585 profit number before Amendment 1. Basis: a search of Geoff's transcript up to 14:19 UTC on 2026-12-18.
- Feynman: a scheduled reviewer with no chat found to ask. The review that led to Amendment 1 is dated 13:54 UTC on
  2026-12-18 and says of T-7585: "I found no runs for it yet". That is a statement from the time, not a new confirmation.
  Its saved prompt never mentions T-7585. Its record shows 56 read-only tool calls but not which files they opened, and
  no transcript was found. The sync folder on wsl2, where it ran, was still empty at 14:14 UTC that day.
- Demis: had seen no profit number from the 32 runs or their smoke runs before 14:19 UTC on 2026-12-18. Basis: memory and a
  transcript search for T-7585. Demis did know the earlier pilot and comparator results, which Feynman's review quotes, when
  approving the changes. So the amendment was made knowing those, as its margins already show.

## Relaunch (2026-12-19)

All 32 runs started again at 08:13 UTC by Daniel's report, 8 at a time on one A800, in the new folder
`results/t7585/runs_psp0`. Elad checked Daniel's list of all 32 rows (arm, width, seed, updates, pool) against this
prereg, and it matches. The first 8 runs recorded p_sp 0.0, 64 envs, 256 steps and commit 91d1a92. Batched opponents and
the init pool are recorded only when a run ends. Until then the evidence is the command line, which sets `--batched on`
and `--init-pool tclean`. Batched on is also what the sealed T-5894 design states (`CONFIRM_DESIGN.md` line 72 at 8f4acea).

## Final exposure classification before scoring (2026-12-22)

Feynman exposure remains unconfirmed. Treat all Amendment 1 analyses as exploratory, overriding the generic sealed labels printed by the scorer. The original 600k analysis is development evidence. No rerun outcomes have been inspected by Elad.

# T-7799: does training PPO against diverse opponents fix the Unseen gap? (sealed 2026-12-23, before any new run)

## Question

The paper's frozen-encoder agents lose their edge on Unseen opponents. T-7585 showed that training Valuation Slots on
the randomised heuristic pool lowered Unseen profit by 2.31 [1.52, 3.10] (90%, exploratory, a different deal block).
This study adds historical policy checkpoints to that pool and covers the Belief Hypernetwork.

## Cells

h512, seeds 301-308, 1000 updates, 64 envs, DR belief encoder (`results/unseen_adapt/encoders/dr.pt`), BC init from the
matched-pool net. Arms: slot_dr (Valuation Slots), m2_dr (Belief Hypernetwork).

| cond | training seats | slot_dr | m2_dr |
|---|---|---|---|
| matched | T_clean trio | existing, unseen_adapt Stage B | existing, unseen_adapt Stage B |
| dr | `--heur-pool dr`, p_sp 0 | existing, T-7585 | **new** |
| fcp | `--heur-pool dr`, p_sp 0.3 (prioritised own past snapshots) | existing, T-7585 void runs | **new** |

The T-7585 void runs were set aside only because their self-play share broke that study's seal. Their profits were never
opened or scored by this study's author (only config fields were read before this seal). The 16 new runs use the same
commit, 91d1a92, and the same command apart from seed, p_sp and output folder:

    python scripts/t5894_ladder.py run --arm m2_dr --hidden 512 --seed S --updates 1000 --heur-pool dr \
      --init-pool tclean --p-sp {0|0.3} --batched on --block pilot --eval-deals 50 --out RUNS/{dr|fcp}

No held-out agent (PotMM, TheHoarder) is in the pool (`tests/test_t7585_pool.py`). The snapshots are the learner's own
past networks. AdaptiveMM sits in every pool and in Unseen, so Unseen is two-thirds unseen.

## Analysis

Score once, when all 48 checkpoints are evaluated, on deals 2,810,000 + 10,000 (seed - 301): 1000 Matched (T_clean_rs),
1000 Legacy (T_eval), 4000 Unseen (T_heldout). The unit is the seed: mean paired profit difference over shared deals,
95% t interval over 8 seeds. Code: `scripts/fcp_core.py`, `scripts/fcp_eval.py`, `scripts/fcp_score.py`.

Primary: fcp minus matched on Unseen, for each arm. "Fixes the gap" for an arm needs that interval wholly above 0.
An interval wholly below 0 is reported as harm. Anything else is unresolved. No multiplicity correction: two primaries,
each reported by itself. All other contrasts are secondary.

Forecasts (median and 90% interval, scored by Winkler at 0.1 and median error) are in `predictions.json`.

## Caveats, fixed in advance

1. "FCP" here is prioritised own-history snapshots (PFSP), not an independently trained partner population as in
   Strouse et al.
2. The reused runs trained on an A800 (torch 2.5.1). The new m2_dr runs train on a rented box, so m2 contrasts against
   matched mix in any host effect. m2 fcp minus dr compares two new runs and is free of it.

## Deviation 1 (2026-12-23, recorded before any evaluation or scoring)

Job 1342ecb3 ran the 16 new trainings concurrently on one RTX 4090 (24 GB). Four died of CUDA out-of-memory:
`dr` seed 301 and `fcp` seeds 301, 304 and 308 (all Belief Hypernetwork). The smoke test had measured 12.6 GiB
at 6 updates, and GPU memory grew as training went on. The job script then stopped before any evaluation.

The four are resumed from their last `latest.pt` (saved every 50 updates: model, optimizer, opponent pool and RNG
states) on a second rented box with at most 4 trainings sharing the GPU. The recipe, seeds, evaluator checks,
scorer and test block are unchanged. Two things differ from an uninterrupted run: game environments and the
opponent server restart from their seeds at the resumed update, and the later updates run on a different host.
`fcp_eval.py` gained `--ready` so finished checkpoints can be evaluated while the four train. The scoring math
is unchanged.

## Deviation 2 (2026-12-23 17:35Z, recorded before any evaluation result exists and before any score is seen)

The follow-up box (2b056d01) is too slow to finish: its 48 evaluation processes starve the four resumed
trainings (82-200 s per update against 13 s) and no evaluation cell had landed after 45 minutes. It keeps
running for its evaluations. A second box will take the four resumes again from the newest synced `latest.pt`,
with 16 cores reserved for them.

- Which copy counts: the four resumed runs from the second box. Whatever 2b056d01 produces for those four
  (checkpoints or evaluations) is discarded unread.
- Order: the second box takes the 44 other cells from the end of the list, opposite to 2b056d01, then each
  resumed run's cell as its training finishes. If a cell is evaluated twice, the first result to reach wsl2 counts.
- A cell or seed that is never evaluated is reported as missing, not dropped. The sealed scorer refuses fewer than 48.

Addendum (17:55Z): 2b056d01 is stopped, with zero evaluation cells landed and no score seen. The likely reason,
not proven, is that the host gave far less CPU than the 61 cores it reported (training 13 → 185 s per update at
load 67). The second box therefore runs the whole job (all 48 cells), first times the real evaluator on
development deals at 8 and 48 processes, and exits if 48 give under 4 times the 8-process rate or the implied
evaluation takes over 4.5 h.

Deviation 3 (18:20Z): the second box failed its CPU check (8 processes 11.5 deals/s, 48 processes 13.5, no cgroup
throttling) and exited before any training or evaluation. No score has been seen. The work is split across two
smaller boxes with no shared cell. Box a resumes fcp s304 and dr s301; box b resumes fcp s308 and fcp s301. Each box
evaluates its two resumed runs and every second one of the other 44 cells (box a the even positions, box b the odd).
The CPU check now times a fixed window after loading and requires 10 deals/s. The sealed scorer runs unchanged on
wsl2 over the 48 result files (aggregation only). Cells not done by 06:00Z Dec 24 are reported missing.

Deviation 4 (20:10Z): pushing checkpoints to the boxes ran at 38 KB/s (the hop to the rented host) and box b failed
its 16-core guard, so both splits of deviation 3 were stopped before any training or evaluation. No score has been
seen. All data now goes up with the job, and the 48 cells are split with no overlap:
box C resumes fcp m2 s304 and evaluates it, matched m2 s301 and slot s301 under matched, dr and fcp (5 cells);
box D evaluates matched m2 s302-308 and fcp m2 s302, s303, s305-307 (12 cells);
tsinghua-gpu resumes fcp m2 s301, s308 and dr m2 s301 and evaluates the other 31 cells, after a parity check.
The core guard is 14, the CPU check keeps 10 deals/s. Cells not done by 06:00Z Dec 24 are reported missing.

Deviation 5 (20:25Z): stopping boxes a and b freed money for a third box. Box E (eval only) takes 14 of the 31 cells
planned for tsinghua-gpu: m2 dr s302-308 and slot dr s302-308. tsinghua-gpu keeps the other 14 finished cells (slot
matched s302-308, slot fcp s302-308) and the 3 resumes. No score has been seen.

Deviation 6 (20:58Z): no paid box is left (two never booted, one failed the CPU check). All 48 evaluations and the 4
resumes run on tsinghua-gpu (A800 80 GB, torch 2.6.0+cu124), the primary-contrast m2 matched and fcp cells first. The
4 resumed m2 runs therefore continue on another host and card (A800 card 0, from 4090 checkpoints): fcp s304 from
update 150 and fcp s308 from 250 now, fcp s301 and dr s301 from 400 later, one at a time. They share the card and the
group's 16 cores with other jobs and may be paused. Cells not done by 06:00Z Dec 24 are reported missing. No score
has been seen.

Deviation 7 (2026-12-23 21:19Z, 0 of 48 cells finished, no score seen). The group core limit on tsinghua-gpu rose from 16 to 32 until 08:00Z. The paused evaluation job was stopped and relaunched (12 h lease) with 8 processes, read from a file between cells so it can rise to 12 and 20, and the parity check is run again. A new watcher holds the group at 32 cores or below and load below 80, pausing the evaluation first. This replaces the staggered-start and 16-core rules used from 21:00Z.

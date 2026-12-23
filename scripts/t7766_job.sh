#!/bin/bash
# T-7766 on the box, from the synced workdir. BASES=<dir with {slot_pool,m2_pool}_h512_s*/final.pt> OUT=<results dir>
#   MODE=smoke                  tiny pass through every step, then 6 full-size updates to time. Writes to $OUT/smoke
#   MODE=gate                   goal-blind placebo gate for the 8 seeds, exits 3 unless it passes. Run before any training
#   MODE=run SEEDS="301 302"    whole seed blocks in order: 4 trainings per seed, then its 6 evals. J trainings at a time with P workers
#                               each, then EJ evals (default J). P does not change results: every environment has its own seed
# Rerunning a command resumes it. A seed block must stay on one machine.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BASES:?}" "${OUT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FIGGIE_RSRUN=1
J="${J:-4}"; R="python scripts/t7766_run.py"; C="--bases $BASES"
ARMS="gated ungated gated_placebo gated_temper"
mkdir -p "$OUT/logs"
case "${MODE:?}" in
smoke)
  S="$OUT/smoke"
  for a in $ARMS; do $R train --arm "$a" --seed 301 $C --out "$S" --smoke; $R eval --model "$a" --seed 301 $C --out "$S" --smoke; done
  for m in slot_pool m2_pool; do $R eval --model "$m" --seed 301 $C --out "$S" --smoke; done
  $R goalblind --seed 301 $C --out "$S" --smoke
  $R train --arm gated --seed 302 $C --out "$S" --smoke-updates 6
  tail -5 "$S/train/gated_s302/train_log.jsonl"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv ;;
gate)
  seq 301 308 | xargs -P "$J" -I{} sh -c "$R goalblind --seed {} $C --out '$OUT' > '$OUT/logs/goalblind_{}.log' 2>&1"
  python scripts/t7766_gate.py --runs "$OUT" ;;
run)
  [ "$(cat "$OUT/gate.outcome")" = pass ] || { echo "refusing: the placebo gate has not passed" >&2; exit 3; }
  for s in ${SEEDS:?}; do for a in $ARMS; do echo "$a $s"; done; done |
    xargs -P "$J" -L1 sh -c "$R train --arm \$0 --seed \$1 $C --out '$OUT' --procs ${P:-1} > '$OUT/logs/train_\$0_\$1.log' 2>&1"
  for s in ${SEEDS:?}; do for m in slot_pool m2_pool $ARMS; do echo "$m $s"; done; done |
    xargs -P "${EJ:-$J}" -L1 sh -c "$R eval --model \$0 --seed \$1 $C --out '$OUT' > '$OUT/logs/eval_\$0_\$1.log' 2>&1" ;;
esac
echo "$MODE done"

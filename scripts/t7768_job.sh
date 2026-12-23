#!/bin/bash
# T-7768 on the box, from the synced workdir, with checkpoints/t5894/bc_h512_tclean.pt in place.
# BASES=<dir with {slot_pool,m2_pool}_h512_s*/final.pt> OUT=<results dir>
#   MODE=smoke            tiny pass through every step, then 6 full-size updates to time. Writes to $OUT/smoke
#   MODE=train BLOCK=A    8 trainings, J at a time (A: Slots 301-304, B: Hypernet 301-304, C: Slots 305-308)
#   MODE=eval BLOCK=A     that block's evaluations and world-model checks. CPU only, EJ at a time with PROCS each
# Rerunning a command resumes it. Seed blocks may run on different machines. A block's evals need its trainings' OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BASES:?}" "${OUT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FIGGIE_RSRUN=1
J="${J:-4}"; EJ="${EJ:-4}"; PROCS="${PROCS:-4}"; R="python scripts/t7768_run.py"
mkdir -p "$OUT/logs"
case "${BLOCK:-A}" in
A) ARMS="slots_wm slots_wm_shuf"; MODELS="slot_pool $ARMS slots_wm_plan slots_wm_shuf_plan"; SEEDS="301 302 303 304" ;;
B) ARMS="hyper_wm hyper_wm_shuf"; MODELS="m2_pool $ARMS hyper_wm_plan"; SEEDS="301 302 303 304" ;;
C) ARMS="slots_wm slots_wm_shuf"; MODELS="slot_pool $ARMS slots_wm_plan slots_wm_shuf_plan"; SEEDS="305 306 307 308" ;;
*) echo "BLOCK must be A, B or C" >&2; exit 2 ;;
esac
grid() { for s in $SEEDS; do for x in $1; do echo "$x $s"; done; done; }
case "${MODE:?}" in
smoke)
  S="$OUT/smoke"
  for a in slots_wm slots_wm_shuf hyper_wm hyper_wm_shuf; do
    $R train --arm "$a" --seed 301 --out "$S" --smoke; $R wmcheck --arm "$a" --seed 301 --out "$S" --smoke; done
  for m in slot_pool m2_pool slots_wm slots_wm_shuf hyper_wm hyper_wm_shuf slots_wm_plan slots_wm_shuf_plan hyper_wm_plan; do
    $R eval --model "$m" --seed 301 --bases "$BASES" --out "$S" --smoke; done
  $R train --arm hyper_wm --seed 302 --out "$S" --smoke-updates 6 --procs "$PROCS"
  tail -6 "$S/train/hyper_wm_s302/train_log.jsonl"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv ;;
train)
  grid "$ARMS" | xargs -P "$J" -L1 sh -c "$R train --arm \$0 --seed \$1 --out '$OUT' --procs $PROCS > '$OUT/logs/train_\$0_\$1.log' 2>&1" ;;
eval)
  grid "$MODELS" | xargs -P "$EJ" -L1 sh -c "$R eval --model \$0 --seed \$1 --bases '$BASES' --out '$OUT' --procs $PROCS > '$OUT/logs/eval_\$0_\$1.log' 2>&1"
  grid "$ARMS" | xargs -P "$EJ" -L1 sh -c "$R wmcheck --arm \$0 --seed \$1 --out '$OUT' > '$OUT/logs/wmcheck_\$0_\$1.log' 2>&1" ;;
*) echo "MODE must be smoke, train or eval" >&2; exit 2 ;;
esac
echo "$MODE done"

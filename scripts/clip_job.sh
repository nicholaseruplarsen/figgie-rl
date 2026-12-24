#!/bin/bash
# One box's share of the grid, from the synced workdir. SEEDS="501 502 505" bash scripts/clip_job.sh (OUT defaults to out).
# SMOKE=1: the core tests, every cell tiny end to end, and 3 full-size updates to time. Rerunning resumes. Each run's
# eval follows its training, J runs at a time with P env workers each.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SEEDS:?}"
OUT="${OUT:-out}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FIGGIE_RSRUN=1
J="${J:-12}"
if [ -z "${P:-}" ]; then P=$(( $(nproc) / J )); [ "$P" -lt 1 ] && P=1; [ "$P" -gt 6 ] && P=6; fi
R="python scripts/clip_run.py"
python -c "import sys; sys.path.insert(0,'tests'); import test_clip_x_arch as t; [getattr(t,n)() for n in dir(t) if n.startswith('test_')]; print('core tests pass')"
if [ "${SMOKE:-0}" = 1 ]; then
  S="$OUT/smoke"
  for a in base_cc slot_pool m2_pool; do
    for c in 0.2 0.0125; do
      $R train --arch $a --clip $c --seed 501 --out "$S" --smoke --procs $P
      $R eval --arch $a --clip $c --seed 501 --out "$S" --smoke --procs $P
    done
  done
  $R train --arch m2_pool --clip 0.0125 --seed 502 --out "$S" --updates 3 --procs $P
  tail -2 "$S/train/m2_pool_c0p0125_s502/train_log.jsonl"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
  echo "smoke done"; exit 0
fi
mkdir -p "$OUT/logs"
for s in $SEEDS; do for a in base_cc slot_pool m2_pool; do for c in 0.2 0.0125; do echo "$a $c $s"; done; done; done |
  xargs -P "$J" -n 3 bash -c "n=\$0_\$1_\$2; $R train --arch \$0 --clip \$1 --seed \$2 --out '$OUT' --procs $P >> '$OUT/logs/train_'\$n.log 2>&1 && $R eval --arch \$0 --clip \$1 --seed \$2 --out '$OUT' --procs $P >> '$OUT/logs/eval_'\$n.log 2>&1"
echo "run done: $(ls "$OUT"/eval/*.json | wc -l) evals" | tee "$OUT/run.done"

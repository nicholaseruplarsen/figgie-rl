#!/bin/bash
# T-7767 on the box, from the synced workdir. OUT=<results dir on local disk>. PY defaults to python.
#   MODE=smoke              tiny pass through every step (CPU and GPU), then all 8 runs at once for 8 full-size updates
#   MODE=run                8 trainings to 6000 updates plus the follower that evaluates the interim. BY=<UTC time>
#   MODE=follow             only the follower (after training was paused)      MODE=final   the analysis at 6000
# All 8 runs share one OUT. Killing and rerunning the same command resumes, also on another machine after copying OUT.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FIGGIE_RSRUN=1
R="${PY:-python} scripts/t7767_run.py"; E="${EVAL_PROCS:-8}"; BY="${BY:-2026-12-23T06:00}"
ARMS="oracle m2_pool slot_pool base_cc"
mkdir -p "$OUT/logs"
case "${MODE:?}" in
smoke)
  S="$OUT/smoke"; T="$OUT/smoke_time"
  for a in $ARMS; do $R train --arm "$a" --seed 401 --out "$S" --smoke; done
  $R follow --out "$S" --smoke --procs 4
  pids=(); t0=$(date +%s)
  for s in 401 402; do for a in $ARMS; do $R train --arm "$a" --seed $s --out "$T" --smoke-updates 8 > "$OUT/logs/time_${a}_$s.log" 2>&1 & pids+=($!); done; done
  sleep 60; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv; free -g | sed -n 1,2p
  for p in "${pids[@]}"; do wait "$p"; done
  echo "8 runs x 8 updates: $(( $(date +%s) - t0 )) s with startup"
  for f in "$T"/train/*/train_log.jsonl; do echo "$(basename "$(dirname "$f")") $(tail -3 "$f" | grep -o '"sec": [0-9.]*' | tr '\n' ' ')"; done
  # resume check: continue one finished run from its latest.pt, as after a kill
  rm "$T/train/oracle_s401/final.pt" "$T/train/oracle_s401/result.json" "$T/train/oracle_s401/train_meta.json"
  $R train --arm oracle --seed 401 --out "$T" --smoke-updates 10 | grep resume
  [ "$(wc -l < "$T/train/oracle_s401/train_log.jsonl")" = 10 ] && echo "resume ok" ;;
run)
  pids=()
  for s in 401 402; do for a in $ARMS; do $R train --arm "$a" --seed $s --out "$OUT" >> "$OUT/logs/train_${a}_$s.log" 2>&1 & pids+=($!); done; done
  $R follow --out "$OUT" --procs "$E" --by "$BY" >> "$OUT/logs/follow.log" 2>&1 & pids+=($!)
  trap 'kill "${pids[@]}" 2>/dev/null || true' TERM INT
  bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
  [ $bad = 0 ] || { echo "a process failed or was stopped, see $OUT/logs" >&2; exit 1; } ;;
follow) $R follow --out "$OUT" --procs "$E" --by "$BY" ;;
final) $R follow --out "$OUT" --procs "$E" --final ;;
esac
echo "$MODE done"

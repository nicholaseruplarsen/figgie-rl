#!/bin/bash
# T-5894 confirm packed dispatcher (outside the sealed tree: the provenance hash covers figgie/**/*.py and scripts/*.py,
# so this file leaves the 8f4acea stamp intact). Runs every "ARM W SEED" line of RUNS K at a time, 3 CPUs each, then
# strips the .pt files the analysis doesn't need (keeps final.pt). SMOKE=1 (compute's pre-flight): two tiny runs only.
# Usage on the box: RUNS=runs_boxA.txt K=12 bash dispatch.sh      Results land in out/ (pass --results out).
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p out/logs
source ./envboot.sh
K=${K:-$(( $(nproc) / 3 ))}
LIST=${RUNS:?RUNS file}
if [ "${SMOKE:-0}" = 1 ]; then head -2 "$LIST" > /tmp/smoke_runs.txt; LIST=/tmp/smoke_runs.txt; K=2; fi
(i=0; while true; do g=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)
              echo "$(date -u +%T) $g" >> out/logs/gpu.log; uptime >> out/logs/load.log
              if [ $((i % 5)) = 0 ]; then
                echo "[mon $(date -u +%T)] gpu ${g:-n/a} | ram used/total MB $(free -m | awk '/Mem:/{print $3"/"$2}') | load $(cut -d' ' -f1 /proc/loadavg) | active $(pgrep -fc 't5894_ladder.py run') | done $(ls out/confirm_tclean/*/result.json 2>/dev/null | wc -l)"
              fi; i=$((i+1)); sleep 60; done) &
MON=$!
one() {
  set -- $1
  local a=$1 w=$2 s=$3 tag="$1_h$2_s$3" rd="out/confirm_tclean/$1_h$2_s$3"
  [ -f "$rd/result.json" ] && return 0
  for try in 1 2; do       # a retry starts from scratch: no latest.pt resume
    rm -rf "$rd"
    COMPUTE_CPUS=3 MODE=run P_SP=0 RBLOCK=confirm ARM=$a W=$w SEED=$s bash scripts/t5894_c01_job.sh \
      > "out/logs/$tag.try$try.log" 2>&1 && [ -f "$rd/result.json" ] && break
  done
  rm -f "$rd/init.pt" "$rd/snap_mid.pt" "$rd/latest.pt"
  [ -f "$rd/result.json" ] && echo "ok $tag" || echo "FAIL $tag"
}
export -f one
grep -v '^\s*$' "$LIST" | xargs -P "$K" -I{} bash -c 'one "{}"' | tee -a out/logs/dispatch.log
kill $MON 2>/dev/null
nexp=$(grep -cv '^\s*$' "$LIST"); nok=$(ls out/confirm_tclean/*/result.json 2>/dev/null | wc -l)
echo "results $nok/$nexp" | tee -a out/logs/dispatch.log
touch out/dispatch.done
[ "$nok" -ge "$nexp" ]

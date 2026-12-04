#!/bin/bash
# T-5894 confirm on rented Vast boxes (NOT run until Geoff's go with Compute's backend). 4 boxes x 28 runs (2 seeds each),
# 7 concurrent runs x 3 CPUs per box (Geoff's GO 12-03: 24-core/24 GB shape, $2.00 cap per box), sealed 8f4acea code + dispatch.sh outside the hashed tree.
# Budget: geoff lifetime remainder $8.47 -> --max-usd 2.1 per box (<= $8.40 total).
set -euo pipefail
P=~/scratch/2026-12-03/t5894-confirm/paid
for b in ${BOXES:-1 2 3 4}; do
  cd $P/box$b
  compute run --tenant geoff --tier paid --workdir . --data-class public --gpu ${GPU:-3090} --exclude-machine 136786 --vram 20 --cpus 24 --ram 40 \
    --hours ${HOURS:-7.5} --max-usd ${MAXUSD:-2.00} ${SMOKEREF:+--smoke-ref $SMOKEREF} --results out --done-marker out/dispatch.done \
    --expect 'out/confirm_tclean/*/result.json' \
    -- 'RUNS=runs.txt K=7 bash dispatch.sh' 2>&1 | tail -2
done

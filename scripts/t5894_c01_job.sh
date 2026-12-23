#!/bin/bash
# T-5894 matched-pool pilot on compute-01 (tenant geoff). The workdir is `git archive` of a pushed commit plus
# PROVENANCE.json, checkpoints/ppo_v2.pt, results/figment_evolved_params.json and (for MODE=run) the prep job's
# checkpoints/t5894/bc_h{128,512}_tclean.pt, so every arm and seed starts from the same BC file.
#   MODE=prep                         BC h128/h512 on the matched pool, binding encoder gate, BC-start evals
#   MODE=poolenc                      matched-pool encoder + placebo, gated on held-out matched-pool games
#   MODE=frag [SNAP= LABEL= BLOCK=]     frozen-encoder fragility stratified by k policy seats
#   MODE=run ARM=a W=128 SEED=201 [P_SP=0] [RBLOCK=pilot|confirm]     one PPO run (batched opponents on, heur pool tclean) + CRN eval
#   SMOKE=1: the same path with tiny sizes into the smoke copy.
set -euxo pipefail
cd "$(dirname "$0")/.."
OUT="$PWD/out"; mkdir -p "$OUT"
NCPU="${COMPUTE_CPUS:-3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
L="python scripts/t5894_ladder.py"
if [ "${SMOKE:-0}" = 1 ]; then
  UPD="--updates 2 --envs 8 --steps 32"; DEALS="--eval-deals 8"; GATE="--games 24"
  PENC="--train-games 24 --test-games 24 --epochs 1"
else
  UPD="--updates 1000"; DEALS="--eval-deals 1000"; GATE="--games 2000"; PENC=""
fi
if [ "$MODE" = prep ]; then
  for w in 128 512; do
    if [ "${SMOKE:-0}" = 1 ]; then
      python - "$w" <<'P'
import argparse, sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from figgie.rl import train as T
from t5894_ladder import bc_path
w = int(sys.argv[1]); out = bc_path(w, "tclean"); out.parent.mkdir(parents=True, exist_ok=True)
T.bc(argparse.Namespace(seed=0, episodes=4, epochs=1, lr=1e-3, lift_weight=15.0, batch=1, flow=True, recall=False,
                        encoder=None, feat=None, arch="gru", window=128, hidden=w, heur="tclean",
                        device="cuda" if torch.cuda.is_available() else "cpu", out=str(out)))
P
    else
      $L bc --hidden "$w" --heur-pool tclean
    fi
  done
  python scripts/t5894_pool_gate.py --out "$OUT/pool_gate" $GATE --workers "$NCPU"    # exits 3 on a failed gate
  for w in 128 512; do for s in 201 202; do
    $L bceval --hidden "$w" --seed "$s" --heur-pool tclean $DEALS --eval-procs "$NCPU" --out "$OUT/bc_start"
  done; done
  mkdir -p "$OUT/bc"; cp checkpoints/t5894/bc_h*_tclean.pt* "$OUT/bc/"
  touch "$OUT/prep.done"
elif [ "$MODE" = bcstart ]; then      # BC-init T_clean profits (the prep job stopped at the old gate before these)
  for w in 128 512; do for s in 201 202; do
    $L bceval --hidden "$w" --seed "$s" --heur-pool tclean $DEALS --eval-procs "$NCPU" --out "$OUT/bc_start"
  done; done
  touch "$OUT/bcstart.done"
elif [ "$MODE" = poolenc ]; then      # needs the prep BC h128 tclean ckpt in checkpoints/t5894; exits 3 on a failed gate
  python scripts/t5894_pool_enc.py --out "$OUT/pool_enc" $PENC --workers "$NCPU"
  touch "$OUT/poolenc.done"
elif [ "$MODE" = rescore ]; then      # needs out/pool_enc/encoders from the poolenc job and SNAP=<mid-run snapshot>
  python scripts/t5894_pool_enc.py --out "$OUT/pool_enc" --rescore "$SNAP" $PENC --workers "$NCPU"
  touch "$OUT/rescore.done"
elif [ "$MODE" = frag ]; then         # frozen-encoder fragility by k snapshot seats; SNAP/LABEL/BLOCK optional
  FG=""; [ "${SMOKE:-0}" = 1 ] && FG="--games 24"
  python scripts/t5894_enc_fragility.py ${SNAP:+--snap "$SNAP"} --label "${LABEL:-bc_h128}" --block "${BLOCK:-770000}" \
    --p-seat "${PSEAT:-0.5}" --compose "${COMPOSE:-iid}" $FG --workers "$NCPU" --out "$OUT/enc_fragility"
  touch "$OUT/frag_${LABEL:-bc_h128}.done"
elif [ "$MODE" = run ]; then
  $L run --arm "$ARM" --hidden "$W" --seed "$SEED" --batched on --heur-pool tclean --p-sp "${P_SP:-0.3}" $UPD $DEALS \
    --procs "$NCPU" --eval-procs "$NCPU" --block "${RBLOCK:-pilot}" --out "$OUT/${RBLOCK:-pilot}_tclean"
  rm -f "$OUT/${RBLOCK:-pilot}_tclean/${ARM}_h${W}_s${SEED}/latest.pt"
  touch "$OUT/run_${ARM}_h${W}_s${SEED}.done"
fi

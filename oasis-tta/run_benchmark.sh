#!/usr/bin/env bash
# Run METHODS x STREAMS on the continual missing-modality streams.
# Jobs are spread over GPUS, one job per GPU at a time; a job whose result
# table already exists is skipped.
#
#   GPUS="0 1 2 3" bash run_benchmark.sh
#   GPUS="0 1" METHODS="oasis source tent cotta" STREAMS="cross cross_x3" bash run_benchmark.sh
#   EXTRA="--no_hd95" bash run_benchmark.sh
set -u
cd "$(dirname "$0")"

GPUS=(${GPUS:-0})
METHODS=(${METHODS:-oasis source tent eata sar cotta come membn rotta deyo smart vptta pass testfit ttga vista tegda sictta grata drtta})
STREAMS=(${STREAMS:-ssa ped mets})
EXTRA=${EXTRA:-}
OUT=${OUT:-results}
mkdir -p "$OUT/logs"

TASKS=()
for m in "${METHODS[@]}"; do
  for s in "${STREAMS[@]}"; do
    [ -f "$OUT/${m}_${s}_table.csv" ] || TASKS+=("$m $s")
  done
done
echo "${#TASKS[@]} runs on GPUs ${GPUS[*]}; logs in $OUT/logs"

for i in "${!GPUS[@]}"; do
  (
    for ((t = i; t < ${#TASKS[@]}; t += ${#GPUS[@]})); do
      set -- ${TASKS[$t]}
      python run_tta.py --method "$1" --stream "$2" --device "cuda:${GPUS[$i]}" --out "$OUT" $EXTRA \
        > "$OUT/logs/${1}_${2}.log" 2>&1
      echo "[$(date +%H:%M:%S)] GPU ${GPUS[$i]} finished $1 / $2 (exit $?)"
    done
  ) &
done
wait

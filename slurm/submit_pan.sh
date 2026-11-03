#!/usr/bin/env bash
# Submit every training run of the proposal table (pan setting), then one eval
# job that starts when all of them have finished. Run on comps0:
#   bash slurm/submit_pan.sh [seed] [run ...]      (default: the proposal table)
# Eval rows are appended to $RUNS/pan_s<seed>/eval.csv, so later runs are
# compared paired with earlier ones.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
SEED=${1:-0}
RUNS_LIST=(temporal_det temporal_rec pixel_det pixel_rec
           long short single_2 single_4 single_8 burst4 flutter)
[ $# -gt 1 ] && RUNS_LIST=("${@:2}")
IDS=() DIRS=()
for name in "${RUNS_LIST[@]}"; do
    dir="$RUNS/pan_s$SEED/$name"
    IDS+=($(sbatch --parsable -J "$name-s$SEED" slurm/train.sbatch "configs/$name.yaml" \
            --run_dir "$dir" --set seed=$SEED))
    DIRS+=("$dir")
done
EVAL=$(sbatch --parsable --dependency=afterok:$(IFS=:; echo "${IDS[*]}") \
       slurm/eval.sbatch "$RUNS/pan_s$SEED/eval.csv" "${DIRS[@]}")
echo "train: ${IDS[*]}"
echo "eval:  $EVAL -> $RUNS/pan_s$SEED/eval.csv"

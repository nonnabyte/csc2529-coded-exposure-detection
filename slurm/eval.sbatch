#!/usr/bin/env bash
# Evaluate finished runs on the light x speed grid (pan setting, test split).
#   sbatch slurm/eval.sbatch $RUNS/eval_pan.csv $RUNS/temporal_det $RUNS/long ...
#SBATCH -J csc2529-eval
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode16      # its A4500 crashes on plain 7x7 convs (illegal memory access)
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh
OUT=$1; shift
python -m src.evaluate --out "$OUT" --runs "$@"

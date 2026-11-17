#!/usr/bin/env bash
# Evaluate finished runs; arguments go straight to src.evaluate, e.g.
#   sbatch slurm/eval.sbatch --out $RUNS/A_s0/J30_long/eval.csv --runs $RUNS/A_s0/J30_long
#SBATCH -J csc2529-eval
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode1,gpunode28   # 12 GB A2000s (v2 OOM); gpunode16 (crashes on 7x7 convs) is excluded by submit_grid.sh while it exists
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh
python -m src.evaluate "$@"

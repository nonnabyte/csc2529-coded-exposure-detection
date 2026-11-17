#!/usr/bin/env bash
# Week-1 gate: CPU tests + overfit one batch with the detection loss on a GPU.
#   sbatch slurm/test_gpu.sbatch [config]
#SBATCH -J csc2529-test
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode1,gpunode28   # 12 GB A2000s (v2 OOM); gpunode16 (crashes on 7x7 convs) is excluded by submit_grid.sh while it exists
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh
python -m pytest -q tests
python -m src.train --config "${1:-configs/temporal_det.yaml}" --overfit \
    --set train.steps=300 train.log_every=20 data.workers=4

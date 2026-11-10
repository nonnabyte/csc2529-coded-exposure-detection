#!/usr/bin/env bash
# PLAN_V2 Stage 3: simulator validation (RIFE speed, interpolation accuracy,
# NfS real-vs-synthetic blur, capture sheet). Output outside the repo checkout.
#   sbatch slurm/v2_checks.sbatch
#SBATCH -J v2-checks
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode16,gpunode1,gpunode28,gpunode7   # 16: A4500 crashes on 7x7 convs; 1, 28: 12 GB A2000s (v2 OOM); 7: GPU fault
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh
python scripts/v2_checks.py --argo "$DATA/argoverse_hd_960" --nfs "$DATA/nfs" --out "$P/results/v2_checks"

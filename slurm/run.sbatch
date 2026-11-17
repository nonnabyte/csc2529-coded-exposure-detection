#!/usr/bin/env bash
# Run any command from the repo on one GPU (diagnostics, Stage 5 checks), e.g.
#   sbatch -J probe slurm/run.sbatch python scripts/grad_probe.py --runs ... --out ...
# (sbatch --wrap runs /bin/sh, which has no `source`; use this instead.)
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode1,gpunode28   # 12 GB A2000s (v2 OOM); gpunode16 (crashes on 7x7 convs) is excluded by submit_grid.sh while it exists
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh
echo "job $SLURM_JOB_ID on $(hostname) at $(date): $*"
"$@"

#!/usr/bin/env bash
# Train one config; resumes from its checkpoint and requeues itself on timeout.
#   sbatch -J temporal_det slurm/train.sbatch configs/temporal_det.yaml [--set k=v ...]
#SBATCH -J csc2529-train
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpunode16,gpunode1,gpunode28,gpunode7   # 16: A4500 crashes on 7x7 convs; 1, 28: 12 GB A2000s (v2 OOM); 7: GPU fault
# Any GPU: the 4-CPU / 29 GB A4000-A4500 nodes are often the only free ones.
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh

python -m src.train --set data.workers=4 --config "$@" &
PID=$!
# Slurm sends USR1 3 min before the time limit: checkpoint, then requeue.
trap 'kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID

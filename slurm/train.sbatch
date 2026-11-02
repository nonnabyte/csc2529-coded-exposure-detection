#!/usr/bin/env bash
# Train one config; resumes from its checkpoint and requeues itself on timeout.
#   sbatch -J temporal_det slurm/train.sbatch configs/temporal_det.yaml [--set k=v ...]
#SBATCH -J csc2529-train
#SBATCH -p gpunodes
#SBATCH --gres=gpu:1
#SBATCH --constraint="RTX_4090|RTX_A4500|RTX_A6000"
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH -o /w/20261/mnonna/csc2529/logs/%x-%j.out
source /w/20261/mnonna/csc2529/code/slurm/common.sh

python -m src.train --config "$@" &
PID=$!
# Slurm sends USR1 3 min before the time limit: checkpoint, then requeue.
trap 'kill -USR1 $PID; wait $PID; scontrol requeue $SLURM_JOB_ID' USR1
wait $PID

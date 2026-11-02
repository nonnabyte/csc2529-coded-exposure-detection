# Sourced by every sbatch script in this folder.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

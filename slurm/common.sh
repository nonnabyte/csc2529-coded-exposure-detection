# Sourced by every sbatch script in this folder.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
echo "job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# A broken GPU (seen on gpunode7) leaves torch on the CPU, where a job "runs" for 12 h without progress: fail fast.
if [ "${SLURM_JOB_PARTITION:-}" = gpunodes ]; then
    python -c "import sys, torch; sys.exit(not torch.cuda.is_available())" || { echo "no usable GPU on $(hostname)"; exit 1; }
fi

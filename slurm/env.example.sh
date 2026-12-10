# Environment for the Slurm scripts in this folder. Copy it, set P, and point the scripts at
# your copy (they source one fixed path):
#   cp slurm/env.example.sh /your/project/env.sh
#   sed -i 's#/w/20261/mnonna/csc2529/env.sh#/your/project/env.sh#' slurm/*.sh slurm/*.sbatch
# Layout under $P: code/ (this repository), env/ (the Python environment), data/, runs/,
# repos/Practical-RIFE/, cache/, logs/.
export P=/your/project
[ -f $P/env/bin/activate ] && source $P/env/bin/activate
export TORCH_HOME=$P/cache/torch MPLCONFIGDIR=$P/cache/matplotlib
export DATA=$P/data RUNS=$P/runs RIFE_DIR=$P/repos/Practical-RIFE

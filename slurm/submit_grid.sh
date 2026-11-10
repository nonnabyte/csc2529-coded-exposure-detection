#!/usr/bin/env bash
# Submit Setting-A runs, each followed by its own eval job (afterok). Run on comps0:
#   bash slurm/submit_grid.sh <root> <seed> <config> [<config> ...]
#   bash slurm/submit_grid.sh A_s0 0 configs/A/J*_*.yaml
# EVAL_ARGS (env) is appended to every eval, e.g. EVAL_ARGS="--speeds 0 1 2 4" for v2.
# Run dirs: $RUNS/<root>/<config name>; eval rows: <run dir>/eval.csv (val + test,
# all speeds). The seed also seeds the code initialisation.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
ROOT=$1 SEED=$2
shift 2
for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    dir="$RUNS/$ROOT/$name"
    id=$(sbatch --parsable -J "$name-s$SEED" slurm/train.sbatch "$cfg" --run_dir "$dir" \
         --set seed=$SEED code.seed=$SEED)
    ev=$(sbatch --parsable -J "ev-$name-s$SEED" --dependency=afterok:$id \
         slurm/eval.sbatch --out "$dir/eval.csv" --runs "$dir" ${EVAL_ARGS:-})
    echo "$name train=$id eval=$ev"
done

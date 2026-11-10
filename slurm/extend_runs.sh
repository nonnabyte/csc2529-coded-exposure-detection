#!/usr/bin/env bash
# Extend v2 runs that started under the old 20k-step budget to the current
# train.steps (configs/V2/base.yaml), keeping their 20k evaluation. Run on comps0:
#   EVAL_ARGS="--speeds 0 1 2 4 --n_images 100000" bash slurm/extend_runs.sh V2_s0 0 configs/V2/J100_burst.yaml ...
# Per run: wait for its current train + eval jobs (afterany) -> move eval.csv to
# eval_20000.csv and its 20k model to ckpt_0020000.pt (CPU job) -> resume training (fresh optimizer state: the final
# 20k checkpoint has none) -> evaluate again into eval.csv.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
ROOT=$1 SEED=$2
shift 2
for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    dir="$RUNS/$ROOT/$name"
    deps=$(squeue -u "$USER" -h -o "%A %j" | awk -v a="$name-s$SEED" -v b="ev-$name-s$SEED" '$2==a || $2==b {print $1}' | paste -sd:)
    dep=${deps:+--dependency=afterany:$deps}
    mv_id=$(sbatch --parsable -J "mv-$name" -p cpunodes -c 1 --mem=1G -t 0:10:00 $dep \
            -o "$P/logs/%x-%j.out" --wrap "[ -f $dir/eval.csv ] && mv $dir/eval.csv $dir/eval_20000.csv; [ -f $dir/ckpt_0020000.pt ] || cp $dir/ckpt_last.pt $dir/ckpt_0020000.pt")
    id=$(sbatch --parsable -J "$name-s$SEED" --dependency=afterok:$mv_id slurm/train.sbatch "$cfg" \
         --run_dir "$dir" --set seed=$SEED code.seed=$SEED)
    ev=$(sbatch --parsable -J "ev-$name-s$SEED" --dependency=afterok:$id \
         slurm/eval.sbatch --out "$dir/eval.csv" --runs "$dir" ${EVAL_ARGS:-})
    echo "$name waits=${deps:-none} mv=$mv_id train=$id eval=$ev"
done

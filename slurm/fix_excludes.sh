#!/usr/bin/env bash
# Resubmit V2_s0 grid jobs whose ExcNodeList names gpunode7. After that node left
# the cluster, Slurm ignores such an exclude list (jobs landed on gpunode16 and
# crashed) and refuses to update or hold the job, so cancel + resubmit is the only fix.
#   bash slurm/fix_excludes.sh [failed-train-name ...]
# Pending grid train / eval jobs with the bad list are cancelled and resubmitted with
# the same arguments (as slurm/submit_grid.sh, EVAL_ARGS of the v2 grid) and their
# dependencies remapped; names given as arguments (trains that already crashed) are
# resubmitted too. Training resumes from the run's ckpt_last.pt.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
cd "$P/code"
EVAL="--speeds 0 1 2 4 --n_images 100000"
LOG=$P/logs/fix_excludes.log
if [ -n "${DRY:-}" ]; then                       # DRY=1: log what would happen, change nothing
    LOG=$P/logs/fix_excludes.dry.log; : > "$LOG"
    scancel() { echo "  scancel $*" >> "$LOG"; }
    sbatch() { echo "  sbatch $*" >> "$LOG"; echo "9$RANDOM"; }
fi
declare -A new                                   # old job id -> new job id
declare -A train_of                              # run name -> new train job id

in_s0() { scontrol show job "$1" | grep -q "/V2_s0/"; }   # V2_rw jobs have the same names

bad_pending() {                                  # "<id> <name>" of pending jobs with the bad list
    for j in $(squeue -u "$USER" -h -t PD -o "%i"); do
        scontrol show job "$j" | grep -q "ExcNodeList=.*gpunode7" && squeue -h -j "$j" -o "%i %j"
    done
}

dep_of() {                                       # job's dependency, ids remapped, failed ids dropped
    local d out=""
    d=$(scontrol show job "$1" | grep -oE "Dependency=[^ ]*" | cut -d= -f2)
    [ "$d" = "(null)" ] && return
    for tok in $(echo "$d" | tr "," " "); do
        local kind=${tok%%:*} id; id=$(echo "$tok" | grep -oE ":[0-9]+" | tr -d :)
        [[ $tok == *"(failed)"* ]] && continue
        out="$out,$kind:${new[$id]:-$id}"
    done
    echo "${out#,}"
}

submit_train() {                                 # name [dependency]
    local name=$1 dep=${2:-} id
    id=$(sbatch --parsable -J "$name-s0" ${dep:+--dependency=$dep} slurm/train.sbatch \
         "configs/V2/$name.yaml" --run_dir "$RUNS/V2_s0/$name" --set seed=0 code.seed=0)
    train_of[$name]=$id
    echo "$id"
}

list=$(bad_pending)
echo "$(date) bad pending: $(echo "$list" | grep -c . || true); failed trains: $*" >> "$LOG"
# trains first, so the evals can depend on the new ids
while read -r id job; do
    [ -z "$id" ] && continue
    [[ $job == ev-* || $job != *-s0 ]] && continue
    in_s0 "$id" || continue
    name=${job%-s0}
    [ -f "configs/V2/$name.yaml" ] || { echo "skip $job (no V2 config)" >> "$LOG"; continue; }
    dep=$(dep_of "$id")
    scancel "$id"
    new[$id]=$(submit_train "$name" "$dep")
    train_of[$name]=${new[$id]}                  # submit_train ran in a subshell
    echo "train $name $id -> ${new[$id]} dep=${dep:-none}" >> "$LOG"
done <<< "$list"
for name in "$@"; do
    [ -n "${train_of[$name]:-}" ] && continue
    submit_train "$name" > /dev/null
    echo "train $name (crashed) -> ${train_of[$name]}" >> "$LOG"
done
# evals: those with the bad list, plus any pending eval of a resubmitted train
# (its old dependency now points at a cancelled job)
evals=$(echo "$list" | awk '$2 ~ /^ev-.*-s0$/')
for name in "${!train_of[@]}"; do
    for e in $(squeue -u "$USER" -h -t PD -o "%i %j" | awk -v j="ev-$name-s0" '$2==j {print $1}'); do
        in_s0 "$e" && evals="$evals"$'\n'"$e ev-$name-s0"
    done
done
while read -r id job; do
    [ -z "$id" ] && continue
    in_s0 "$id" || continue
    name=${job#ev-}; name=${name%-s0}
    [ -f "configs/V2/$name.yaml" ] || { echo "skip $job (no V2 config)" >> "$LOG"; continue; }
    if [ -n "${train_of[$name]:-}" ]; then dep="afterok:${train_of[$name]}"; else dep=$(dep_of "$id"); fi
    scancel "$id"
    ev=$(sbatch --parsable -J "$job" ${dep:+--dependency=$dep} slurm/eval.sbatch \
         --out "$RUNS/V2_s0/$name/eval.csv" --runs "$RUNS/V2_s0/$name" $EVAL)
    echo "eval $name $id -> $ev dep=${dep:-none}" >> "$LOG"
done <<< "$(echo "$evals" | sort -u)"
tail -n 60 "$LOG"

#!/usr/bin/env bash
# Put the four V2_aug *_rec10 runs (same config as their V2_rw counterpart apart from name and an
# extra 10k snapshot) into $RUNS/V2_rw under the grid name. Run after their V2_aug evals finished:
#   bash slurm/link_rw.sh
# Files are symlinked; eval.csv is copied with the run name's "_rec10" removed, because
# src.analyze keeps only rows whose run equals the dir name.
set -euo pipefail
source /w/20261/mnonna/csc2529/env.sh
for n in J100_single_8_det J100_temporal_det J30_temporal_det J10_single_2_det; do
    src=$RUNS/V2_aug/${n}_rec10 dst=$RUNS/V2_rw/$n
    [ -f "$src/eval.csv" ] || { echo "$n: no eval.csv yet"; continue; }
    [ "$(tr -d '\r' < "$src/eval.csv" | grep -cE ",(val|test),")" -eq 8 ] || { echo "$n: eval.csv incomplete (need val + test x 4 strides)"; continue; }
    squeue -u "$USER" -h -o "%j" | grep -qx "ev-${n}_rec10-s0" && { echo "$n: eval still running"; rm -rf "$dst"; continue; }
    mkdir -p "$dst"
    for f in "$src"/*; do [ "$(basename "$f")" = eval.csv ] || ln -sfn "$f" "$dst/"; done
    tr -d '\r' < "$src/eval.csv" | sed "s/^${n}_rec10,/${n},/; s/^${n}_rec10_ckpt/${n}_ckpt/" > "$dst/eval.csv"
    echo "$n: $(($(wc -l < "$dst/eval.csv") - 1)) rows"
done

# Read-noise sweep on the faster-motion grid

V2_fast_rs04 (read and row noise x 0.4) and V2_fast_rs25 (x 2.5); V2_fast is x 1.
Cells: J in {100, 300} x {single_2_det, single_4_det, single_8_det, temporal_det, burst_det}.

    EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_fast_rs04 0 configs/V2_fast_rs04/J*.yaml

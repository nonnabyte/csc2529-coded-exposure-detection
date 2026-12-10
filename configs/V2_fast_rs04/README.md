# Read-noise sweep on the faster-motion grid

V2_fast_rs04 (read and row noise x 0.4) and V2_fast_rs25 (x 2.5); V2_fast is x 1.
Cells: J in {100, 300} x {single_2_det, single_4_det, single_8_det, temporal_det, burst_det}.

    EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_fast_rs04 0 configs/V2_fast_rs04/J*.yaml

V2_fast_rs25 also holds the motion-adaptive code (cond_det), added 2026-12-09 to test whether
adaptive codes gain with more sensor noise; V2_fast_rs50 (read and row noise x 5) runs the
single exposures, the fixed code and the adaptive code at J = 100 and 300 for the same test.

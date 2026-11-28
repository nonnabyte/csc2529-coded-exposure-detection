# V2_m16: 16-slot codes

Cells: J in {100, 300} x {temporal_det, cond_det, single_3_det, single_6_det, single_12_det}
(lengths out of 16). Compare with V2_fast, where single_k_det equals 2k of 16 slots.

    EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_m16 0 configs/V2_m16/J*.yaml

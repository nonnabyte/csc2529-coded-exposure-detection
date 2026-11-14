# V2_seed: extra training seeds for the decisive cells

Same configs as the main grid (V2_main: *_det = V2_rw with loss.recon = 10, *_rec = V2), only the seed changes.
Cells: J in {3, 10, 100} x {temporal_det, pixel_det, single_8_det, temporal_rec}, plus J100_single_4_det
(the test-picked best det single at J100, s = 2, 4). Seeds 1 and 2 go to $RUNS/V2_seed1 and $RUNS/V2_seed2:
  EVAL_ARGS="--speeds 0 1 2 4 --n_images 100000" bash slurm/submit_grid.sh V2_seed1 1 configs/V2_seed/J*.yaml
Pass the roots after V2_main to src.analyze to fill the seed-spread table.

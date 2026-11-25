# V2_fast: harder motion + motion-adaptive codes

Follows the mentor's feedback: (1) the single exposure should fail under fast motion and low
light, so make the setting harder; (2) see whether a code that adapts to the scene's motion
helps detection. Strides are sampled in [0, 8] and evaluated at 0, 2, 4, 8; J in {10, 30, 100, 300}.
Detection-trained runs use loss.recon = 10 (as V2_rw). Per J:

  single_{1,2,4,8}_det   fixed exposure lengths (the curve to beat; best one per stride = adaptive exposure time)
  burst, burst_det       8 readouts; reconstruction-trained as in the main grid, and detection-trained
  temporal_det           one learned code
  flinit_det             the same, started from a random flutter code (does the code still collapse?)
  flutter_det            fixed random flutter code, detection-trained decoder
  cond_det               one learned code per stride range (camera knows the scene's motion scale)
  blurcond_det           one learned code per image-blur bin (oracle motion estimate from the labels)

Fixed before running: cond_det is compared with the best single per stride (oracle_det), i.e. a
motion-adaptive code against a motion-adaptive exposure time; blurcond_det with singles switched
per image on the same blur bins.
  EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_fast 0 configs/V2_fast/J*.yaml

Rerun 2026-11-25: cond_det and blurcond_det first inherited base.yaml's `code.tile: 4` and so learned a
4x4 per-pixel tile per bin (kept in $RUNS/V2_fast_tiled; the tiles came out almost uniform). They now set
`tile: null`: one global temporal code per bin, as intended.
Seeds 1-2 for the decisive cells (J100, J300: cond_det, blurcond_det, temporal_det, single_{2,4,8}_det,
burst_det) go to $RUNS/V2_fast_seed1 / V2_fast_seed2.
burst2_det / burst4_det (J30, J100, J300): bursts of 2 and 4 readouts, detection-trained. burst_det (8
readouts) is the only capture that keeps both static and fast objects; these ask how few readouts that needs
(read noise is paid once per readout).

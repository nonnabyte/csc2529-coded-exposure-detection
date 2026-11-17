# V2_mw4 / V2_mw16: motion-weighted detection loss

Grid mAP is dominated by static and slow objects; on fast objects (blur >= 15 px) a short exposure
beats a long one by 2x at J >= 100 and the learned codes stay close to the long one
(results/settingV2_motion). Hypothesis: the detection loss is dominated by slow objects.
Here objects whose blur over the full-open exposure (track speed x stride) is >= 5 px get weight
1 + loss.motion_weight (4 or 16) in the RoI-head loss terms (src/train.py: motion_weights). Everything
else equals the main grid (V2_rw: loss.recon = 10). The single exposures are trained with the same
weighted loss, so the comparison stays fair.
Question (fixed before running): on the static-vs-fast mAP plane, does a learned code land above
the curve traced by the single exposures, or only move along it?
  EVAL_ARGS="--speeds 0 1 2 4 --n_images 100000" bash slurm/submit_grid.sh V2_mw4 0 configs/V2_mw4/J*.yaml
  EVAL_ARGS="--speeds 0 1 2 4 --n_images 100000" bash slurm/submit_grid.sh V2_mw16 0 configs/V2_mw16/J*.yaml

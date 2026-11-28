# V2_ft: fine-tuned detector check

Same configs as V2_fast, with `detector.trainable: true` (base.yaml). Every capture gets its own
fine-tuned Faster R-CNN, so captures are compared with detectors adapted to them.
Cells: J in {100, 300} x {single_2_det, single_4_det, single_8_det, temporal_det, cond_det, burst_det}.

    EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_ft 0 configs/V2_ft/J*.yaml

Fine-tuning also adapts the detector to Argoverse-HD itself, so absolute mAP is not comparable
with V2_fast; compare captures within V2_ft.

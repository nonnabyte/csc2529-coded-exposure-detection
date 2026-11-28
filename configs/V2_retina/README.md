# Network checks on the faster-motion grid

Three sibling grids, each = V2_fast with one network change (see each base.yaml):
V2_retina (frozen RetinaNet instead of Faster R-CNN), V2_nodec (no decoder, fine-tuned detector),
V2_bigunet (2x wider U-Net). V2_ft (fine-tuned Faster R-CNN) is the fourth.
Cells: J in {100, 300} x {single_2_det, single_4_det, single_8_det, temporal_det, burst_det}.

    EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_retina 0 configs/V2_retina/J*.yaml

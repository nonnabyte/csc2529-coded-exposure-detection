# V2_rw: detection-trained runs retrained with loss.recon = 10

The pre-registered 1:1 det:recon weighting breaks det-trained decoders (near-black outputs,
PSNR 10-25 dB). Val sweep at 20k (results/v2_aug/eval_rw_20000.csv, paired, one job):
J100 single_8_det recon x3 is 0.018-0.024 mAP below x10, x30 ties x10 (-0.001 to -0.005,
CIs cover 0), x10 beats 1:1 by +0.024-0.035; at J10 single_2_det x10 beats 1:1 by +0.007-0.010.
Each config here is its V2 grid config with only loss.recon changed. Runs go to $RUNS/V2_rw/<name>;
J100_single_8_det, J100_temporal_det, J30_temporal_det and J10_single_2_det are not retrained: slurm/link_rw.sh
links the identical V2_aug *_rec10 runs (same config apart from name and an extra 10k snapshot) in under the grid name.

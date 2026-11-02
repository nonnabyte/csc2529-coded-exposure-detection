# Learning Exposure Codes for Object Detection on Vehicle Cameras

CSC2529 Computational Imaging (UofT, Fall 2026) final project.

A camera's shutter flickers on/off within each frame in a binary code that is
learned end-to-end for object detection in low light with motion. A simulated
coded capture feeds a U-Net decoder, whose reconstruction is scored by a frozen
COCO Faster R-CNN. We compare temporal (global) vs spatio-temporal (per-pixel,
tiled) codes, codes trained for detection vs for image quality, and fixed
captures (short, long, tuned single exposure, burst, random flutter).

## Layout

    src/codes.py      learnable temporal / per-pixel codes (STE), fixed baselines
    src/capture.py    forward model: y = Poisson(L * sum_t c_t x_t) + N(0, sigma_r^2); burst camera
    src/decoder.py    U-Net
    src/detector.py   frozen Faster R-CNN: differentiable loss, pseudo-labels
    src/data.py       Need for Speed 240 fps: pan (uniform lateral motion) and real-motion clips
    src/train.py      training loop, checkpoint/resume, CSV logs, val PSNR + mAP@50
    src/evaluate.py   light x speed grid on the test split: mAP@50 (by size), PSNR, SSIM
    configs/          base.yaml + one file per run
    tests/            CPU tests (shapes, STE gradients, noise statistics, motion, overfitting)
    slurm/            cluster setup and job scripts

## Forward model

Each captured frame spans `M` time slots with sharp sub-frames `x_t` (linear
intensity). A code `c_t(p) in {0,1}` opens or closes pixel `p` in slot `t`:

    y(p) = Poisson( L * sum_t c_t(p) x_t(p) ) + N(0, sigma_r^2)

`L` is electrons per slot for a white pixel. Training uses the reparameterized
Gaussian approximation `rate + sqrt(rate) * eps`; evaluation uses true Poisson
noise. `y` is divided by its expected white level before the decoder. Burst
capture takes `N` readouts of `M/N` slots, so read noise is paid `N` times.

## Cluster (UofT DCS)

Everything for this project lives under `/w/20261/mnonna/csc2529/`:

    env.sh   code/   env/   cache/   data/   repos/   runs/   logs/

    # once, on comps0 (downloads env, detector weights, NFS ~49 GB)
    bash slurm/setup_env.sh
    # Week-1 gate: tests + overfit one batch with the detection loss
    sbatch slurm/test_gpu.sbatch
    # a training run (resumes and requeues itself)
    sbatch -J temporal_det slurm/train.sbatch configs/temporal_det.yaml
    # every run in the proposal table + the eval grid once they finish
    bash slurm/submit_pan.sh 0

Locally: `python -m pytest -q tests` (CPU, no downloads).

## Data

Need for Speed (Kiani Galoogahi et al., ICCV 2017), 240 fps. The official host
is unreachable, so `setup_env.sh` pulls a Hugging Face mirror with the same
layout. Sequences are split by name, frozen in `configs/nfs_split.json`
(80 train / 10 val / 10 test; `python -m src.data $DATA/nfs` regenerates it).
Boxes are pseudo-labels from the frozen detector on the sharp middle frame.

## Credits

STE binarization and U-Net design follow L-SVPE (Nguyen, Martel, Wetzstein,
ICCP 2022; github.com/computational-imaging/lsvpe).

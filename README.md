# Learning Exposure Codes for Object Detection on Vehicle Cameras

CSC2529 Computational Imaging (University of Toronto, Fall 2026) final project.

**Question.** At night a vehicle camera must trade motion blur against noise. Can a shutter
code learned end to end for an object detector beat a well-chosen single exposure or a burst?

**Answer.** No. In a differentiable simulator with calibrated low-light sensor noise, learned
codes (fixed or motion-adaptive) at best tie the best single exposure, and training turns them
into plain exposures that shorten with motion. See `results/` and the report.

```
driving video -> 8 time slots -> shutter code -> sensor noise -> U-Net decoder -> Faster R-CNN
                                      ^                               ^               |
                                      +---------- gradient of the detection loss -----+
```

## Layout

| Path | Contents |
|---|---|
| `src/capture_v2.py`, `src/sensor.py`, `src/isp.py` | Simulator: slots, coded capture, burst, ELD sensor noise (Sony A7S II), unprocessing and camera pipeline |
| `src/codes.py` | Shutter codes: single exposures, random flutter, learned (straight-through), per-pixel tile, motion-adaptive |
| `src/decoder.py`, `src/detector.py` | U-Net decoder; frozen or fine-tuned detector (Faster R-CNN, RetinaNet, FCOS) with weighted loss |
| `src/argo.py`, `src/data.py`, `src/interp.py` | Argoverse-HD clips and labels; RIFE frame interpolation |
| `src/train.py`, `src/evaluate.py` | Training and evaluation of one model |
| `src/metrics.py` | mAP@50 with per-blur bins and video-level bootstrap |
| `src/analyze.py`, `src/analyze_motion.py` | Tables and plots from evaluated runs |
| `scripts/` | Data preparation, checks, robustness summary, qualitative renders, report and poster figures |
| `configs/` | One folder per experiment grid (see below); each config inherits from a `base.yaml` |
| `slurm/` | Job scripts used on the department cluster |
| `tests/` | Unit tests of the whole pipeline |
| `results/` | Committed tables, CSVs and figures behind every number in the report |

## Install

Tested with Python 3.11, PyTorch 2.11 and torchvision 0.26 (CUDA 12.8) on Linux with a 24 GB GPU.

```bash
python3.11 -m venv env && source env/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

export DATA=$PWD/data RUNS=$PWD/runs        # where data and trained models live
```

Frame interpolation uses RIFE v4.25 (needed for training and evaluation, not for the tests or
the figure scripts):

```bash
git clone https://github.com/hzwer/Practical-RIFE.git
export RIFE_DIR=$PWD/Practical-RIFE
```

Download the **4.25** model linked in that repository's README and unzip it so that
`Practical-RIFE/train_log/` contains `IFNet_HDv3.py` and `flownet.pkl`.

Detector weights are downloaded by torchvision on first use (set `TORCH_HOME` to choose where).
The commands below are run from this folder.

## Data

Argoverse-HD (Li et al., ECCV 2020), from its Kaggle archive:

```bash
python scripts/argo_prepare.py /path/to/archive.zip $DATA/argoverse_hd_960
```

This writes 960 x 600 frames, annotations with track ids, and the video split used here
(57 train, 7 validation, 23 test videos).

## Check the installation

```bash
pytest -q                 # 63 unit tests, about 30 s on a CPU: noise statistics, light
                          # normalisation, codes, losses, metrics (no data or GPU needed)
# fit one fixed batch for 200 steps (needs the data, RIFE and a GPU; a few minutes)
python -m src.train --config configs/V2_fast/J100_temporal_det.yaml --overfit --set train.steps=200
```

## Train and evaluate one model

```bash
# learned 8-slot code at J = 100 photoelectrons per pixel, motion up to 8 frame intervals
python -m src.train --config configs/V2_fast/J100_temporal_det.yaml --run_dir $RUNS/V2_fast/J100_temporal_det
python -m src.evaluate --runs $RUNS/V2_fast/J100_temporal_det --speeds 0 2 4 8 --n_images 100000 \
    --out $RUNS/V2_fast/J100_temporal_det/eval.csv
```

One model takes about 9 hours on an RTX 4090 (40,000 steps). Any config value can be overridden
with `--set key=value`, for example `--set seed=1 code.seed=1`.

## Experiment grids

Each folder of `configs/` is one grid; every file in it is one model.

| Configs | What it is | Report |
|---|---|---|
| `V2_rw` (+ `V2`, `V2_seed`) | Main grid: J = 3 to 3000, motion up to 4 | Table 1, Fig. 4 |
| `V2_mw4`, `V2_mw16` | Detection loss weighted toward moving objects | Table 2 |
| `V2_fast` | Fast grid: J = 10 to 300, motion up to 8; adaptive codes, bursts | Figs. 1, 3, 5, 7 |
| `V2_ft`, `V2_retina`, `V2_nodec`, `V2_bigunet`, `V2_m16` | Fine-tuned detector, RetinaNet, no decoder, wider decoder, 16 slots | Fig. 6 |
| `V2_fast_rs04`, `V2_fast_rs25`, `V2_fast_rs50` | Read and row noise x 0.4, x 2.5, x 5 | Fig. 6 |

On a Slurm cluster a whole grid is submitted with the command below. The job scripts source one
environment file at a fixed path; `slurm/env.example.sh` is a template and says how to point the
scripts at your copy.

```bash
EVAL_ARGS="--speeds 0 2 4 8 --n_images 100000" bash slurm/submit_grid.sh V2_fast 0 configs/V2_fast/J*.yaml
```

The arguments are the run folder under `$RUNS`, the seed, and the configs. Each training job is
followed by its evaluation job.

`$RUNS/V2_main` used below is a folder of symbolic links, made by hand with `ln -s`, that joins the
detection-trained runs of `V2_rw` with the image-quality-trained and burst runs of `V2`, so the
analysis sees the main grid as one folder.

## Reproduce the tables and figures

From evaluated runs:

```bash
python -m src.analyze --v2 --roots $RUNS/V2_main $RUNS/V2_seed1 $RUNS/V2_seed2 --out results/settingV2
python -m src.analyze_motion --root $RUNS/V2_main --out results/settingV2_motion
python -m src.analyze --v2 --roots $RUNS/V2_fast $RUNS/V2_fast_seed1 $RUNS/V2_fast_seed2 --out results/settingV2_fast
python scripts/checks_summary.py          # results/settingV2_checks/summary.md from eval_all.csv
python scripts/qualitative.py --root $RUNS/V2_fast --J 100 --stride 8 --n 6 --out results/qualitative \
    --dump results/qualitative_dump/J100_s8 \
    --captures single_1_det single_2_det single_8_det burst_det temporal_det cond_det
```

From the committed result files alone (no GPU, data or trained models needed; the image figures
use the renders kept in `results/qualitative_renders/`):

```bash
python scripts/report_figs.py   --out ../report/figures    # Figs. 3-6
python scripts/report_images.py --out ../report/figures    # Figs. 1, 2, 7
```

| Report item | Source |
|---|---|
| Table 1 (main grid) | `results/settingV2/summary.md` |
| Table 2, Fig. 4 (object motion, reweighting) | `results/settingV2_motion/`, `results/settingV2_mw4_motion/`, `results/settingV2_mw16_motion/` |
| Fig. 3 (fast grid), Fig. 6 (robustness) | `results/settingV2_checks/eval_all.csv`, `summary.md` |
| Fig. 5 (learned patterns) | `results/settingV2_fast/adaptive_codes.json` |
| Real-night check | `results/v2_night/main/real_night.csv` (`scripts/real_night_eval.py`) |
| Simulator checks | `results/v2_checks/`, `results/v2_nfs/` |

## Notes

- Training uses a Gaussian approximation of shot noise (Poisson sampling has no gradient);
  evaluation uses exact Poisson noise. `--noise gaussian` in `src.evaluate` measures the difference.
- Evaluation noise is seeded per cell, but CUDA random draws differ between GPU models, so
  numbers reproduce exactly only on the same GPU type.
- `configs/A`, `configs/pilot` and `results/pilot_nfs`, `results/settingA` belong to an earlier
  pilot (still images moved sideways) and are kept for reference only.

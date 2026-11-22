"""Evaluate trained runs at their light level over a grid of speeds (Setting A).

    python -m src.evaluate --runs $RUNS/A_s0/J30_long ... --splits val test --out $RUNS/A_s0/eval.csv
    python -m src.evaluate --sharp --cfg configs/A/base.yaml --splits val test --out ...   # reference
    python -m src.evaluate --runs ... --splits night_val --speeds 0 10 --out ...          # Setting C
    python -m src.evaluate --runs $RUNS/A_s0/J100_single_8 --no_decoder --out ...         # gate 3: raw capture

Every run sees the same images, motion directions and camera metadata in a
(split, speed) cell, so captures are compared paired. Noise is true Poisson and
seeded per cell, but CUDA's randn/poisson depend on the GPU's SM count: the
draws match only between jobs on the same GPU model. Noise is independent per
image either way, so image-bootstrap CIs stay valid.
Per cell the CSV gets mAP@50 overall and by object size, PSNR and SSIM; the
per-image matches (src/metrics.py) and PSNRs are saved to
<run>/eval/<split>_v<speed>.pt for bootstrap CIs.
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import Subset
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

from .data import COCO_CLASSES
from .decoder import ToneMapOnly, build_decoder
from .metrics import BLUR_BINS, Matches, match_image
from .train import build_detector, code_condition, load_config, make_batch, make_camera, make_dataset, make_loader, render

SPEEDS = [0.0, 2.0, 5.0, 10.0, 20.0]       # px of motion per frame (EXPERIMENT_PLAN, Sec. 4)


def load_run(run_dir, device, ckpt="ckpt_last.pt"):
    s = torch.load(Path(run_dir) / ckpt, map_location=device, weights_only=False)
    cfg = s["cfg"]
    sim = cfg["sim"]
    camera = make_camera(cfg).to(device)
    decoder = build_decoder(cfg, camera).to(device)
    camera.load_state_dict(s["camera"])
    decoder.load_state_dict(s["decoder"])
    return cfg, camera.eval(), decoder.eval(), s["step"]


def load_detector(run_dir, cfg, device, ckpt="ckpt_last.pt"):
    """The run's detector: frozen COCO weights, or its fine-tuned weights."""
    detector = build_detector(cfg)
    if cfg["detector"].get("trainable"):
        s = torch.load(Path(run_dir) / ckpt, map_location="cpu", weights_only=False)
        detector.load_state_dict(s["detector"])
    return detector.to(device).eval()


def capture_name(cfg):
    oc = cfg["code"]
    kind = oc["type"]
    if kind == "single":
        if cfg["detector"].get("trainable"):
            return f"single_{oc['length']}_ft"
        return f"single_{oc['length']}" + ("_det" if cfg["loss"]["det"] > 0 else "")
    if kind in ("temporal", "pixel"):
        return f"{kind}_{'det' if cfg['loss']['det'] > 0 else 'rec'}"
    return kind


@torch.no_grad()
def eval_cell(cfg, camera, decoder, detector, loader, speed, seed, device, J=None, noise="poisson"):
    """camera=None evaluates the sharp target itself (reference upper bound)."""
    classes = cfg["detector"].get("classes") or COCO_CLASSES
    g = torch.Generator(device=device).manual_seed(seed)            # directions
    torch.manual_seed(seed)                                         # noise
    per_image, psnrs, ssims = [], [], []
    for raw in loader:
        sub, target, Jb, v, targets = make_batch(raw, cfg, device, g, speed=speed)
        if J is not None:
            Jb = torch.full_like(Jb, float(J))
        if camera is None:
            recon = target
        else:
            recon = render(camera, decoder, sub, Jb, noise, code_condition(cfg, v, targets)).clamp(0, 1)
        preds = detector.predict(recon)
        for p, t in zip(preds, targets):
            per_image.append(match_image({k: x.cpu() for k, x in p.items()},
                                         {k: x.cpu() for k, x in t.items()}, classes,
                                         blur_scale=None if camera is None else float(speed)))
        mse = (recon - target).pow(2).flatten(1).mean(1)
        psnrs += (-10 * torch.log10(mse.clamp_min(1e-10))).tolist()
        ssims += [float(ssim(r[None], t[None], data_range=1.0)) for r, t in zip(recon, target)]
    m = Matches(per_image)
    row = {f"map50{'' if a == 'all' else '_' + a}": m.map50(area=a)
           for a in ("all", "small", "medium", "large", *BLUR_BINS) if a in m.ranges}
    row.update(psnr=sum(psnrs) / len(psnrs), ssim=sum(ssims) / len(ssims), n_images=len(psnrs))
    return row, {"matches": per_image, "psnr": psnrs, "ssim": ssims}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--sharp", action="store_true", help="evaluate the sharp targets (needs --cfg)")
    ap.add_argument("--cfg", help="config for --sharp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--speeds", nargs="+", type=float, default=SPEEDS)
    ap.add_argument("--J", type=float, default=None, help="override each run's light level")
    ap.add_argument("--n_images", type=int, default=2000, help="per split (first n of the frozen list)")
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="checkpoint file inside each run dir")
    ap.add_argument("--no_decoder", action="store_true",
                    help="feed the tone-mapped capture to the detector (gate 3); rows tagged _raw")
    ap.add_argument("--noise", default="poisson", choices=["poisson", "gaussian"],
                    help="shot noise at evaluation; gaussian = the training approximation "
                         "(train / test mismatch check); rows and dumps tagged _gauss")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = [(None, Path(args.cfg))] if args.sharp else [(Path(r), None) for r in args.runs]
    out = Path(args.out)
    new = not out.exists() or out.stat().st_size == 0   # a crashed job can leave an empty file
    with open(out, "a", newline="") as f:
        w = None
        for run, cfg_path in jobs:
            if run is None:
                cfg, camera, decoder, step, name = load_config(cfg_path), None, None, 0, "sharp"
                dump_dir = out.parent / "sharp" / "eval"
            else:
                cfg, camera, decoder, step = load_run(run, dev, args.ckpt)
                tag = "" if args.ckpt == "ckpt_last.pt" else f"_{Path(args.ckpt).stem}"
                if args.noise != "poisson":
                    tag += "_gauss"
                if args.no_decoder:
                    decoder, tag = ToneMapOnly(camera.in_channels, getattr(camera, "n", 1)), tag + "_raw"
                name, dump_dir = run.name + tag, run / f"eval{tag}"
            dump_dir.mkdir(parents=True, exist_ok=True)
            detector = build_detector(cfg).to(dev) if run is None else load_detector(run, cfg, dev, args.ckpt)
            for split in args.splits:
                ds = make_dataset(cfg, split)
                ds = Subset(ds, range(min(args.n_images, len(ds))))
                loader = make_loader(cfg, split, shuffle=False, dataset=ds)
                speeds = [0.0] if run is None else args.speeds
                for j, speed in enumerate(speeds):
                    seed = 1000 * (["val", "test", "night_val", "dark"].index(split) + 1) + j
                    row, dump = eval_cell(cfg, camera, decoder, detector, loader, speed, seed, dev, args.J, args.noise)
                    J = args.J if args.J is not None else cfg["sim"].get("J")
                    cap = "sharp" if run is None else capture_name(cfg) + ("_raw" if args.no_decoder else "")
                    row = {"run": name, "capture": cap,
                           "J": J, "sigma_read": cfg["sim"]["sigma_read"], "M": cfg["sim"]["M"],
                           "seed": cfg.get("seed", 0), "step": step, "split": split, "speed": speed, **row}
                    torch.save(dump, dump_dir / f"{split}_v{speed:g}{'' if args.J is None else f'_J{args.J:g}'}.pt")
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=list(row))
                        if new:
                            w.writeheader()
                    w.writerow(row)
                    f.flush()
                    print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                   for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()

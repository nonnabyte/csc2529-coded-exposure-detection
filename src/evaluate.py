"""Evaluate trained runs on the held-out test split over a light x speed grid.

    python -m src.evaluate --runs $RUNS/temporal_det $RUNS/long ... --out $RUNS/eval_pan.csv

Every run sees the same test images, motion directions and noise seeds in each
(light, speed) cell, so strategies are compared paired. Noise is true Poisson.
Per cell: mAP@50 overall and by object size (COCO area thresholds), PSNR, SSIM.
Per-image predictions and pseudo-labels are saved to <run>/eval/ for
bootstrap confidence intervals.
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from torchmetrics.functional.image import structural_similarity_index_measure as ssim

from .capture import build_camera
from .data import NFSPanFrames, pan_subframes
from .decoder import UNet
from .detector import FrozenDetector
from .train import psnr

LIGHTS = [1.0, 3.0, 10.0, 30.0, 100.0]       # electrons per slot (white pixel)
SPEEDS = [0.0, 8.0, 16.0, 24.0, 32.0]        # pixels of motion per frame


def load_run(run_dir, device):
    s = torch.load(Path(run_dir) / "ckpt_last.pt", map_location=device, weights_only=False)
    cfg = s["cfg"]
    camera = build_camera(cfg["code"], cfg["sim"]["M"], cfg["sim"]["sigma_read"], cfg["sim"]).to(device)
    dc = cfg["decoder"]
    decoder = UNet(camera.in_channels, 3, dc["base"], dc["depth"]).to(device)
    camera.load_state_dict(s["camera"])
    decoder.load_state_dict(s["decoder"])
    return cfg, camera.eval(), decoder.eval(), s["step"]


@torch.no_grad()
def test_set(root, crop, speeds, n_images, detector, score_thr, device, seed=0):
    """Fixed test images, directions and pseudo-labels (on the sharp frame)."""
    margin = int(max(speeds) / 2) + 2
    ds = NFSPanFrames(root, "test", crop, margin, stride=8)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n_images].tolist()
    loader = DataLoader(torch.utils.data.Subset(ds, idx), batch_size=8, num_workers=4)
    batches = []
    for raw in loader:
        raw = raw.to(device)
        angle = 2 * torch.pi * torch.rand(raw.shape[0], generator=g).to(device)
        _, sharp = pan_subframes(raw, torch.zeros_like(angle), angle, 2, crop)
        labels = detector.pseudo_label(sharp, score_thr)
        batches.append((raw.cpu(), angle.cpu(), [{k: v.cpu() for k, v in d.items()} for d in labels]))
    return batches


@torch.no_grad()
def eval_cell(camera, decoder, detector, batches, M, crop, light, speed, device, seed):
    torch.manual_seed(seed)                                  # same noise for every run
    metric = MeanAveragePrecision(iou_thresholds=[0.5])
    psnrs, ssims, preds_all, labels_all = [], [], [], []
    for raw, angle, labels in batches:
        raw, angle = raw.to(device), angle.to(device)
        B = raw.shape[0]
        v = torch.full((B,), speed, device=device)
        sub, target = pan_subframes(raw, v, angle, M, crop)
        y = camera(sub, torch.full((B,), light, device=device), noise="poisson", speed=v)
        recon = decoder(y).clamp(0, 1)
        preds = [{k: v.cpu() for k, v in d.items()} for d in detector.predict(recon)]
        metric.update(preds, labels)
        psnrs.append(psnr(recon, target).item() * B)
        ssims.append(ssim(recon, target, data_range=1.0).item() * B)
        preds_all += preds
        labels_all += labels
    n = sum(r.shape[0] for r, _, _ in batches)
    m = metric.compute()
    row = {"map50": float(m["map_50"]), "map50_small": float(m["map_small"]),
           "map50_medium": float(m["map_medium"]), "map50_large": float(m["map_large"]),
           "psnr": sum(psnrs) / n, "ssim": sum(ssims) / n,
           "n_images": n, "n_boxes": sum(len(l["boxes"]) for l in labels_all)}
    return row, {"preds": preds_all, "labels": labels_all}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lights", nargs="+", type=float, default=LIGHTS)
    ap.add_argument("--speeds", nargs="+", type=float, default=SPEEDS)
    ap.add_argument("--n_images", type=int, default=800)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg0 = torch.load(Path(args.runs[0]) / "ckpt_last.pt", map_location="cpu", weights_only=False)["cfg"]
    dt = cfg0["detector"]
    detector = FrozenDetector(dt["arch"], True, dt["min_size"], dt["max_size"]).to(dev)
    crop = cfg0["data"]["crop"]
    batches = test_set(cfg0["data"]["root"], crop, args.speeds, args.n_images,
                       detector, dt["score_thr"], dev)

    out = Path(args.out)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = None
        for run in args.runs:
            cfg, camera, decoder, step = load_run(run, dev)
            (Path(run) / "eval").mkdir(exist_ok=True)
            for i, light in enumerate(args.lights):
                for j, speed in enumerate(args.speeds):
                    row, dump = eval_cell(camera, decoder, detector, batches, cfg["sim"]["M"],
                                          crop, light, speed, dev, seed=1000 * i + j)
                    row = {"run": Path(run).name, "code": cfg["code"]["type"],
                           "w_det": cfg["loss"]["det"], "step": step,
                           "light": light, "speed": speed, **row}
                    torch.save(dump, Path(run) / "eval" / f"pan_L{light:g}_v{speed:g}.pt")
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

"""Stage 5 check: do trained v2 models score the same on real high-speed motion as on
the RIFE-interpolated motion they were trained and evaluated with? (PLAN_V2, Stage 5)

    python scripts/nfs_real_eval.py --runs $RUNS/V2_s0/J100_* --nfs $DATA/nfs \
        --out $P/results/v2_nfs/J100

Each NfS test image (240 fps, resized to 540x960) is captured twice by every run, with
the same camera metadata, saturation boost, sensor noise and labels:
  real   -- the exposure of `stride` 30 fps intervals built from the 8*stride + 1 real
            240 fps frames it covers (trapezoid weights within each code slot, linear light);
  interp -- the same exposure synthesised as in training: only every 8th frame
            (30 fps samples) + RIFE sub-frames (train.make_batch_v2).
Labels are pseudo-labels: the frozen detector on the sharp centre frame after the
camera ISP round trip (score >= 0.5, the 8 Argoverse classes; NfS boxes cover one
object only). Reports mAP@0.5 per (run, stride, source), the paired bootstrap CI of
real - interp, and the Kendall tau between the two rankings of the captures.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_image, read_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.capture_v2 import SAT_LEVEL                                 # noqa: E402
from src.data import nfs_frames                                      # noqa: E402
from src.evaluate import capture_name, load_run                      # noqa: E402
from src.isp import process_rgb, random_metadata, unprocess          # noqa: E402
from src.metrics import Matches, bootstrap_weights, match_image      # noqa: E402
from src.train import build_detector, interpolator                   # noqa: E402

SIZE = (540, 960)
MAX_HALF = 16          # 240 fps frames each side of the centre for stride 4


def load(path):
    img = decode_image(read_file(str(path)), mode=ImageReadMode.RGB).float() / 255
    return F.interpolate(img[None], size=SIZE, mode="bilinear", antialias=True, align_corners=False)[0]


def to_linear(frames, md, alpha):
    """sRGB frames [1, N, 3, H, W] -> linear camera RGB with the RSBlur saturation
    boost (as capture_v2.to_slots, with a given alpha)."""
    return unprocess(frames, md, mosaic_out=False) + alpha * (frames >= SAT_LEVEL).float()


def real_slots(frames, md, alpha, M, stride):
    """frames: the 8*stride + 1 real frames covering the exposure. Slot m spans
    `stride` 240 fps intervals; trapezoid weights (half at both ends)."""
    lin = to_linear(frames, md, alpha)[0]
    w = torch.ones(stride + 1, device=lin.device)
    w[0] = w[-1] = 0.5
    w = (w / stride).view(-1, 1, 1, 1)
    return torch.stack([(lin[m * stride:(m + 1) * stride + 1] * w).sum(0) for m in range(M)])[None]


def interp_slots(samples, md, alpha, M, R, stride, dev):
    """samples: 30 fps frames [1, 5, 3, H, W], centre index 2; sub-frame times as in
    train.make_batch_v2."""
    N = M * R
    k = (torch.arange(N, device=dev, dtype=torch.float32) + 0.5) / N - 0.5
    sub = interpolator(dev)(samples, (2 + k * stride)[None])
    lin = to_linear(sub, md, alpha)
    B, _, C, H, W = lin.shape
    return lin.view(B, M, R, C, H, W).mean(2)


def kendall_tau(a, b):
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return s / (n * (n - 1) / 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--nfs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--per_seq", type=int, default=5)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="checkpoint file inside each run dir")
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for r in args.runs:
        cfg, camera, decoder, step = load_run(r, dev, args.ckpt)
        assert not cfg["detector"].get("trainable"), "fine-tuned detectors need their own weights"
        assert cfg["sim"].get("pipeline") == "v2"
        runs.append((Path(r).name, capture_name(cfg), cfg, camera, decoder))
    cfg0 = runs[0][2]
    M, R = cfg0["sim"]["M"], cfg0["sim"].get("sub_per_slot", 2)
    assert all(c["sim"]["M"] == M and c["sim"]["J"] == cfg0["sim"]["J"] for _, _, c, _, _ in runs)
    detector = build_detector(cfg0).to(dev).eval()
    classes = cfg0["detector"]["classes"]
    J = torch.tensor([float(cfg0["sim"]["J"])], device=dev)

    seqs = json.loads((Path(__file__).resolve().parents[1] / "configs" / "nfs_split.json").read_text())["test"]
    items = []
    for seq in seqs:
        paths = nfs_frames(args.nfs, seq)
        if len(paths) < 2 * MAX_HALF + 40:
            continue
        centres = np.linspace(MAX_HALF + 20, len(paths) - MAX_HALF - 21, args.per_seq).round().astype(int)
        items += [(seq, paths, int(c)) for c in centres]
    print(f"{len(items)} images from {len(seqs)} test sequences", flush=True)

    matches = {(name, s, src): [] for name, *_ in runs for s in args.strides for src in ("real", "interp")}
    n_labels = []
    for i, (seq, paths, c) in enumerate(items):
        md = random_metadata(1, torch.Generator().manual_seed(1000 + i), dev)
        alpha = torch.empty(1, 1, 1, 1, 1).uniform_(0.25, 1.75, generator=torch.Generator().manual_seed(2000 + i)).to(dev)
        frames = torch.stack([load(paths[j]) for j in range(c - MAX_HALF, c + MAX_HALF + 1)]).to(dev)[None]
        centre = frames[:, MAX_HALF]
        target = process_rgb(unprocess(centre, md, mosaic_out=False), md)
        det = detector.predict(target)[0]
        keep = det["scores"] >= cfg0["detector"]["score_thr"]
        gt = {"boxes": det["boxes"][keep].cpu(), "labels": det["labels"][keep].cpu()}
        n_labels.append(int(keep.sum()))
        samples = frames[:, MAX_HALF - 16:MAX_HALF + 17:8]            # 30 fps: c-16, c-8, c, c+8, c+16
        for s in args.strides:
            half = 4 * s
            slots = {"real": real_slots(frames[:, MAX_HALF - half:MAX_HALF + half + 1], md, alpha, M, s),
                     "interp": interp_slots(samples, md, alpha, M, R, s, dev)}
            speed = torch.tensor([float(s)], device=dev)
            for q, (name, _, cfg, camera, decoder) in enumerate(runs):
                for src, sl in slots.items():
                    torch.manual_seed(10_000 * i + 100 * s + q)      # same noise for real and interp
                    y = camera({"slots": sl, "md": md}, J, noise="poisson", speed=speed)
                    recon = camera.finish(decoder(y)).clamp(0, 1)
                    p = detector.predict(recon)[0]
                    matches[name, s, src].append(match_image({k: x.cpu() for k, x in p.items()}, gt, classes))
        if i % 20 == 0:
            print(f"image {i}/{len(items)} ({seq} @ {c}), {n_labels[-1]} labels", flush=True)

    W = bootstrap_weights(len(items), args.n_boot)
    rows, by = [], {}
    for name, cap, *_ in runs:
        for s in args.strides:
            m = {src: Matches(matches[name, s, src]) for src in ("real", "interp")}
            val = {src: m[src].map50() for src in m}
            diff = np.array([m["real"].map50(w) - m["interp"].map50(w) for w in W])
            row = {"run": name, "capture": cap, "stride": s, "map50_real": val["real"],
                   "map50_interp": val["interp"], "diff": val["real"] - val["interp"],
                   "diff_lo": float(np.nanpercentile(diff, 2.5)), "diff_hi": float(np.nanpercentile(diff, 97.5)),
                   "n_images": len(items)}
            rows.append(row)
            by.setdefault(s, []).append(row)
    with open(out / "nfs_real_vs_interp.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {"n_images": len(items), "mean_labels_per_image": float(np.mean(n_labels)),
               "images_without_labels": int(sum(n == 0 for n in n_labels)),
               "kendall_tau": {s: kendall_tau([r["map50_real"] for r in rs], [r["map50_interp"] for r in rs])
                               for s, rs in by.items()},
               "mean_abs_diff": {s: float(np.mean([abs(r["diff"]) for r in rs])) for s, rs in by.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()

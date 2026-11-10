"""Stage 3 simulator validation (PLAN_V2). GPU; writes <out>/checks.json + PNGs.

    python scripts/v2_checks.py --argo $DATA/argoverse_hd_960 --nfs $DATA/nfs --out $P/results/v2_checks

1. RIFE throughput at 960x600.
2. Interpolation accuracy on Argoverse test videos: predict real frame t from
   t-1, t+1 (and from t-2, t+2) at timestep 0.5; PSNR vs the real frame, against a
   linear blend of the two neighbours.
3. Blur accuracy on NfS (real 240 fps): real blur = mean of the 8*s real 240 fps
   frames an exposure of s 30 fps intervals covers (linear light); ours = the same
   exposure synthesised as in training, from 30 fps samples only (every 8th frame)
   + RIFE sub-frames; baselines: the sharp centre frame (no blur) and a linear
   blend of the 30 fps samples (no motion-compensated interpolation).
4. Visual sheet: sharp target vs raw captures (no decoder, camera ISP only) for
   single_1 / single_8 / burst at J in {3, 30, 3000}, stride 1 and 4.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.io import ImageReadMode, decode_image, read_file
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.argo import ArgoClips                     # noqa: E402
from src.capture import srgb_to_linear, linear_to_srgb   # noqa: E402
from src.capture_v2 import CameraV2, to_slots      # noqa: E402
from src.data import nfs_frames                    # noqa: E402
from src.decoder import RawToneMap                 # noqa: E402
from src.interp import Interpolator                # noqa: E402
from src.isp import process_rgb, random_metadata, unprocess   # noqa: E402

M, R = 8, 2
N = M * R


def psnr(a, b):
    mse = (a.clamp(0, 1) - b.clamp(0, 1)).pow(2).flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp_min(1e-10)))


def sub_times(centre, stride, device):
    """Sub-frame times (in 30 fps frame units) of an exposure of `stride`
    intervals centred on `centre` -- identical to train.make_batch_v2."""
    k = (torch.arange(N, device=device, dtype=torch.float32) + 0.5) / N - 0.5
    return centre + k * stride


def check_speed(interp, dev):
    a = torch.rand(1, 5, 3, 600, 960, device=dev)
    t = sub_times(2.0, 4.0, dev)[None].expand(4, N).contiguous()
    clips = a.expand(4, -1, -1, -1, -1).contiguous()
    interp(clips, t)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        interp(clips, t)
    torch.cuda.synchronize()
    return {"rife_ms_per_batch_of_4x16": round((time.time() - t0) / 3 * 1000, 1)}


@torch.no_grad()
def check_interp(interp, argo_root, dev, n=60):
    ds = ArgoClips(argo_root, "test", max_stride=4, every=1)
    idx = torch.linspace(0, len(ds) - 1, n).long()
    res = {"rife_gap2": [], "blend_gap2": [], "rife_gap4": [], "blend_gap4": []}
    for i in idx.tolist():
        clip = ds[i][0].to(dev)[None]                       # [1, 5, 3, H, W], centre index 2
        real = clip[:, 2]
        for gap, (a, b) in ((2, (1, 3)), (4, (0, 4))):
            pair = torch.stack([clip[:, a], clip[:, b]], 1)
            pred = interp(pair, torch.tensor([[0.5]], device=dev))[:, 0]
            blend = linear_to_srgb((srgb_to_linear(clip[:, a]) + srgb_to_linear(clip[:, b])) / 2)
            res[f"rife_gap{gap}"].append(float(psnr(pred, real)))
            res[f"blend_gap{gap}"].append(float(psnr(blend, real)))
    return {k: round(sum(v) / len(v), 2) for k, v in res.items()} | {"n_frames": n}


def load(path, size):
    img = decode_image(read_file(str(path)), mode=ImageReadMode.RGB).float() / 255
    return F.interpolate(img[None], size=size, mode="bilinear", antialias=True, align_corners=False)[0]


@torch.no_grad()
def check_nfs_blur(interp, nfs_root, dev, seqs, per_seq=4, size=(540, 960)):
    out = {}
    for stride in (1, 2, 4):
        res = {"ours": [], "sharp": [], "blend30": []}
        half = 4 * stride                                    # 240 fps frames each side
        for seq in seqs:
            paths = nfs_frames(nfs_root, seq)
            centres = torch.linspace(17 + half, len(paths) - 18 - half, per_seq).long().tolist()
            for c in centres:
                # exposure [c - half, c + half] in 240 fps units: trapezoid over the
                # 2*half + 1 frame instants (half weight at the ends) keeps it centred on c
                real = torch.stack([load(paths[j], size) for j in range(c - half, c + half + 1)]).to(dev)
                w_real = torch.ones(2 * half + 1, device=dev)
                w_real[0] = w_real[-1] = 0.5
                w_real = (w_real / w_real.sum()).view(-1, 1, 1, 1)
                real_blur = linear_to_srgb((srgb_to_linear(real) * w_real).sum(0))[None]
                samples = torch.stack([load(paths[c + 8 * o], size) for o in (-2, -1, 0, 1, 2)]).to(dev)[None]
                times = sub_times(2.0, float(stride), dev)[None]
                sub = interp(samples, times)[0]
                ours = linear_to_srgb(srgb_to_linear(sub).mean(0))[None]
                # no interpolation: piecewise-linear blend of the 30 fps samples at the same times
                lo = times.floor().long().clamp(0, 3)[0]
                w = (times[0] - lo).view(-1, 1, 1, 1)
                lin = srgb_to_linear(samples[0])
                blend = linear_to_srgb(((1 - w) * lin[lo] + w * lin[lo + 1]).mean(0))[None]
                res["ours"].append(float(psnr(ours, real_blur)))
                res["sharp"].append(float(psnr(samples[:, 2], real_blur)))
                res["blend30"].append(float(psnr(blend, real_blur)))
        out[f"stride{stride}"] = {k: round(sum(v) / len(v), 2) for k, v in res.items()} | {"n": len(res["ours"])}
    return out


@torch.no_grad()
def visual_sheet(interp, argo_root, dev, out_png):
    ds = ArgoClips(argo_root, "test", max_stride=4, every=1)
    clip = ds[len(ds) // 3][0].to(dev)[None]
    md = random_metadata(1, torch.Generator().manual_seed(0), dev)
    target = process_rgb(unprocess(clip[:, 2], md, mosaic_out=False), md)
    rows = []
    for stride in (1.0, 4.0):
        sub = interp(clip, sub_times(2.0, stride, dev)[None])
        slots = to_slots(sub, md, M, torch.Generator(device=dev).manual_seed(0))
        for J in (3.0, 30.0, 3000.0):
            row = [target[0]]
            for cfg in ({"type": "single", "length": 1}, {"type": "single", "length": 8}, {"type": "burst", "n": M}):
                cam = CameraV2(cfg, M).to(dev)
                torch.manual_seed(0)
                y = cam({"slots": slots, "md": md}, torch.tensor([J], device=dev), noise="poisson")
                row.append(cam.finish(RawToneMap(cam.n)(y)).clamp(0, 1)[0])
            rows.append(torch.cat(row, 2))
    save_image(torch.cat(rows, 1)[None], out_png)
    return {"sheet": str(out_png), "layout": "rows: stride 1 then 4, each J = 3, 30, 3000; "
                                              "cols: sharp, single_1, single_8, burst (no decoder)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--argo", required=True)
    ap.add_argument("--nfs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    interp = Interpolator().to(dev)
    seqs = json.loads((Path(__file__).resolve().parents[1] / "configs" / "nfs_split.json").read_text())["test"]
    res = {"speed": check_speed(interp, dev)}
    print(res, flush=True)
    res["interp"] = check_interp(interp, args.argo, dev)
    print(res["interp"], flush=True)
    res["nfs_blur_psnr"] = check_nfs_blur(interp, args.nfs, dev, seqs)
    print(res["nfs_blur_psnr"], flush=True)
    res["visual"] = visual_sheet(interp, args.argo, dev, out / "capture_sheet.png")
    (out / "checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

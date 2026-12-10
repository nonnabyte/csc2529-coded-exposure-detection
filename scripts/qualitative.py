"""Qualitative comparison: what each capture's decoder shows the detector.

    python scripts/qualitative.py --root $RUNS/V2_fast --J 100 --stride 8 --out results/qualitative \
        --captures single_2_det single_8_det burst_det temporal_det cond_det

Picks the test frames with the most fast objects (blur >= 15 px over the full-open
exposure, one frame per video), renders every capture of <root>/J<J>_<capture> at that
stride with exact Poisson noise (same seed for every capture) and runs the frozen
detector. Per frame, two rows: the full reconstruction, and a crop around its fastest
object. Boxes: green = detection matching a ground-truth object (IoU >= 0.5, same
class), red = false detection, yellow dashed = missed ground truth. The first column
is the sharp target (what a noise-free, blur-free camera would give the detector).
Writes <out>/J<J>_s<stride>.png and .json (per-capture hits / misses on the shown frames).

With --dump DIR it also saves, per shown frame i and capture c, the full-resolution images
f<i>_<c>.png (after the decoder) and f<i>_<c>_raw.png (the same noisy capture without a
decoder: bilinear demosaic + camera ISP), f<i>_target.png, and boxes.json with every
detection (box, score, label, correct or not) and ground-truth box (found or not, blur in
px), so figures can be composed from clean images (scripts/report_figs.py).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.argo import MIN_BOX, box_speeds                                      # noqa: E402
from src.data import collate_targets                                          # noqa: E402
from src.decoder import RawToneMap                                            # noqa: E402
from src.evaluate import load_detector, load_run                              # noqa: E402
from src.train import code_condition, make_batch, make_dataset, render       # noqa: E402

FAST = 15.0
SCORE = 0.5


def pick_frames(ds, stride, n):
    """Indices of the n frames with the most fast objects, one per video."""
    best = {}
    for k, (uid, i) in enumerate(ds.items):
        _, frames = ds.videos[uid]
        fast = sum(1 for b, s in zip(frames[i]["boxes"], box_speeds(frames, i))
                   if not (b["iscrowd"] or b["ignore"]) and s * stride >= FAST
                   and b["box"][2] - b["box"][0] >= 4 * MIN_BOX)
        if fast > best.get(uid, (0, None))[0]:
            best[uid] = (fast, k)
    return [k for _, k in sorted(best.values(), reverse=True)[:n]]


def match(pred, gt):
    """-> (hit [n_pred] bool, found [n_gt] bool): greedy by score, IoU >= 0.5, same class."""
    keep = pred["scores"] >= SCORE
    boxes, labels = pred["boxes"][keep], pred["labels"][keep]
    hit = torch.zeros(len(boxes), dtype=torch.bool)
    found = torch.zeros(len(gt["boxes"]), dtype=torch.bool)
    if len(boxes) and len(found):
        iou = box_iou(boxes, gt["boxes"])
        iou[labels[:, None] != gt["labels"][None]] = 0
        for d in range(len(boxes)):                       # predictions come sorted by score
            j = int(torch.where(found, torch.zeros(()), iou[d]).argmax())
            if iou[d, j] >= 0.5 and not found[j]:
                hit[d], found[j] = True, True
    return boxes, hit, found


def draw(ax, img, boxes, hit, gt, found, window=None):
    ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
    for b, h in zip(boxes.tolist(), hit.tolist()):
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=0.9, ec="lime" if h else "red"))
    for b, f in zip(gt.tolist(), found.tolist()):
        if not f:
            ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, lw=0.8, ec="yellow", ls="--"))
    if window is not None:
        ax.set_xlim(window[0], window[2])
        ax.set_ylim(window[3], window[1])
    ax.set_xticks([])
    ax.set_yticks([])


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--J", type=float, required=True)
    ap.add_argument("--stride", type=float, required=True)
    ap.add_argument("--captures", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dump", help="directory for full-resolution images and boxes.json")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [Path(args.root) / f"J{args.J:g}_{c}" for c in args.captures]
    runs = [r for r in runs if (r / "ckpt_last.pt").exists()]
    cfg0 = load_run(runs[0], dev)[0]
    ds = make_dataset(cfg0, "test")
    idx = pick_frames(ds, args.stride, args.n)
    raw = collate_targets([ds[k] for k in idx])
    gts = [{k: v for k, v in t.items()} for t in raw[1]]

    cols, stats, raws = [], {}, {}
    for r in runs:
        cfg, camera, decoder, _ = load_run(r, dev)
        detector = load_detector(r, cfg, dev)
        g = torch.Generator(device=dev).manual_seed(args.seed)
        torch.manual_seed(args.seed)
        sub, target, J, v, targets = make_batch(raw, cfg, dev, g, speed=args.stride)
        if not cols:                                       # sharp target first (same for every run)
            cols.append(("sharp target", target.cpu(), [{k: x.cpu() for k, x in p.items()} for p in detector.predict(target)]))
        y = camera(sub, J, noise="poisson", speed=code_condition(cfg, v, targets))   # as train.render, split in two
        recon = camera.finish(decoder(y)).clamp(0, 1)
        name = r.name.split("_", 1)[1]
        if args.dump:                                      # the same capture without a decoder
            raws[name] = camera.finish(RawToneMap(getattr(camera, "n", 1))(y)).clamp(0, 1).cpu()
        cols.append((name, recon.cpu(), [{k: x.cpu() for k, x in p.items()} for p in detector.predict(recon)]))
        del camera, decoder, detector

    n = len(idx)
    fig, axes = plt.subplots(2 * n, len(cols), figsize=(3.2 * len(cols), 2.0 * 2 * n), squeeze=False)
    for i in range(n):
        gt = gts[i]
        blur = gt["speed"] * args.stride
        area = (gt["boxes"][:, 2] - gt["boxes"][:, 0]) * (gt["boxes"][:, 3] - gt["boxes"][:, 1])
        j = int((blur * (area > 400)).argmax())            # fastest object that is not tiny
        cx, cy = (gt["boxes"][j, :2] + gt["boxes"][j, 2:]) / 2
        H, W = cols[0][1].shape[-2:]
        hw = float(max(96.0, 1.5 * (gt["boxes"][j, 2] - gt["boxes"][j, 0])))
        x0 = float(min(max(cx - hw, 0), W - 2 * hw))
        y0 = float(min(max(cy - hw * 0.625, 0), H - 1.25 * hw))
        window = (x0, y0, x0 + 2 * hw, y0 + 1.25 * hw)
        fast = blur >= FAST
        for c, (name, imgs, preds) in enumerate(cols):
            boxes, hit, found = match(preds[i], gt)
            draw(axes[2 * i, c], imgs[i], boxes, hit, gt["boxes"], found)
            draw(axes[2 * i + 1, c], imgs[i], boxes, hit, gt["boxes"], found, window)
            axes[2 * i, c].add_patch(Rectangle((x0, y0), 2 * hw, 1.25 * hw, fill=False, lw=0.6, ec="white"))
            if i == 0:
                axes[0, c].set_title(name, fontsize=9)
            s = stats.setdefault(name, {"found": 0, "fast_found": 0, "false": 0, "gt": 0, "fast_gt": 0})
            s["found"] += int(found.sum()); s["fast_found"] += int((found & fast).sum())
            s["false"] += int((~hit).sum()); s["gt"] += len(found); s["fast_gt"] += int(fast.sum())
            axes[2 * i + 1, c].set_xlabel(f"found {int(found.sum())}/{len(found)}  fast {int((found & fast).sum())}/{int(fast.sum())}",
                                          fontsize=7)
    fig.suptitle(f"J = {args.J:g} e-, exposure = {args.stride:g} frame intervals; green: correct detection, "
                 f"red: false detection, yellow dashed: missed object", fontsize=9)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"J{args.J:g}_s{args.stride:g}"
    fig.savefig(stem.with_suffix(".png"), dpi=170)
    stem.with_suffix(".json").write_text(json.dumps({"frames": [list(ds.items[k]) for k in idx], "stats": stats}, indent=1) + "\n")
    print(stats)
    if args.dump:
        from torchvision.utils import save_image
        dump = Path(args.dump)
        dump.mkdir(parents=True, exist_ok=True)
        meta = {"J": args.J, "stride": args.stride, "frames": []}
        for i in range(n):
            gt = gts[i]
            entry = {"id": list(ds.items[idx[i]]), "captures": {},
                     "gt": {"boxes": gt["boxes"].tolist(), "labels": gt["labels"].tolist(),
                            "blur": (gt["speed"] * args.stride).tolist()}}
            for name, imgs, preds in cols:
                key = "target" if name == "sharp target" else name
                save_image(imgs[i], dump / f"f{i}_{key}.png")
                if key in raws:
                    save_image(raws[key][i], dump / f"f{i}_{key}_raw.png")
                boxes, hit, found = match(preds[i], gt)
                entry["captures"][key] = {"boxes": boxes.tolist(), "hit": hit.tolist(), "found": found.tolist()}
            meta["frames"].append(entry)
        (dump / "boxes.json").write_text(json.dumps(meta) + "\n")
        print(f"dumped {n} frames x {len(cols)} captures to {dump}")


if __name__ == "__main__":
    main()

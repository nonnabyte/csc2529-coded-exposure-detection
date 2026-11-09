"""Data -> M sharp sub-frames per captured frame (EXPERIMENT_PLAN, Sec. 5).

Settings:
  bdd   - Setting A: BDD100K daytime images with their real boxes, uniform
          motion in a random direction over the M slots (`pan_subframes`, on GPU).
  video - Setting B: Need for Speed (NFS) 240 fps, M consecutive frames, every
          `skip`-th frame (larger skip = faster motion); pseudo-labels.
  pan   - pilot: NFS single frames with uniform motion (pseudo-labels).

BDD100K layout (official zips): <root>/images/100k/{train,val}/*.jpg and
<root>/labels/det_20/det_{train,val}.json. configs/bdd_split.json freezes our
split (python -m src.data bdd <root>): official-train daytime -> train; official-val
daytime ranked by crc32 -> the first 1000 val, the rest test. Every BDD100K image
comes from a different video, so an image split is a video split.

NFS layout (as unpacked): <root>/<seq>/240/<seq>/00001.jpg ...
Sequences are split by name so no clip leaks between splits. The split is
frozen in configs/nfs_split.json (python -m src.data <root> writes it): all
sequences ranked by crc32 of their name, every 10th val, every 10th offset by
5 test, the rest train (10 / 10 / 80 for the 100 NFS sequences).
Labels are pseudo-labels from the frozen detector on the sharp middle frame.
"""
import json
import math
import sys
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image, read_file

SPLIT_FILE = Path(__file__).resolve().parents[1] / "configs" / "nfs_split.json"
BDD_SPLIT_FILE = SPLIT_FILE.with_name("bdd_split.json")
# BDD100K det_20 category -> COCO id (torchvision detector label space)
BDD_TO_COCO = {"pedestrian": 1, "rider": 1, "bicycle": 2, "car": 3, "motorcycle": 4,
               "bus": 6, "truck": 8,
               "person": 1, "bike": 2, "motor": 4}       # names in the 2018 label release
COCO_CLASSES = sorted(set(BDD_TO_COCO.values()))     # person, bicycle, car, motorcycle, bus, truck
BDD_SIZE = (360, 640)                                # H, W after resizing 1280x720


def available_sequences(root):
    return sorted(p.name for p in Path(root).iterdir() if (p / "240" / p.name).is_dir())


def make_split(seqs):
    ranked = sorted(seqs, key=lambda s: zlib.crc32(s.encode()))
    split = {"train": [], "val": [], "test": []}
    for i, s in enumerate(ranked):
        split["val" if i % 10 == 0 else "test" if i % 10 == 5 else "train"].append(s)
    return {k: sorted(v) for k, v in split.items()}


def nfs_sequences(root, split):
    have = set(available_sequences(root))
    if not have:
        raise FileNotFoundError(f"no NFS sequences under {root}")
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"{SPLIT_FILE} missing; run: python -m src.data {root}")
    wanted = json.loads(SPLIT_FILE.read_text())[split]
    missing = [s for s in wanted if s not in have]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {split} sequences missing under {root}: {missing[:5]}")
    return wanted


def nfs_frames(root, seq):
    return sorted((Path(root) / seq / "240" / seq).glob("*.jpg"))


def load_rgb(path):
    return decode_image(read_file(str(path)), mode=ImageReadMode.RGB).float() / 255


def crop(img, size, random):
    """[..., H, W] -> [..., size, size]; random or centre crop."""
    H, W = img.shape[-2:]
    if H < size or W < size:
        raise ValueError(f"image {H}x{W} smaller than crop {size}")
    if random:
        y = torch.randint(0, H - size + 1, ()).item()
        x = torch.randint(0, W - size + 1, ()).item()
    else:
        y, x = (H - size) // 2, (W - size) // 2
    return img[..., y:y + size, x:x + size]


class NFSPanFrames(Dataset):
    """Single sharp frames for the pan setting, cropped with a margin so the
    shifted sub-frames never leave the image. Every `stride`-th frame is used
    (consecutive 240 fps frames are nearly identical)."""

    def __init__(self, root, split, crop_size=256, margin=24, stride=8):
        self.random = split == "train"
        self.size = crop_size + 2 * margin
        self.files = [f for s in nfs_sequences(root, split) for f in nfs_frames(root, s)[::stride]]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return crop(load_rgb(self.files[i]), self.size, self.random)


class NFSClips(Dataset):
    """[M, 3, S, S] clips of real motion: frames start, start+skip, ...
    Train samples a random skip in [1, max_skip]; eval uses `skip`."""

    def __init__(self, root, split, M=16, crop_size=256, max_skip=4, skip=None, stride=None):
        self.M, self.size = M, crop_size
        self.random = split == "train"
        self.max_skip, self.skip = max_skip, skip
        span = M * (skip or max_skip)
        stride = stride or span
        self.seqs = [nfs_frames(root, s) for s in nfs_sequences(root, split)]
        self.index = [(q, start) for q, files in enumerate(self.seqs)
                      for start in range(0, len(files) - span + 1, stride)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        q, start = self.index[i]
        skip = (torch.randint(1, self.max_skip + 1, ()).item() if self.random
                else self.skip or self.max_skip)
        files = self.seqs[q][start:start + self.M * skip:skip]
        return crop(torch.stack([load_rgb(f) for f in files]), self.size, self.random)


def bdd_labels(root, official_split):
    """{image name: record} from the det_20 label JSON of one official split, or
    the 2018 per-image labels merged into the same format (scripts/bdd_merge_labels.py)."""
    path = Path(root) / "labels" / "det_20" / f"det_{official_split}.json"
    if not path.exists():
        path = Path(root) / "labels" / "merged" / f"det_{official_split}.json"
    return {r["name"]: r for r in json.loads(path.read_text())}


def bdd_targets(record, scale):
    """Boxes of the detector classes, scaled to the resized image; boxes under
    2 px on a side are dropped. Returns {boxes [N, 4] xyxy, labels [N]}."""
    boxes, labels = [], []
    for obj in record.get("labels") or []:
        cls = BDD_TO_COCO.get(obj.get("category"))
        b = obj.get("box2d")
        if cls is None or b is None:
            continue
        x1, y1, x2, y2 = (b["x1"] * scale, b["y1"] * scale, b["x2"] * scale, b["y2"] * scale)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append([x1, y1, x2, y2])
            labels.append(cls)
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64)}


def make_bdd_split(root, n_val=1000, timeofday="daytime"):
    keep = lambda recs: sorted(n for n, r in recs.items()
                               if (r.get("attributes") or {}).get("timeofday") == timeofday)
    val = sorted(keep(bdd_labels(root, "val")), key=lambda s: zlib.crc32(s.encode()))
    return {"train": keep(bdd_labels(root, "train")), "val": sorted(val[:n_val]),
            "test": sorted(val[n_val:])}


class BDDFrames(Dataset):
    """BDD100K images resized to 640x360 (sRGB [3, H, W]) with real boxes.
    split: train / val / test from configs/bdd_split.json, or night_val (all
    official-val night images, for the zero-shot realism check)."""

    def __init__(self, root, split, size=BDD_SIZE):
        self.root, self.size = Path(root), size
        official = "train" if split == "train" else "val"
        self.records = bdd_labels(root, official)
        if split == "night_val":
            self.names = sorted(n for n, r in self.records.items()
                                if (r.get("attributes") or {}).get("timeofday") == "night")
        else:
            if not BDD_SPLIT_FILE.exists():
                raise FileNotFoundError(f"{BDD_SPLIT_FILE} missing; run: python -m src.data bdd {root}")
            self.names = json.loads(BDD_SPLIT_FILE.read_text())[split]
        self.dir = self.root / "images" / "100k" / official

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = load_rgb(self.dir / name)
        scale = self.size[1] / img.shape[-1]
        img = F.interpolate(img[None], size=self.size, mode="bilinear", antialias=True,
                            align_corners=False)[0].clamp(0, 1)
        return img, bdd_targets(self.records[name], scale)


def collate_targets(batch):
    """(image, target) pairs -> (stacked images, list of targets)."""
    imgs, targets = zip(*batch)
    return torch.stack(imgs), list(targets)


def pan_subframes(big, speed, angle, M, size):
    """Uniform lateral motion. big: [B, 3, Hb, Wb]; speed: [B] pixels of motion
    per frame; angle: [B] radians. Slot t is shifted by ((t + 0.5)/M - 0.5) *
    speed along `angle`, so the sharp target (shift 0) is the frame centre.
    size: int (square centre crop) or (h, w); pixels shifted in from outside
    `big` repeat its border. Returns sub-frames [B, M, 3, h, w] and target [B, 3, h, w]."""
    B, C, Hb, Wb = big.shape
    h, w = (size, size) if isinstance(size, int) else size
    frac = (torch.arange(M + 1, device=big.device, dtype=big.dtype) + 0.5) / M - 0.5
    frac[-1] = 0.0                                             # last entry: target
    dx = frac[None] * (speed * torch.cos(angle))[:, None]      # [B, M+1] pixels
    dy = frac[None] * (speed * torch.sin(angle))[:, None]
    theta = torch.zeros(B, M + 1, 2, 3, device=big.device, dtype=big.dtype)
    theta[..., 0, 0] = w / Wb
    theta[..., 1, 1] = h / Hb
    theta[..., 0, 2] = 2 * dx / Wb
    theta[..., 1, 2] = 2 * dy / Hb
    grid = F.affine_grid(theta.view(-1, 2, 3), (B * (M + 1), C, h, w), align_corners=False)
    src = big[:, None].expand(B, M + 1, C, Hb, Wb).reshape(-1, C, Hb, Wb)
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    out = out.view(B, M + 1, C, h, w)
    return out[:, :M], out[:, M]


def inpaint(img, hole):
    """Fill `hole` ([B, 1, H, W] in {0, 1}) from its surroundings by coarse-to-fine
    normalized averaging (good enough for a background behind moving objects)."""
    keep = 1 - hole
    out = img * keep
    filled = keep.clone()
    for f in (64, 32, 16, 8, 4, 2):
        num = F.avg_pool2d(img * keep, f, ceil_mode=True)
        den = F.avg_pool2d(keep, f, ceil_mode=True)
        est = F.interpolate(num / den.clamp_min(1e-6), size=img.shape[-2:], mode="bilinear", align_corners=False)
        ok = F.interpolate((den > 0.05).float(), size=img.shape[-2:], mode="nearest")
        new = (1 - filled) * ok
        out = out + new * est
        filled = filled + new
    return out


def _translate(x, dx, dy, padding="zeros"):
    """x: [N, C, H, W]; shift by (dx, dy) px [N] (content moves by +d)."""
    N, C, H, W = x.shape
    theta = torch.zeros(N, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = 1
    theta[:, 1, 1] = 1
    theta[:, 0, 2] = -2 * dx / W
    theta[:, 1, 2] = -2 * dy / H
    grid = F.affine_grid(theta, (N, C, H, W), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode=padding, align_corners=False)


@torch.no_grad()
def object_subframes(img, boxes, obj_speed, obj_angle, bg_speed, bg_angle, M, max_objects=8,
                     min_size=8.0, feather=2.0):
    """Independent object motion (Setting A, follow-up 1). img: [B, 3, H, W]
    linear; boxes: list of [N_b, 4] xyxy. The `max_objects` largest boxes of each
    image (at least `min_size` px on both sides) are cut out as rectangular
    layers with feathered edges and move with their own speed / angle ([B, K], px
    per frame); everything else, with the holes inpainted, pans with the
    background (bg_speed / bg_angle [B]). Layers are composited far to near
    (by box bottom). Slot t is displaced by ((t + 0.5)/M - 0.5) * velocity, so the
    target (displacement 0) keeps every box where it is labelled.
    Returns sub-frames [B, M, 3, H, W] and target [B, 3, H, W]."""
    B, C, H, W = img.shape
    K = max_objects
    dev, dt = img.device, img.dtype
    ys = torch.arange(H, device=dev, dtype=dt).view(1, H, 1) + 0.5
    xs = torch.arange(W, device=dev, dtype=dt).view(1, 1, W) + 0.5
    masks = torch.zeros(B, K, 1, H, W, device=dev, dtype=dt)
    order = torch.zeros(B, K, device=dev, dtype=dt)
    for b, bx in enumerate(boxes):
        bx = bx.to(dev, dt)
        wh = bx[:, 2:] - bx[:, :2]
        bx = bx[(wh >= min_size).all(1)]
        bx = bx[torch.argsort((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1]), descending=True)][:K]
        for k, (x1, y1, x2, y2) in enumerate(bx):
            mx = ((xs - x1) / feather).clamp(0, 1) * ((x2 - xs) / feather).clamp(0, 1)
            my = ((ys - y1) / feather).clamp(0, 1) * ((y2 - ys) / feather).clamp(0, 1)
            masks[b, k, 0] = (mx * my)[0]
            order[b, k] = y2
    hole = (masks.amax(1) > 0).float()
    hole = F.max_pool2d(hole, 2 * int(feather) + 1, stride=1, padding=int(feather))
    bg = inpaint(img, hole)
    frac = (torch.arange(M + 1, device=dev, dtype=dt) + 0.5) / M - 0.5
    frac[-1] = 0.0                                             # last entry: target
    bdx = frac[None] * (bg_speed * torch.cos(bg_angle))[:, None]
    bdy = frac[None] * (bg_speed * torch.sin(bg_angle))[:, None]
    out = _translate(bg[:, None].expand(B, M + 1, C, H, W).reshape(-1, C, H, W),
                     bdx.reshape(-1), bdy.reshape(-1), "border").view(B, M + 1, C, H, W)
    for k in torch.argsort(order, dim=1).T:                   # far (small y2) to near, per image
        idx = torch.arange(B, device=dev)
        m = masks[idx, k]                                      # [B, 1, H, W]
        if not m.any():
            continue
        layer = torch.cat([img * m, m], 1)                     # premultiplied
        v, a = obj_speed[idx, k], obj_angle[idx, k]
        dx = frac[None] * (v * torch.cos(a))[:, None]
        dy = frac[None] * (v * torch.sin(a))[:, None]
        moved = _translate(layer[:, None].expand(B, M + 1, C + 1, H, W).reshape(-1, C + 1, H, W),
                           dx.reshape(-1), dy.reshape(-1)).view(B, M + 1, C + 1, H, W)
        out = out * (1 - moved[:, :, C:]) + moved[:, :, :C]
    return out[:, :M], out[:, M]


def sample_conditions(B, light_range, speed_range, device, generator=None):
    """Light: a fixed value or log-uniform over [lo, hi]; speed: uniform px/frame;
    angle: uniform."""
    u = torch.rand(3, B, device=device, generator=generator)
    if isinstance(light_range, (int, float)):
        light_range = (light_range, light_range)
    lo, hi = math.log(light_range[0]), math.log(light_range[1])
    light = torch.exp(lo + (hi - lo) * u[0])
    speed = speed_range[0] + (speed_range[1] - speed_range[0]) * u[1]
    angle = 2 * math.pi * u[2]
    return light, speed, angle


if __name__ == "__main__":
    if sys.argv[1] == "bdd":
        split = make_bdd_split(sys.argv[2])
        BDD_SPLIT_FILE.write_text(json.dumps(split, indent=0) + "\n")
        print({k: len(v) for k, v in split.items()}, "->", BDD_SPLIT_FILE)
    else:
        split = make_split(available_sequences(sys.argv[1]))
        SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n")
        print({k: len(v) for k, v in split.items()}, "->", SPLIT_FILE)

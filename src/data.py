"""Data: Need for Speed (NFS) 240 fps frames -> M sharp sub-frames per captured frame.

Two motion settings (proposal, "Data"):
  pan   - controlled uniform lateral motion: one sharp frame shifted along a
          random direction over the M slots (`pan_subframes`, runs on GPU).
  video - real motion: M consecutive 240 fps frames, every `skip`-th frame
          (larger skip = faster motion).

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


def pan_subframes(big, speed, angle, M, size):
    """Uniform lateral motion. big: [B, 3, Hb, Wb]; speed: [B] pixels of motion
    per frame; angle: [B] radians. Slot t is shifted by ((t + 0.5)/M - 0.5) *
    speed along `angle`, so the sharp target (shift 0) is the frame centre.
    Returns sub-frames [B, M, 3, size, size] and target [B, 3, size, size]."""
    B, C, Hb, Wb = big.shape
    frac = (torch.arange(M + 1, device=big.device, dtype=big.dtype) + 0.5) / M - 0.5
    frac[-1] = 0.0                                             # last entry: target
    dx = frac[None] * (speed * torch.cos(angle))[:, None]      # [B, M+1] pixels
    dy = frac[None] * (speed * torch.sin(angle))[:, None]
    theta = torch.zeros(B, M + 1, 2, 3, device=big.device, dtype=big.dtype)
    theta[..., 0, 0] = size / Wb
    theta[..., 1, 1] = size / Hb
    theta[..., 0, 2] = 2 * dx / Wb
    theta[..., 1, 2] = 2 * dy / Hb
    grid = F.affine_grid(theta.view(-1, 2, 3), (B * (M + 1), C, size, size), align_corners=False)
    src = big[:, None].expand(B, M + 1, C, Hb, Wb).reshape(-1, C, Hb, Wb)
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="border", align_corners=False)
    out = out.view(B, M + 1, C, size, size)
    return out[:, :M], out[:, M]


def sample_conditions(B, light_range, speed_range, device, generator=None):
    """Light: log-uniform electrons per slot; speed: uniform px/frame; angle: uniform."""
    u = torch.rand(3, B, device=device, generator=generator)
    lo, hi = math.log(light_range[0]), math.log(light_range[1])
    light = torch.exp(lo + (hi - lo) * u[0])
    speed = speed_range[0] + (speed_range[1] - speed_range[0]) * u[1]
    angle = 2 * math.pi * u[2]
    return light, speed, angle


if __name__ == "__main__":
    split = make_split(available_sequences(sys.argv[1]))
    SPLIT_FILE.write_text(json.dumps(split, indent=1) + "\n")
    print({k: len(v) for k, v in split.items()}, "->", SPLIT_FILE)

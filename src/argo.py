"""Argoverse-HD clips for the v2 pipeline (PLAN_V2, Stage 1).

Layout written by scripts/argo_prepare.py under <root>:
  frames/<official split>/<video uid>/<fid:04d>.jpg   960x600 sRGB
  annotations/<official split>.json                 {uid: {"frames": [{fid, t_ns, boxes}]}}
  split.json                                        train / val / test / dark video lists

A sample is the window of real 30 fps frames around a labelled centre frame t:
t-h ... t+h with h = ceil(max_stride / 2), so an exposure that spans `stride`
frame intervals centred on t can be interpolated from it (src/interp.py). The
target is the real frame t with its real boxes. Each box also gets its image
speed (px / frame interval): half the centre displacement of the same track
between t-1 and t+1 (one-sided at the ends of a track; 0 if seen once).
COCO "iscrowd" / "ignore" boxes are dropped.
"""
import json
import math
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image, read_file

MIN_BOX = 2.0                      # px; smaller boxes are dropped


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def box_speeds(frames, i):
    """Image speed (px / frame) of every box in frames[i] from its track's
    centres in frames[i-1] and frames[i+1]."""
    prev = {b["track"]: _centre(b["box"]) for b in frames[i - 1]["boxes"]} if i > 0 else {}
    nxt = {b["track"]: _centre(b["box"]) for b in frames[i + 1]["boxes"]} if i + 1 < len(frames) else {}
    out = []
    for b in frames[i]["boxes"]:
        c, p, n = _centre(b["box"]), prev.get(b["track"]), nxt.get(b["track"])
        if p is not None and n is not None:
            d = math.dist(p, n) / 2
        elif p is not None or n is not None:
            d = math.dist(c, p if p is not None else n)
        else:
            d = 0.0
        out.append(d)
    return out


class ArgoClips(Dataset):
    def __init__(self, root, split, max_stride=4, every=1, offset=0, flip=False):
        """split: train / val / test / dark. every / offset: use every n-th
        eligible centre frame (fixed lists for evaluation). flip: random
        horizontal flip of the clip and its boxes (training augmentation)."""
        self.root = Path(root)
        self.flip = flip
        meta = json.loads((self.root / "split.json").read_text())
        self.h = math.ceil(max_stride / 2)
        self.videos, self.items = {}, []
        anns = {}
        for uid in meta[split]:
            official = meta["official"][uid]
            if official not in anns:
                anns[official] = json.loads((self.root / "annotations" / f"{official}.json").read_text())
            frames = anns[official][uid]["frames"]
            self.videos[uid] = (official, frames)
            centres = range(self.h, len(frames) - self.h)
            self.items += [(uid, i) for i in list(centres)[offset::every]]

    def __len__(self):
        return len(self.items)

    def _load(self, official, uid, fid):
        path = self.root / "frames" / official / uid / f"{fid:04d}.jpg"
        return decode_image(read_file(str(path)), mode=ImageReadMode.RGB).float() / 255

    def __getitem__(self, k):
        uid, i = self.items[k]
        official, frames = self.videos[uid]
        clip = torch.stack([self._load(official, uid, frames[j]["fid"]) for j in range(i - self.h, i + self.h + 1)])
        speeds = box_speeds(frames, i)
        keep = [(b, s) for b, s in zip(frames[i]["boxes"], speeds)
                if not (b["iscrowd"] or b["ignore"])
                and b["box"][2] - b["box"][0] >= MIN_BOX and b["box"][3] - b["box"][1] >= MIN_BOX]
        target = {"boxes": torch.tensor([b["box"] for b, _ in keep], dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor([b["label"] for b, _ in keep], dtype=torch.int64),
                  "speed": torch.tensor([s for _, s in keep], dtype=torch.float32)}
        if self.flip and torch.rand(()) < 0.5:
            W = clip.shape[-1]
            clip = clip.flip(-1)
            b = target["boxes"]
            target["boxes"] = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], 1)
        return clip, target

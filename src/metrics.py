"""mAP@0.5 from per-image matches, with image-level bootstrap.

Follows pycocotools at a single IoU threshold: per class, detections are matched
greedily by score to unmatched ground truth with IoU >= 0.5; for an object-size
range, ground truth outside the range is "ignored" (matching it neither helps
nor hurts) and so are unmatched detections outside the range; at most 100
detections per image and class; AP is the 101-point interpolated precision;
mAP averages the classes that have ground truth. Box area replaces COCO's
segment area.

Per-image matches are computed once (`match_image`). AP over any multiset of
images is then a weighted cumulative sum over detections sorted once by score,
so bootstrap resamples (and paired resamples of two captures on the same
images) cost one weighted pass each (`Matches`).
"""
import numpy as np
import torch
from torchvision.ops import box_area, box_iou

AREAS = {"all": (0.0, 1e10), "small": (0.0, 32.0 ** 2), "medium": (32.0 ** 2, 96.0 ** 2),
         "large": (96.0 ** 2, 1e10)}
# v2: ground truth binned by its blur length during the exposure (px) = image speed
# (px / frame, from the tracks) x stride. Unlike area, a detection has no speed, so
# unmatched detections are never ignored: each bin's AP counts every false positive
# (a conservative, capture-independent choice).
BLUR_BINS = {"blur_static": (0.0, 1.0), "blur_slow": (1.0, 5.0), "blur_medium": (5.0, 15.0),
             "blur_fast": (15.0, 1e10)}
RECALLS = np.linspace(0, 1, 101)


def _match_one(d_boxes, d_scores, g_boxes, g_ignore, iou_thr):
    """One class, one size range. Returns (tp [n], ignored [n]) for detections
    in descending-score order (pycocotools evaluateImg)."""
    n_d = len(d_scores)
    tp = np.zeros(n_d, bool)
    ig = np.zeros(n_d, bool)
    if n_d == 0:
        return tp, ig
    order_g = np.argsort(g_ignore, kind="stable")          # non-ignored ground truth first
    g_ignore = g_ignore[order_g]
    iou = box_iou(d_boxes, g_boxes[order_g]).numpy() if len(order_g) else np.zeros((n_d, 0))
    taken = np.zeros(len(order_g), bool)
    for i in range(n_d):
        best, best_iou = -1, min(iou_thr, 1 - 1e-10)
        for j in range(len(order_g)):
            if taken[j]:
                continue
            if best > -1 and not g_ignore[best] and g_ignore[j]:
                break
            if iou[i, j] < best_iou:
                continue
            best, best_iou = j, iou[i, j]
        if best > -1:
            taken[best] = True
            tp[i] = True
            ig[i] = g_ignore[best]
    return tp, ig


def match_image(pred, gt, classes, iou_thr=0.5, max_dets=100, blur_scale=None):
    """pred: {boxes, scores, labels}; gt: {boxes, labels[, speed]} (CPU tensors).
    blur_scale: stride of the exposure; with gt["speed"] it adds BLUR_BINS ranges.
    Returns {class: {"scores": [n], "tp": {area: [n]}, "ig": {area: [n]},
    "n_gt": {area: int}}} with detections sorted by descending score."""
    out = {}
    for c in classes:
        dm = pred["labels"] == c
        d_scores = pred["scores"][dm]
        order = torch.argsort(d_scores, descending=True, stable=True)[:max_dets]
        d_boxes, d_scores = pred["boxes"][dm][order].float(), d_scores[order].float()
        g_boxes = gt["boxes"][gt["labels"] == c].float()
        g_blur = gt["speed"][gt["labels"] == c].numpy() * blur_scale \
            if blur_scale is not None and "speed" in gt else None
        g_area = box_area(g_boxes).numpy() if len(g_boxes) else np.zeros(0)
        d_area = box_area(d_boxes).numpy() if len(d_boxes) else np.zeros(0)
        rec = {"scores": d_scores.numpy(), "tp": {}, "ig": {}, "n_gt": {}}
        for name, (lo, hi) in AREAS.items():
            g_ig = (g_area < lo) | (g_area > hi)
            tp, ig = _match_one(d_boxes, d_scores, g_boxes, g_ig, iou_thr)
            ig |= ~tp & ((d_area < lo) | (d_area > hi))      # unmatched, outside the range
            rec["tp"][name], rec["ig"][name], rec["n_gt"][name] = tp, ig, int((~g_ig).sum())
        if g_blur is not None:
            for name, (lo, hi) in BLUR_BINS.items():
                g_ig = (g_blur < lo) | (g_blur >= hi)
                tp, ig = _match_one(d_boxes, d_scores, g_boxes, g_ig, iou_thr)
                rec["tp"][name], rec["ig"][name], rec["n_gt"][name] = tp, ig, int((~g_ig).sum())
        out[c] = rec
    return out


def _ap(tp, w, n_gt):
    """tp, w: detections sorted by descending score (w = image multiplicity)."""
    if n_gt <= 0:
        return np.nan
    if len(tp) == 0:
        return 0.0
    tps = np.cumsum(w * tp)
    fps = np.cumsum(w * (1 - tp))
    rec = tps / n_gt
    prec = tps / np.maximum(tps + fps, np.finfo(float).eps)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, RECALLS, side="left")
    return np.where(idx < len(prec), prec[np.minimum(idx, len(prec) - 1)], 0.0).mean()


class Matches:
    """Per-image matches of one capture on a fixed list of images."""

    def __init__(self, per_image):
        self.n = len(per_image)
        self.classes = sorted({c for m in per_image for c in m})
        self.data = {}
        self.ranges = sorted({a for m in per_image for r in m.values() for a in r["tp"]})
        for c in self.classes:
            for area in self.ranges:
                scores, tp, img = [], [], []
                n_gt = np.zeros(self.n)
                for i, m in enumerate(per_image):
                    r = m.get(c)
                    if r is None or area not in r["tp"]:
                        continue
                    keep = ~r["ig"][area]
                    scores.append(r["scores"][keep])
                    tp.append(r["tp"][area][keep])
                    img.append(np.full(int(keep.sum()), i))
                    n_gt[i] = r["n_gt"][area]
                scores = np.concatenate(scores) if scores else np.zeros(0)
                order = np.argsort(-scores, kind="mergesort")
                cat = lambda xs, dt: (np.concatenate(xs) if xs else np.zeros(0, dt))[order]
                self.data[c, area] = (cat(tp, bool).astype(float), cat(img, int), n_gt)

    def map50(self, weights=None, area="all"):
        """mAP@0.5; weights [n_images] = how often each image is counted."""
        w_img = np.ones(self.n) if weights is None else weights
        aps = []
        for c in self.classes:
            tp, img, n_gt = self.data[c, area]
            aps.append(_ap(tp, w_img[img], float((w_img * n_gt).sum())))
        aps = np.array(aps)
        return float(np.nanmean(aps)) if np.isfinite(aps).any() else float("nan")


def bootstrap_weights(n, n_boot=1000, seed=0):
    """[n_boot, n] multinomial image counts (the same draws pair two captures)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)


def cluster_bootstrap_weights(groups, n_boot=1000, seed=0):
    """[n_boot, n] image counts from resampling whole groups (e.g. videos) with
    replacement: every image of a group drawn r times is counted r times. Frames of
    one video are strongly correlated, so resampling images alone gives CIs that are
    too narrow."""
    _, g = np.unique(np.asarray(groups), return_inverse=True)
    G = g.max() + 1
    rng = np.random.default_rng(seed)
    return rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(float)[:, g]


def bootstrap_ci(stat, weights, alpha=0.05):
    """stat(w) -> float; returns (point estimate, lo, hi) percentile CI."""
    vals = np.array([stat(w) for w in weights])
    return float(stat(np.ones(weights.shape[1]))), *np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])

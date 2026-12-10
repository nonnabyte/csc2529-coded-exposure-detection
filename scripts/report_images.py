"""Image-based report figures, composed from the full-resolution dump of scripts/qualitative.py.

    python scripts/qualitative.py --root $RUNS/V2_fast --J 100 --stride 8 --n 6 --out plots \
        --dump results/qualitative_dump/J100_s8 --captures single_1_det single_2_det single_8_det burst_det temporal_det cond_det
    python scripts/report_images.py --out ../report/figures

results/qualitative_renders/J100_s8 holds the frames used here (JPEG copies of that dump, frames 1, 2, 5)
and boxes.json, so the figures can be rebuilt without a GPU.

Everything is laid out in inches on one canvas per figure, at the printed size (page width 6.9 in),
with the report's 8 pt serif text. Writes
  fig_teaser.pdf     shutter pattern, raw sensor capture and decoded image with detections for
                     four captures of one scene
  fig_pipeline.pdf   the simulator and training loop with real images at every stage, and the
                     captures compared
  fig_qual.pdf       three scenes x six captures, decoded images with detections
Detections: green = correct, red = false, yellow dashed = missed ground truth (as in qualitative.py).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

PAGE = 6.9
INK, MUTED, NAVY, BLUE, LIGHT = "#191919", "#555555", "#0e3d7e", "#2f6db5", "#eaf1fa"
OK, BAD, MISS = "#22c55e", "#ef4444", "#facc15"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9, "pdf.fonttype": 42, "savefig.pad_inches": 0.01})


def canvas(w, h):
    """One axes in inch units, origin at the bottom left."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, path):
    fig.savefig(path, dpi=450)
    plt.close(fig)


class Dump:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "boxes.json").read_text())

    def image(self, frame, name):
        p = self.root / f"f{frame}_{name}.png"                 # full dump; the repository keeps JPEG copies
        return Image.open(p if p.exists() else p.with_suffix(".jpg")).convert("RGB")

    def boxes(self, frame, capture):
        f = self.meta["frames"][frame]
        return f["captures"][capture], f["gt"]


def put(ax, img, x, y, w, crop=None, border=True):
    """Draw img (PIL) with its lower-left corner at (x, y) inches and width w; returns its height."""
    if crop is not None:
        img = img.crop(crop)
    h = w * img.size[1] / img.size[0]
    ax.imshow(np.asarray(img), extent=(x, x + w, y, y + h), interpolation="lanczos", zorder=2, aspect="auto")
    if border:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#444444", lw=0.4, zorder=5))
    return h


def draw_boxes(ax, det, gt, x, y, w, size, crop=None, lw=0.7):
    """Detections and missed ground truth over an image placed by put(); crop in image pixels."""
    cx0, cy0, cx1, cy1 = crop if crop is not None else (0, 0, *size)
    k = w / (cx1 - cx0)
    h = k * (cy1 - cy0)

    def rect(b, **kw):
        x0, y0, x1, y1 = max(b[0], cx0), max(b[1], cy0), min(b[2], cx1), min(b[3], cy1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        ax.add_patch(Rectangle((x + (x0 - cx0) * k, y + h - (y1 - cy0) * k), (x1 - x0) * k, (y1 - y0) * k,
                               fill=False, zorder=4, **kw))
    for b, f in zip(gt["boxes"], det["found"]):
        if not f:
            rect(b, ec=MISS, lw=lw, ls=(0, (2.2, 1.6)))
    for b, hit in zip(det["boxes"], det["hit"]):
        rect(b, ec=OK if hit else BAD, lw=lw)


def glyph(ax, x, y, code, w, h=0.13, burst=False):
    """Shutter pattern: 8 slots across width w; dark = open, '?' = learned."""
    s = w / len(code)
    for i, ch in enumerate(code):
        fc = {"1": NAVY, "0": "white", "?": "#b6d5f8"}[ch]
        ax.add_patch(Rectangle((x + i * s, y), s * (0.68 if burst else 0.9), h, fc=fc, ec="#7a7a7a", lw=0.35, zorder=3))
        if ch == "?":
            ax.text(x + i * s + s * 0.45, y + h / 2, "?", ha="center", va="center", fontsize=5.5, color=NAVY, zorder=4)


def arrow(ax, p, q, color=INK, lw=0.9, ls="-", rad=0.0, head=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={head / 10:.2f},head_width={head / 20:.2f}",
                                 mutation_scale=10, lw=lw, color=color, ls=ls, zorder=6,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------ teaser
def fig_teaser(d, codes, path, frame=1, crop=(0, 110, 784, 600)):
    cols = [("single_1_det", "Short exposure", "00010000", "sharp, but noisy"),
            ("single_8_det", "Long exposure", "11111111", "clean, but blurred"),
            ("single_2_det", "Best single exposure", "00011000", "the bar to beat"),
            ("temporal_det", "Learned code", codes["V2_fast/J100_temporal_det"][0], "becomes a single exposure")]
    gap, left = 0.07, 0.66
    w = (PAGE - left - gap * (len(cols) - 1)) / len(cols)
    ih = w * (crop[3] - crop[1]) / (crop[2] - crop[0])
    head = 0.54
    H = 2 * ih + 0.05 + head + 0.02
    fig, ax = canvas(PAGE, H)
    y_dec, y_raw = 0.02, 0.02 + ih + 0.05
    top = y_raw + ih
    ax.text(left - 0.08, y_raw + ih / 2, "Sensor\ncapture", ha="right", va="center", linespacing=1.05)
    ax.text(left - 0.08, y_dec + ih / 2, "Decoded,\nwith\ndetections", ha="right", va="center", linespacing=1.05)
    ax.text(left - 0.08, top + 0.125, "Shutter", ha="right", va="center")
    for c, (cap, title, code, note) in enumerate(cols):
        x = left + c * (w + gap)
        ax.text(x + w / 2, H - 0.01, title, ha="center", va="top", fontweight="bold")
        ax.text(x + w / 2, H - 0.165, note, ha="center", va="top", fontsize=8, color=MUTED, fontstyle="italic")
        gw = 1.0
        glyph(ax, x + (w - gw) / 2, top + 0.06, code, gw)
        put(ax, d.image(frame, cap + "_raw"), x, y_raw, w, crop)
        put(ax, d.image(frame, cap), x, y_dec, w, crop)
        det, gt = d.boxes(frame, cap)
        draw_boxes(ax, det, gt, x, y_dec, w, (960, 600), crop)
    save(fig, path)


# ------------------------------------------------------------------ pipeline
def block(ax, x, y, w, h, title, lines, learned=False, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.045", fc=BLUE if learned else LIGHT,
                                ec=NAVY, lw=0.7, zorder=3))
    col = "white" if learned else INK
    ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top", fontweight="bold", color=col, zorder=4, fontsize=8.2)
    ax.text(x + w / 2, y + h - 0.26, lines, ha="center", va="top", color=col, fontsize=fs, linespacing=1.1, zorder=4)


def fig_pipeline(d, codes, path, frame=1, cap="temporal_det"):
    H = 2.3
    fig, ax = canvas(PAGE, H)
    crop = (0, 110, 784, 600)
    tw, g = 0.86, 0.18                                       # thumbnail width, gap between stages
    th = tw * (crop[3] - crop[1]) / (crop[2] - crop[0])
    ym = 1.62                                              # centre line of the main row
    yt, bh = ym - th / 2, 0.74
    red = "#b42318"
    # (1) video sub-frames: a stack of the sharp frame
    x1 = 0.03
    for k in (2, 1, 0):
        put(ax, d.image(frame, "target"), x1 + 0.045 * k, yt + 0.045 * k, tw - 0.09, crop)
    ax.text(x1 + tw / 2, yt - 0.04, "video sub-frames $x_t$", ha="center", va="top", fontsize=8)
    # (2) shutter code
    x2, bw = x1 + tw + g, 0.88
    block(ax, x2, ym - bh / 2, bw, bh, "Shutter code $c$", "", learned=True)
    glyph(ax, x2 + 0.08, ym - 0.07, codes["V2_fast/J100_temporal_det"][0], bw - 0.16, h=0.11)
    ax.text(x2 + bw / 2, ym - 0.2, r"$\sum_t c_t\,x_t$", ha="center", va="center", color="white", fontsize=8, zorder=4)
    # (3) sensor
    x3, sw = x2 + bw + g, 0.8
    block(ax, x3, ym - bh / 2, sw, bh, "Sensor", "light level $J$\nshot, read and\nrow noise")
    # (4) raw capture
    x4 = x3 + sw + g
    put(ax, d.image(frame, cap + "_raw"), x4, yt, tw, crop)
    ax.text(x4 + tw / 2, yt - 0.04, "raw capture $y$", ha="center", va="top", fontsize=8)
    # (5) decoder: encoder-decoder shape
    x5, dw = x4 + tw + g, 0.68
    ax.add_patch(Polygon([(x5, ym + bh / 2), (x5 + dw / 2, ym + 0.13), (x5 + dw, ym + bh / 2), (x5 + dw, ym - bh / 2),
                          (x5 + dw / 2, ym - 0.13), (x5, ym - bh / 2)], closed=True, fc=BLUE, ec=NAVY, lw=0.7, zorder=3,
                         joinstyle="round"))
    ax.text(x5 + dw / 2, ym, "Decoder $D_\\theta$", ha="center", va="center", color="white", fontweight="bold", zorder=4,
            fontsize=7.6, bbox=dict(fc=BLUE, ec="none", pad=0.6))
    ax.text(x5 + dw / 2, ym - bh / 2 - 0.04, "U-Net", ha="center", va="top", fontsize=8)
    # (6) decoded image
    x6 = x5 + dw + g
    put(ax, d.image(frame, cap), x6, yt, tw, crop)
    ax.text(x6 + tw / 2, yt - 0.04, "decoded $D_\\theta(y)$", ha="center", va="top", fontsize=8)
    # (7) detector
    x7 = x6 + tw + g
    fw = PAGE - x7 - 0.03
    block(ax, x7, ym - bh / 2, fw, bh, "Detector $F$", "Faster\nR-CNN\n(frozen)", fs=7.6)
    for a, b in ((x1 + tw, x2), (x2 + bw, x3), (x3 + sw, x4), (x4 + tw, x5), (x5 + dw, x6), (x6 + tw, x7)):
        arrow(ax, (a + 0.025, ym), (b - 0.015, ym))
    # loss, its two targets, and the gradient path
    yl = 0.8
    xm7 = x7 + fw / 2
    lw_ = 1.86
    ax.add_patch(FancyBboxPatch((PAGE - 0.03 - lw_, yl - 0.13), lw_, 0.26, boxstyle="round,pad=0,rounding_size=0.04", fc="white",
                                ec=red, lw=0.7, zorder=6))
    ax.text(PAGE - 0.03 - lw_ / 2, yl, r"$\mathcal{L}=\mathcal{L}_{\rm det}(F(D_\theta(y)),b)+\lambda\Vert D_\theta(y)-x^\star\Vert_1$",
            ha="center", va="center", color=red, fontsize=7.4, zorder=7)
    arrow(ax, (xm7, ym - bh / 2 - 0.01), (xm7, yl + 0.14), color=red)
    arrow(ax, (x6 + tw / 2, yt - 0.17), (PAGE - 0.03 - lw_ + 0.12, yl + 0.14), color=red, rad=0.0)
    xl = PAGE - 0.03 - lw_
    ax.plot([xl, x2 + bw / 2], [yl, yl], c=red, lw=0.9, ls=(0, (3, 2)), zorder=5)
    arrow(ax, (x2 + bw / 2, yl), (x2 + bw / 2, ym - bh / 2 - 0.01), color=red, ls=(0, (3, 2)))
    arrow(ax, (x5 + dw / 2, yl), (x5 + dw / 2, ym - bh / 2 - 0.2), color=red, ls=(0, (3, 2)))
    ax.text((x2 + bw / 2 + x5 + dw / 2) / 2, yl - 0.04, "gradients train the code and the decoder (blue)", ha="center", va="top",
            color=red, fontsize=8, fontstyle="italic")
    ax.text(0.02, H - 0.01, "(a) Simulator and training loop", ha="left", va="top", fontweight="bold")
    # (b) captures compared
    ax.plot([0.02, PAGE - 0.02], [0.47, 0.47], c="#c8c8c8", lw=0.5)
    ax.text(0.02, 0.2, "(b) Captures\ncompared", ha="left", va="center", fontweight="bold", linespacing=1.05)
    caps = [("Single exposure", "00111100", False), ("Burst (8 readouts)", "11111111", True),
            ("Random flutter", "10011001", False), ("Learned code", "????????", False),
            ("Adaptive code", "????????", False)]
    x0, gw = 1.0, 0.86
    step = (PAGE - x0 - gw - 0.03) / 4
    for i, (name, code, burst) in enumerate(caps):
        xc = x0 + i * step
        ax.text(xc + gw / 2, 0.22, name, ha="center", va="bottom", fontsize=8.5)
        glyph(ax, xc, 0.05, code, gw, h=0.125, burst=burst)
    save(fig, path)


# ------------------------------------------------------------------ qualitative grid
def fig_qual(d, path, rows=((1, (0, 110, 784, 600)), (2, (330, 170, 960, 564)), (5, (0, 0, 800, 500)))):
    cols = [("target", "Sharp reference"), ("single_1_det", "Single, 1/8"), ("single_8_det", "Single, 8/8"),
            ("burst_det", "Burst of 8"), ("temporal_det", "Learned, fixed"), ("cond_det", "Learned, adaptive")]
    gap = 0.045
    w = (PAGE - gap * (len(cols) - 1)) / len(cols)
    hs = [w * (c[3] - c[1]) / (c[2] - c[0]) for _, c in rows]
    H = sum(hs) + gap * (len(rows) - 1) + 0.19
    fig, ax = canvas(PAGE, H)
    y = H - 0.19
    for (frame, crop), h in zip(rows, hs):
        y -= h
        for c, (cap, _) in enumerate(cols):
            x = c * (w + gap)
            put(ax, d.image(frame, cap), x, y, w, crop)
            det, gt = d.boxes(frame, cap)
            draw_boxes(ax, det, gt, x, y, w, (960, 600), crop, lw=0.55)
            n = sum(det["found"])
            ax.text(x + w - 0.03, y + 0.03, f"{n}/{len(gt['boxes'])} found", ha="right", va="bottom", fontsize=7, color="white",
                    zorder=7, bbox=dict(fc="black", ec="none", alpha=0.55, boxstyle="round,pad=0.15"))
        y -= gap
    for c, (_, title) in enumerate(cols):
        ax.text(c * (w + gap) + w / 2, H - 0.02, title, ha="center", va="top", fontweight="bold")
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="results/qualitative_renders/J100_s8")
    ap.add_argument("--codes", default="results/settingV2_fast/adaptive_codes.json")
    ap.add_argument("--out", default="../report/figures")
    args = ap.parse_args()
    d, codes, out = Dump(args.dump), json.load(open(args.codes)), Path(args.out)
    fig_teaser(d, codes, out / "fig_teaser.pdf")
    fig_pipeline(d, codes, out / "fig_pipeline.pdf")
    fig_qual(d, out / "fig_qual.pdf")
    print(f"wrote image figures to {out}")


if __name__ == "__main__":
    main()

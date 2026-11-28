"""Poster figures for the faster-motion grid (V2_fast), drawn from the committed result files.

    python scripts/poster_figs.py --out results/poster

Reads results/settingV2_fast/eval_seeds.csv (every run's eval.csv, seeds 0-2),
results/settingV2_fast/adaptive_codes.json (final code patterns) and, for the crops,
results/qualitative/J100_s8.png. Writes to --out:
  fig_motion.png     test mAP@50 against motion for every capture, J = 100 and 300 (mean and sd over seeds)
  fig_codes.png      learned shutter patterns per light level and motion bin
  fig_examples.png   what the detector sees around one fast object, per capture (crops of the qualitative figure)
  fig_problem.png    the short-exposure and long-exposure crops only
  fig_captures.png   shutter timelines of the captures compared
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAYS = {1: "#b5b5b5", 2: "#929292", 4: "#6e6e6e", 8: "#3d3d3d"}      # single exposures: longer = darker
SINGLE = {1: "1/8 of the frame time", 2: "2/8 of the frame time", 4: "4/8 of the frame time", 8: "the full frame time"}
# capture -> (label, color, linestyle, marker)
MAIN = {"temporal_det": ("Learned code (fixed)", BLUE, "-", "o"),
        "cond_det": ("Learned code, adapts to motion", ORANGE, "-", "s"),
        "blurcond_det": ("Learned code, adapts to object blur", ORANGE, "--", "D"),
        "burst_det": ("Burst of 8 short frames", AQUA, "-", "^")}
FS = 21

plt.rcParams.update({"font.family": "Arial", "font.size": FS, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
                     "legend.frameon": False, "text.color": INK})


def load_seeds(path):
    """-> {(capture, J, stride): [test mAP@50 per seed]}; capture is the run name without its J prefix."""
    out = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["split"] == "test":
            out[r["run"].split("_", 1)[1], float(r["J"]), float(r["speed"])].append(float(r["map50"]))
    return out


def fig_motion(data, path, Js=(100, 300), strides=(0, 2, 4, 8)):
    fig, axes = plt.subplots(1, len(Js), figsize=(15, 7.4), sharey=True)
    x = np.arange(len(strides))
    for ax, J in zip(axes, Js):
        for k in (1, 2, 4, 8):
            m = [np.mean(data[f"single_{k}_det", J, s]) for s in strides]
            ax.plot(x, m, "-", c=GRAYS[k], lw=2.5, marker="o", ms=6, zorder=2,
                    label=f"Single exposure, {SINGLE[k]}")
        for c, (lab, col, ls, mk) in MAIN.items():
            v = [data[c, J, s] for s in strides]
            m, sd = [np.mean(a) for a in v], [np.std(a, ddof=1) if len(a) > 1 else 0 for a in v]
            ax.errorbar(x, m, yerr=sd, c=col, ls=ls, lw=3, marker=mk, ms=10, mec="white", mew=1.5, capsize=4,
                        zorder=3, label=lab)
        ax.set_xticks(x, [f"{s:g}" for s in strides])
        ax.set_title(f"J = {J:g} photoelectrons per pixel", fontsize=FS + 2, loc="left", color=INK)
        ax.set_xlabel("Motion during the exposure (video frame intervals)")
    axes[0].set_ylabel("Detection accuracy (test mAP@50)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=FS - 2, columnspacing=2.5, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.25, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_code(ax, x, y, code, w=0.5, h=0.6):
    for i, ch in enumerate(code):
        ax.add_patch(Rectangle((x + i * w, y), w * 0.9, h, fc="#0e3d7e" if ch == "1" else "white", ec="#9a9a9a", lw=1.0))


def fig_codes(path_json, path, Js=(100, 300)):
    codes = json.load(open(path_json))
    cols = ["Fixed code"] + ["0 to 2", "2 to 4", "4 to 6", "6 to 8"]
    fig, ax = plt.subplots(figsize=(15, 2.9))
    for r, J in enumerate(Js):
        y = -r * 1.0
        ax.text(-0.4, y + 0.3, f"J = {J:g}", ha="right", va="center", fontsize=FS)
        pats = codes[f"V2_fast/J{J}_temporal_det"] + codes[f"V2_fast/J{J}_cond_det"]
        for c, p in enumerate(pats):
            draw_code(ax, c * 5.0 + (0.6 if c else 0), y, p)
    for c, t in enumerate(cols):
        ax.text(c * 5.0 + (0.6 if c else 0) + 2.0, 1.0, t, ha="center", va="bottom", fontsize=FS - 1, color=INK)
    ax.text(0.6 + 5.0 + 9.5, 1.85, "Adaptive code, by motion during the exposure (frame intervals)", ha="center", fontsize=FS - 2, color=MUTED)
    ax.set_xlim(-3.0, 25.2)
    ax.set_ylim(-1.3, 2.5)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def panel_crops(path_png, frame=0):
    """-> the zoomed panels of one frame of scripts/qualitative.py's figure, one PIL image per column."""
    from PIL import Image
    im = Image.open(path_png).convert("RGB")
    a = np.asarray(im.convert("L"))

    def runs(mask):                                        # first pixel of every dark panel-frame line
        idx = np.where(mask)[0]
        return [g[0] for g in np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)]

    ys = runs((a[:, 80:380] < 60).mean(1) > 0.9)           # 4 lines per frame: full row, then the zoomed row
    y0, y1 = ys[4 * frame + 2] + 3, ys[4 * frame + 3] - 1
    xs = runs((a[y0:y1] < 60).mean(0) > 0.9)
    return [im.crop((xs[2 * c] + 3, y0, xs[2 * c + 1] - 1, y1)) for c in range(len(xs) // 2)]


def fig_crops(crops, picks, path, shape, figsize):
    fig, axes = plt.subplots(*shape, figsize=figsize, squeeze=False)
    for ax, (c, title) in zip(axes.flat, picks):
        ax.imshow(crops[c])
        ax.set_title(title, fontsize=FS, color=INK)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_captures(path):
    """The captures compared: when the shutter is open within one frame time (8 slots)."""
    rows = [("Single exposure", "00111100", "1 readout, length tuned"),
            ("Burst", "11111111", "8 readouts, 8x read noise"),
            ("Random flutter", "10110100", "1 readout"),
            ("Learned code", "????????", "1 readout, trained pattern"),
            ("Adaptive code", "????????", "one pattern per motion level")]
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for r, (name, code, note) in enumerate(rows):
        y = -r
        ax.text(-0.3, y + 0.3, name, ha="right", va="center", fontsize=FS, linespacing=0.95)
        for i, ch in enumerate(code):
            gap = 0.72 if name == "Burst" else 0.9
            fc = {"1": "#0e3d7e", "0": "white", "?": "#9dc8f7"}[ch]
            ax.add_patch(Rectangle((i * 0.62, y), 0.62 * gap, 0.6, fc=fc, ec="#9a9a9a", lw=1.0))
            if ch == "?":
                ax.text(i * 0.62 + 0.28, y + 0.3, "?", ha="center", va="center", fontsize=FS - 3, color="#0e3d7e")
        ax.text(5.3, y + 0.3, note, ha="left", va="center", fontsize=FS - 1, color=MUTED)
    ax.annotate("", xy=(4.96, 0.95), xytext=(0, 0.95), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.5))
    ax.text(2.48, 1.08, "one frame time, 8 slots", ha="center", va="bottom", fontsize=FS - 2, color=MUTED)
    ax.set_xlim(-3.3, 9.9)
    ax.set_ylim(-4.2, 1.6)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results/poster")
    args = ap.parse_args()
    res, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_motion(load_seeds(res / "settingV2_fast" / "eval_seeds.csv"), out / "fig_motion.png")
    fig_codes(res / "settingV2_fast" / "adaptive_codes.json", out / "fig_codes.png")
    crops = panel_crops(res / "qualitative" / "J100_s8.png")
    fig_crops(crops, [(1, "Short: sharp but noisy"), (3, "Long: bright but blurred")],
              out / "fig_problem.png", (1, 2), (10.5, 3.7))
    fig_crops(crops, [(0, "Sharp reference"), (1, "Single, 1/8"), (3, "Single, full"),
                      (4, "Burst of 8"), (5, "Learned, fixed"), (6, "Learned, adaptive")],
              out / "fig_examples.png", (2, 3), (10.5, 5.0))
    fig_captures(out / "fig_captures.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()

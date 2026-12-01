"""Poster figures for the faster-motion grid (V2_fast), drawn from the committed result files.

    python scripts/poster_figs.py --out results/poster

Reads results/settingV2_checks/eval_all.csv (every run's eval.csv with its run root; the roots
V2_fast, V2_fast_seed1 and V2_fast_seed2 are seeds 0-2 of the reference grid),
results/settingV2_fast/adaptive_codes.json (final code patterns) and, for the crops,
results/qualitative/J100_s8.png. Writes to --out:
  fig_motion.png     test mAP@50 against motion for every capture, J = 100 and 300 (mean and sd over seeds)
  fig_codes.png      learned shutter patterns per light level and motion bin
  fig_examples.png   what the detector sees around one fast object, per capture (crops of the qualitative figure)
  fig_problem.png    the short-exposure and long-exposure crops only
  fig_captures.png   shutter timelines of the captures compared
Font sizes are chosen for a 24 x 36 in poster (see poster/build_poster.py for the placed widths).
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
BLUE, ORANGE, AQUA, NAVY = "#257de0", "#f47230", "#00b894", "#0e3d7e"
GRAYS = {1: "#b5b5b5", 2: "#929292", 4: "#6e6e6e", 8: "#3d3d3d"}      # single exposures: longer = darker
SINGLE = {1: "1/8 of frame", 2: "2/8", 4: "4/8", 8: "full frame"}
# capture -> (label, color, marker)
MAIN = {"temporal_det": ("Learned code (fixed)", BLUE, "o"),
        "cond_det": ("Learned code (adaptive)", ORANGE, "s"),
        "burst_det": ("Burst of 8", AQUA, "^")}
FS = 24

plt.rcParams.update({"font.family": "Arial", "font.size": FS, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
                     "legend.frameon": False, "text.color": INK})


def load_seeds(path):
    """-> {(capture, J, stride): [test mAP@50 per seed]} for the reference grid."""
    out = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["split"] == "test" and r["root"] in ("V2_fast", "V2_fast_seed1", "V2_fast_seed2"):
            out[r["run"].split("_", 1)[1], float(r["J"]), float(r["speed"])].append(float(r["map50"]))
    return out


def fig_motion(data, path, Js=(100, 300), strides=(0, 2, 4, 8)):
    fig, axes = plt.subplots(1, len(Js), figsize=(15, 5.75), sharey=True)
    x = np.arange(len(strides))
    for ax, J in zip(axes, Js):
        for k in (1, 2, 4, 8):
            m = [np.mean(data[f"single_{k}_det", J, s]) for s in strides]
            ax.plot(x, m, "-", c=GRAYS[k], lw=3, marker="o", ms=7, zorder=2, label=f"Single, {SINGLE[k]}")
        for c, (lab, col, mk) in MAIN.items():
            v = [data[c, J, s] for s in strides]
            m, sd = [np.mean(a) for a in v], [np.std(a, ddof=1) if len(a) > 1 else 0 for a in v]
            ax.errorbar(x, m, yerr=sd, c=col, lw=3.5, marker=mk, ms=13, mec="white", mew=1.5, capsize=5,
                        zorder=3, label=lab)
        ax.set_xticks(x, [f"{s:g}" for s in strides])
        ax.set_title(f"J = {J:g} photoelectrons per pixel", fontsize=FS, loc="left", color=INK)
        ax.set_xlabel("Motion during the exposure (frame intervals)")
    axes[0].set_ylabel("Test mAP@50")
    h, l = axes[0].get_legend_handles_labels()
    order = [0, 1, 2, 3, 4, 5, 6]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, fontsize=FS - 4,
               columnspacing=1.5, handlelength=1.8, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_code(ax, x, y, code, w=0.5, h=0.6, gap=0.9):
    for i, ch in enumerate(code):
        fc = {"1": NAVY, "0": "white", "?": "#9dc8f7"}[ch]
        ax.add_patch(Rectangle((x + i * w, y), w * gap, h, fc=fc, ec="#9a9a9a", lw=1.0))
        if ch == "?":
            ax.text(x + i * w + w * gap / 2, y + h / 2, "?", ha="center", va="center", fontsize=FS - 8, color=NAVY)


def fig_codes(path_json, path, Js=(100, 300)):
    codes = json.load(open(path_json))
    cols = ["Fixed code"] + ["0 to 2", "2 to 4", "4 to 6", "6 to 8"]
    fig, ax = plt.subplots(figsize=(15, 3.3))
    for r, J in enumerate(Js):
        y = -r * 1.0
        ax.text(-0.4, y + 0.3, f"J = {J:g}", ha="right", va="center", fontsize=FS)
        pats = codes[f"V2_fast/J{J}_temporal_det"] + codes[f"V2_fast/J{J}_cond_det"]
        for c, p in enumerate(pats):
            draw_code(ax, c * 5.0 + (0.6 if c else 0), y, p)
    for c, t in enumerate(cols):
        ax.text(c * 5.0 + (0.6 if c else 0) + 2.0, 0.95, t, ha="center", va="bottom", fontsize=FS - 1, color=INK)
    ax.text(0.6 + 5.0 + 9.5, 1.9, "Adaptive code, by motion during the exposure (frame intervals)", ha="center",
            fontsize=FS - 2, color=MUTED)
    ax.set_xlim(-3.2, 25.2)
    ax.set_ylim(-1.2, 2.7)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def panel_crops(path_png, frame=0, keep=(0.0, 1.0)):
    """-> the zoomed panels of one frame of scripts/qualitative.py's figure, one PIL image per
    column; keep = the vertical fraction of each panel to keep (top, bottom)."""
    from PIL import Image
    im = Image.open(path_png).convert("RGB")
    a = np.asarray(im.convert("L"))

    def runs(mask):                                        # first pixel of every dark panel-frame line
        idx = np.where(mask)[0]
        return [g[0] for g in np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)]

    ys = runs((a[:, 80:380] < 60).mean(1) > 0.9)           # 4 lines per frame: full row, then the zoomed row
    y0, y1 = ys[4 * frame + 2] + 3, ys[4 * frame + 3] - 1
    xs = runs((a[y0:y1] < 60).mean(0) > 0.9)
    t, b = int(y0 + keep[0] * (y1 - y0)), int(y0 + keep[1] * (y1 - y0))
    return [im.crop((xs[2 * c] + 3, t, xs[2 * c + 1] - 1, b)) for c in range(len(xs) // 2)]


def fig_crops(crops, picks, path, shape, figsize, fontsize=FS):
    fig, axes = plt.subplots(*shape, figsize=figsize, squeeze=False)
    for ax, (c, title) in zip(axes.flat, picks):
        ax.imshow(crops[c])
        ax.set_title(title, fontsize=fontsize, color=INK)
        ax.axis("off")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_captures(path):
    """The captures compared: when the shutter is open within one frame time (8 slots)."""
    cols = [("Single exposure", "00111100", "1 readout, tuned length"),
            ("Burst", "11111111", "8 readouts, more noise"),
            ("Random flutter", "10011001", "1 readout"),                # the pattern used in the runs
            ("Learned code", "????????", "1 readout, trained"),
            ("Adaptive code", "????????", "one code per motion level")]
    fig, ax = plt.subplots(figsize=(15, 2.25))
    for c, (name, code, note) in enumerate(cols):
        x = c * 5.2
        ax.text(x + 2.0, 0.85, name, ha="center", va="bottom", fontsize=FS - 2, color=INK, fontweight="bold")
        draw_code(ax, x, 0, code, gap=0.72 if name == "Burst" else 0.9)
        ax.text(x + 2.0, -0.2, note, ha="center", va="top", fontsize=FS - 7, color=MUTED)
    ax.set_xlim(-0.5, 25.3)
    ax.set_ylim(-0.95, 1.6)
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="results/poster")
    args = ap.parse_args()
    res, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_motion(load_seeds(res / "settingV2_checks" / "eval_all.csv"), out / "fig_motion.png")
    fig_codes(res / "settingV2_fast" / "adaptive_codes.json", out / "fig_codes.png")
    wide = panel_crops(res / "qualitative" / "J100_s8.png", keep=(0.04, 0.76))     # the cars, without the road
    fig_crops(wide, [(1, "Short exposure: sharp but noisy"), (3, "Long exposure: bright but blurred")],
              out / "fig_problem.png", (2, 1), (8.2, 8.3), fontsize=20)
    fig_crops(wide, [(0, "Sharp reference"), (3, "Single exposure, full"), (4, "Burst of 8"), (5, "Learned code")],
              out / "fig_examples.png", (1, 4), (15, 2.25), fontsize=FS - 3)
    fig_captures(out / "fig_captures.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()

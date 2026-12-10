"""Figures for the report (CVPR two-column format), drawn from the committed result files.

    python scripts/report_figs.py --out ../report/figures

Vector PDFs at their printed size (column 3.3 in, page 6.9 in) with 8 pt serif text, so nothing
is rescaled in LaTeX. Reads results/settingV2_checks/eval_all.csv (every run's eval rows with its
run root), results/settingV2_motion/motion.md (paired per-blur-bin differences, main grid),
results/settingV2_fast/adaptive_codes.json and results/qualitative/J100_s8.png. Writes
  fig_teaser.pdf    short vs long exposure, one scene
  fig_captures.pdf  shutter timelines of the captures compared
  fig_motion.pdf    test mAP@50 against motion for every capture, J = 10, 30, 100, 300
  fig_bins.pdf      learned code minus best single exposure, static vs fast objects, per J
  fig_codes.pdf     learned fixed and adaptive patterns at every light level
  fig_checks.pdf    robustness checks: capture minus best single exposure per change
  fig_examples.pdf  what the detector sees for six captures on one frame
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from poster_figs import panel_crops                                   # noqa: E402  (sets poster rcParams; reset below)

COL, PAGE = 3.3, 6.9
INK, MUTED, GRID, AXIS = "#191919", "#555555", "#e4e4e4", "#9a9a9a"
BLUE, ORANGE, AQUA, NAVY = "#257de0", "#f47230", "#00a888", "#0e3d7e"
GRAYS = {1: "#bdbdbd", 2: "#969696", 4: "#6b6b6b", 8: "#2f2f2f"}
SINGLE = {1: "1/8", 2: "2/8", 4: "4/8", 8: "8/8"}
MAIN = {"temporal_det": ("Learned code (fixed)", BLUE, "o"),
        "cond_det": ("Learned code (adaptive)", ORANGE, "s"),
        "burst_det": ("Burst of 8", AQUA, "^")}
STRIDES = (0.0, 2.0, 4.0, 8.0)

plt.rcdefaults()
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.6, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "savefig.pad_inches": 0.01})


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=400)
    plt.close(fig)


def load(path):
    """-> {(root, J, capture, stride): [test mAP@50 per seed]}; the seed roots of V2_fast are merged."""
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["split"] == "test":
            root = "V2_fast" if r["root"].startswith("V2_fast_seed") else r["root"]
            d[root, float(r["J"]), r["run"].split("_", 1)[1].replace("_gauss", ""), float(r["speed"])].append(float(r["map50"]))
    return d


def mean(d, root, J, cap, s):
    v = d.get((root, J, cap, s))
    return float(np.mean(v)) if v else None


# ---------------------------------------------------------------- motion
def fig_motion(d, path, Js=(10, 30, 100, 300)):
    """Per light level: every capture's test mAP@50 minus the best single exposure of that motion
    level (the zero line). The best length is written along the top; the full exposure is the dashed
    line, so its failure under motion is visible. Shared vertical axis."""
    fig, axes = plt.subplots(1, len(Js), figsize=(PAGE, 2.15), sharey=True)
    x = np.arange(len(STRIDES))
    lo, hi = -0.085, 0.034
    for ax, J in zip(axes, Js):
        singles = {k: np.array([mean(d, "V2_fast", J, f"single_{k}_det", s) for s in STRIDES]) for k in (1, 2, 4, 8)}
        best = np.max(np.array(list(singles.values())), axis=0)
        ax.axhspan(-0.015, 0.015, color="#ececec", lw=0, zorder=0)
        ax.axhline(0, c="#111111", lw=1.6, zorder=2)
        ax.plot(x, np.clip(singles[8] - best, lo + 0.004, None), c="#8a8a8a", lw=1.2, ls=(0, (4, 2)), zorder=2)
        for i in range(len(x)):                               # which exposure length is the best one here
            k = max(singles, key=lambda q: singles[q][i])
            ax.text(x[i], hi - 0.003, SINGLE[k], ha="center", va="top", fontsize=7.5, color="#111111")
        for off, (c, (_, col, mk)) in zip((-0.14, 0.0, 0.14), MAIN.items()):
            v = [d["V2_fast", J, c, s] for s in STRIDES]
            m = np.array([np.mean(a) for a in v]) - best
            sd = [np.std(a, ddof=1) if len(a) > 1 else 0 for a in v]
            below = m < lo                                    # off-scale points are drawn at the edge
            ax.errorbar(x + off, np.clip(m, lo + 0.004, None), yerr=sd, c=col, lw=1.1, marker=mk, ms=5, mec="white",
                        mew=0.6, capsize=2, elinewidth=0.9, zorder=3)
            for xi, mi in zip((x + off)[below], m[below]):
                ax.annotate(f"{mi:+.2f}", (xi, lo + 0.004), xytext=(0, 5), textcoords="offset points", ha="center",
                            fontsize=6.5, color=col)
        ax.set_xticks(x, [f"{s:g}" for s in STRIDES])
        ax.set_xlim(-0.45, 3.45)
        ax.set_ylim(lo, hi)
        ax.set_title(f"$J={J}$", pad=3)
        ax.grid(axis="x", visible=False)
        ax.set_yticks([-0.08, -0.06, -0.04, -0.02, 0, 0.02])
    axes[0].set_ylabel("mAP@50 $-$ best single exposure")
    fig.supxlabel("Motion during the exposure, $s$ (frame intervals)", y=-0.045, fontsize=9)
    handles = [Line2D([], [], c="#111111", lw=1.6, label="Best single exposure (length on top)"),
               Line2D([], [], c="#8a8a8a", lw=1.2, ls=(0, (4, 2)), label="Full exposure (8/8)")]
    handles += [Line2D([], [], c=col, lw=1.1, marker=mk, ms=5, mec="white", mew=0.6, label=lab) for lab, col, mk in MAIN.values()]
    handles.append(Patch(fc="#ececec", label="Seed spread"))
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.27), columnspacing=1.0, handlelength=1.5,
               handletextpad=0.4, fontsize=7.6)
    fig.subplots_adjust(wspace=0.07)
    save(fig, path)


# ---------------------------------------------------------------- per-blur-bin differences (main grid)
def parse_bins(md, capture="temporal_det"):
    """-> {(bin, J, stride): (diff, lo, hi)} from the 'capture - best single of the same bin' tables."""
    out, cur = {}, None
    for line in open(md):
        m = re.match(r"\*\*(\w+), (\w+) objects\*\*", line)
        if m:
            cur = m.group(2) if m.group(1) == capture else None
            strides = None
            continue
        if cur and line.startswith("| J |"):
            strides = [float(x) for x in re.findall(r"stride ([\d.]+)", line)]
        elif cur and strides and re.match(r"\| \d+ \|", line):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            for s, c in zip(strides, cells[1:]):
                g = re.match(r"([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]", c)
                if g:
                    out[cur, float(cells[0]), s] = tuple(float(v) for v in g.groups())
    return out


def fig_bins(md, path, Js=(3, 10, 30, 100, 300, 3000), stride=4.0):
    b = parse_bins(md)
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    x = np.arange(len(Js))
    ax.axhline(0, c=AXIS, lw=0.8, zorder=1)
    for off, name, col, mk, lab in ((-0.12, "static", "#3d3d3d", "o", "Static objects (blur $<1$ px)"),
                                    (0.12, "fast", ORANGE, "s", "Fast objects (blur $\\geq 15$ px)")):
        v = np.array([b[name, float(J), stride] for J in Js])
        ax.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], ls="none", c=col, marker=mk, ms=4,
                    mec="white", mew=0.5, capsize=2, elinewidth=0.9, label=lab, zorder=3)
    ax.set_xticks(x, [str(J) for J in Js])
    ax.set_xlabel("Light level $J$ (photoelectrons per pixel)", labelpad=1.5)
    ax.set_ylabel("mAP@50: code $-$ best single")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", handletextpad=0.3, borderaxespad=0.2)
    save(fig, path)


# ---------------------------------------------------------------- code patterns
def draw_code(ax, x, y, code, w=1.0, h=1.0, gap=0.88, q=6):
    for i, ch in enumerate(code):
        fc = {"1": NAVY, "0": "white", "?": "#b6d5f8"}[ch]
        ax.add_patch(Rectangle((x + i * w, y), w * gap, h, fc=fc, ec="#8a8a8a", lw=0.4))
        if ch == "?":
            ax.text(x + i * w + w * gap / 2, y + h / 2, "?", ha="center", va="center", fontsize=q, color=NAVY)


def fig_codes(path_json, path, Js=(10, 30, 100, 300)):
    codes = json.load(open(path_json))
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    xs = [0, 10.5, 19.5, 28.5, 37.5]
    for r, J in enumerate(Js):
        y = -r * 1.55
        ax.text(-1.0, y + 0.5, f"$J={J}$", ha="right", va="center")
        for x0, p in zip(xs, codes[f"V2_fast/J{J}_temporal_det"] + codes[f"V2_fast/J{J}_cond_det"]):
            draw_code(ax, x0, y, p)
    for x0, t in zip(xs, ["Fixed", "$s<2$", "$2$–$4$", "$4$–$6$", "$\\geq 6$"]):
        ax.text(x0 + 4, 1.5, t, ha="center", va="bottom")
    ax.plot([xs[1], xs[4] + 8], [3.1, 3.1], c=AXIS, lw=0.5)
    ax.text((xs[1] + xs[4] + 8) / 2, 3.3, "Adaptive, by motion $s$", ha="center", va="bottom")
    ax.set_xlim(-8.5, 45.8)
    ax.set_ylim(-4.9, 4.9)
    ax.axis("off")
    save(fig, path)


def fig_captures(path):
    cols = [("Single exposure", "00111100", "1 readout; length tuned"), ("Burst", "11111111", "8 readouts"),
            ("Random flutter", "10011001", "1 readout"), ("Learned code", "????????", "1 readout; trained"),
            ("Adaptive code", "????????", "one code per motion range")]
    fig, ax = plt.subplots(figsize=(PAGE, 0.72))
    for c, (name, code, note) in enumerate(cols):
        x = c * 13.2
        ax.text(x + 4, 1.45, name, ha="center", va="bottom", fontweight="bold")
        draw_code(ax, x, 0, code, gap=0.7 if name == "Burst" else 0.88)
        ax.text(x + 4, -0.45, note, ha="center", va="top", color=MUTED, fontsize=7)
    ax.set_xlim(-2.5, 63.3)
    ax.set_ylim(-1.9, 2.6)
    ax.axis("off")
    save(fig, path)


# ---------------------------------------------------------------- robustness checks
CHECKS = [("V2_fast", "Reference (3 seeds)"), ("V2_ft", "Fine-tuned detector"), ("V2_retina", "RetinaNet detector"),
          ("V2_nodec", "No decoder (fine-tuned detector)"), ("V2_bigunet", "Decoder twice as wide"),
          ("V2_m16", "16 shutter slots"), ("V2_fast_rs04", "Read noise $\\times 0.4$"),
          ("V2_fast_rs25", "Read noise $\\times 2.5$"), ("V2_fast_rs50", "Read noise $\\times 5$")]


def gaps(d, Js):
    """-> {(root, J, capture): capture - best single (per stride, picked on test), mean over strides}"""
    out = {}
    for root, _ in CHECKS:
        for J in Js:
            pool = {(root, k[2]) for k in d if k[0] == root and k[1] == J and k[2].startswith("single_")}
            if root == "V2_m16":                              # same scene rendering: k of 8 slots = 2k of 16
                pool |= {("V2_fast", k[2]) for k in d if k[0] == "V2_fast" and k[1] == J and k[2].startswith("single_")}
            if not pool or any(mean(d, r, J, c, s) is None for r, c in pool for s in STRIDES):
                continue
            best = [max(mean(d, r, J, c, s) for r, c in pool) for s in STRIDES]
            for c in MAIN:
                m = [mean(d, root, J, c, s) for s in STRIDES]
                if None not in m:
                    out[root, J, c] = float(np.mean([a - b for a, b in zip(m, best)]))
    return out


def fig_checks(d, path, Js=(100, 300)):
    g = gaps(d, Js)
    rows = [c for c in CHECKS if any(k[0] == c[0] for k in g)]
    fig, axes = plt.subplots(1, len(Js), figsize=(PAGE, 0.225 * len(rows) + 0.55), sharey=True)
    for ax, J in zip(axes, Js):
        ax.axvspan(-0.015, 0.015, color="#e6e6e6", zorder=0, lw=0)
        ax.axvline(0, color="#7a7a7a", lw=0.7, zorder=1)
        for i, (root, _) in enumerate(rows):
            for c, (_, col, mk) in MAIN.items():
                if (root, J, c) in g:
                    ax.plot(g[root, J, c], len(rows) - 1 - i, mk, c=col, ms=6.5, mec="white", mew=0.6, zorder=3)
        ax.set_yticks(range(len(rows)), [t for _, t in rows][::-1])
        ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=9)
        ax.grid(axis="x", visible=False)
        lo = min(-0.085, min(v for k, v in g.items()) - 0.008)
        ax.set_xlim(lo, 0.03)
        ax.set_xticks([-0.08, -0.06, -0.04, -0.02, 0, 0.02])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(f"$J={J}$", pad=3)
        ax.set_xlabel("mAP@50 $-$ best single exposure", labelpad=1.5)
        ax.spines["left"].set_visible(False)
    handles = [Line2D([], [], ls="none", c=col, marker=mk, ms=4.5, mec="white", mew=0.5, label=lab) for lab, col, mk in MAIN.values()]
    handles.append(Patch(fc="#e6e6e6", label="Seed spread ($\\pm 0.015$)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.58, -0.17), columnspacing=1.5, handletextpad=0.3)
    fig.subplots_adjust(wspace=0.08)
    save(fig, path)
    return g, rows


# ---------------------------------------------------------------- image crops
def fig_crops(crops, picks, path, shape, figsize):
    fig, axes = plt.subplots(*shape, figsize=figsize, squeeze=False)
    for ax, (c, title) in zip(axes.flat, picks):
        ax.imshow(crops[c], interpolation="lanczos")
        ax.set_title(title, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.03, hspace=0.16)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="../report/figures")
    args = ap.parse_args()
    res, out = Path(args.res), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(res / "settingV2_checks" / "eval_all.csv")
    fig_motion(d, out / "fig_motion.pdf")
    fig_bins(res / "settingV2_motion" / "motion.md", out / "fig_bins.pdf")
    fig_codes(res / "settingV2_fast" / "adaptive_codes.json", out / "fig_codes.pdf")
    fig_captures(out / "fig_captures.pdf")
    g, rows = fig_checks(d, out / "fig_checks.pdf")
    crops = panel_crops(res / "qualitative" / "J100_s8.png", keep=(0.04, 0.76))
    fig_crops(crops, [(1, "(a) Short exposure (1/8 of the frame)"), (3, "(b) Long exposure (full frame)")],
              out / "fig_teaser.pdf", (2, 1), (COL, 3.2))
    fig_crops(crops, [(0, "Sharp, noise-free reference"), (1, "Single exposure, 1/8"), (3, "Single exposure, 8/8"),
                      (4, "Burst of 8"), (5, "Learned code (fixed)"), (6, "Learned code (adaptive)")],
              out / "fig_examples.pdf", (2, 3), (PAGE, 2.5))
    for (root, t) in rows:                                   # numbers behind fig_checks, for the report's table
        print(f"{t:32s}", "  ".join(f"{c[:8]} " + "/".join(f"{g[root, J, c]:+.3f}" if (root, J, c) in g else "  -   "
                                                             for J in (100, 300)) for c in MAIN))
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()

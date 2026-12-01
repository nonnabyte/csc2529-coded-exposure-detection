"""Robustness checks on the faster-motion grid: does any network or sensor change let a learned code win?

    python scripts/checks_summary.py --csv results/settingV2_checks/eval_all.csv --out results/settingV2_checks

eval_all.csv holds every run's eval.csv with a leading `root` column (the run root under $RUNS):
V2_fast (+ _seed1, _seed2: frozen Faster R-CNN, the reference), V2_fast_gauss (the same models
evaluated with the Gaussian shot-noise approximation used in training), V2_ft (fine-tuned detector),
V2_retina (frozen RetinaNet), V2_nodec (no decoder, fine-tuned detector), V2_bigunet (2x wider U-Net),
V2_m16 (16 shutter slots), V2_fast_rs04 / _rs25 (read and row noise x 0.4 / x 2.5).

Per check, light level and stride: capture - best single exposure of the same stride (test mAP@50;
the best single is picked on test, an upper bound for any fixed exposure length). Writes
  summary.md       per-check tables of test mAP@50 and the differences
  fig_checks.png   the differences averaged over strides, one row per check
Every check has one training seed; the reference has three (their spread is the noise band).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STRIDES = (0.0, 2.0, 4.0, 8.0)
CHECKS = [("V2_fast", "Reference: frozen Faster R-CNN, U-Net, 8 slots (3 seeds)"),
          ("V2_ft", "Detector fine-tuned with the code"),
          ("V2_retina", "Different detector (RetinaNet)"),
          ("V2_nodec", "No decoder, fine-tuned detector"),
          ("V2_bigunet", "Decoder 2x wider"),
          ("V2_m16", "16 shutter slots"),
          ("V2_fast_rs04", "Read noise x 0.4"),
          ("V2_fast_rs25", "Read noise x 2.5"),
          ("V2_fast_gauss", "Training-noise model at test time")]
# capture -> (label, color, marker)
SHOW = {"temporal_det": ("Learned code (fixed)", "#257de0", "o"),
        "cond_det": ("Learned code (adaptive)", "#f47230", "s"),
        "burst_det": ("Burst of 8", "#00b894", "^")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load(path):
    """-> {(root, J, capture, stride): [test mAP@50 per seed]}"""
    d = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["split"] != "test":
            continue
        root = "V2_fast" if r["root"].startswith("V2_fast_seed") else r["root"]
        d[root, float(r["J"]), r["run"].split("_", 1)[1].replace("_gauss", ""), float(r["speed"])].append(float(r["map50"]))
    return d


def mean(d, root, J, cap, s):
    v = d.get((root, J, cap, s))
    return float(np.mean(v)) if v else None


def singles(d, root, J):
    """Single-exposure captures available to a check. V2_m16 renders the same scene as V2_fast, where
    k of 8 slots equals 2k of 16, so its singles are V2_fast's plus its own in-between lengths."""
    caps = {(root, k[2]) for k in d if k[0] == root and k[1] == J and k[2].startswith("single_")}
    if root == "V2_m16":
        caps |= {("V2_fast", k[2]) for k in d if k[0] == "V2_fast" and k[1] == J and k[2].startswith("single_")}
    return sorted(caps)


def best_single(d, root, J, s):
    return max(((mean(d, r, J, c, s), r, c) for r, c in singles(d, root, J)), key=lambda t: t[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/settingV2_checks/eval_all.csv")
    ap.add_argument("--out", default="results/settingV2_checks")
    ap.add_argument("--Js", nargs="+", type=float, default=[100, 300])
    args = ap.parse_args()
    d, out = load(args.csv), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    L = ["# Robustness checks on the faster-motion grid", "",
         "Test mAP@50 at strides 0 / 2 / 4 / 8. `best single` = the best single exposure of that stride, picked on "
         "test. Differences are capture - best single. One training seed per check; the reference has three "
         "(std 0.002-0.03, see results/settingV2_fast/summary.md)."]
    gap = {}                                                     # (root, J, capture) -> mean difference over strides
    for root, title in CHECKS:
        for J in args.Js:
            caps = sorted({k[2] for k in d if k[0] == root and k[1] == J})
            if not caps:
                continue
            best = [best_single(d, root, J, s) for s in STRIDES]
            L += ["", f"## {title}, J = {J:g}", "", "| capture | s=0 | s=2 | s=4 | s=8 | mean diff to best single |",
                  "|---|---|---|---|---|---|"]
            L.append("| best single | " + " | ".join(f"{b[0]:.3f} ({b[2].split('_')[1]})" for b in best) + " | |")
            for c in caps:
                m = [mean(d, root, J, c, s) for s in STRIDES]
                diff = float(np.mean([x - b[0] for x, b in zip(m, best)]))
                if not c.startswith("single_"):
                    gap[root, J, c] = diff
                L.append(f"| {c} | " + " | ".join(f"{x:.3f}" for x in m) + f" | {diff:+.3f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")

    plt.rcParams.update({"font.family": "Arial", "font.size": 23, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED})
    rows = [c for c in CHECKS if any(k[0] == c[0] for k in gap) and c[0] != "V2_fast_gauss"]   # that row: summary.md
    fig, axes = plt.subplots(1, len(args.Js), figsize=(15, 5.3), sharey=True)
    for ax, J in zip(np.atleast_1d(axes), args.Js):
        ax.axvspan(-0.015, 0.015, color="#e2e2e2", zorder=0)
        ax.axvline(0, color="#929292", lw=1.5, zorder=1)
        for i, (root, _) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.axhline(y, color=GRID, lw=1, zorder=0)
            for c, (lab, col, mk) in SHOW.items():
                if (root, J, c) in gap:
                    ax.plot(gap[root, J, c], y, mk, c=col, ms=16, mec="white", mew=1.5, zorder=3,
                            label=lab if i == 0 else None)
        ax.set_yticks(range(len(rows)), [t.split(":")[0] if t.startswith("Reference") else t for _, t in rows][::-1])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.set_xlim(-0.095, 0.04)
        ax.set_xticks([-0.08, -0.04, 0, 0.04])
        ax.set_title(f"J = {J:g} photoelectrons per pixel", fontsize=23, loc="left")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    fig.legend(h + [Patch(fc="#e2e2e2")], l + ["Seed spread (about 0.015)"], loc="lower center", ncol=4, frameon=False,
               fontsize=20, columnspacing=1.5, handletextpad=0.4)
    fig.text(0.5, 0.135, "Test mAP@50 minus the best single exposure (mean over motion levels)", ha="center", fontsize=21)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    fig.savefig(out / "fig_checks.png", dpi=200)
    print(f"wrote {out}/summary.md and fig_checks.png")


if __name__ == "__main__":
    main()

"""v2 results split by object motion: does a capture trade still objects for fast ones?

    python -m src.analyze_motion --root $RUNS/V2_main --out results/settingV2_motion

Grid mAP@50 is dominated by static and slow objects, so it hides what the exposure
does to fast ones. Here every capture gets one mAP@50 per blur bin (metrics.BLUR_BINS:
ground-truth blur length of the full-open exposure = track speed x stride), read from
the per-image dumps of src/evaluate.py, with video-level bootstrap CIs. Within a
(J, stride) cell a bin holds the same ground-truth objects for every capture, so
captures are compared on identical objects and the differences are paired.
Writes to --out:
  motion.csv            capture, J, stride, bin, n_gt, map50, lo, hi
  motion.md             ground-truth counts, per-bin tables, learned code - best single
  fig_tradeoff.png      static-bin vs fast-bin mAP@50 per (J, stride); the detection-trained
                        singles form the exposure-length curve a code has to beat

The best single of a bin is picked on test in that bin (an upper bound for any fixed
exposure length: no selection noise in favour of the learned code).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import LEARNED, SINGLES_DET, ci, load_dump, video_ids
from .metrics import BLUR_BINS, Matches, cluster_bootstrap_weights

BINS = list(BLUR_BINS)
ADAPTIVE = ["cond_det", "blurcond_det", "flinit_det", "flutter_det", "burst_det", "burst2_det", "burst4_det"]  # V2_fast
CAPS = SINGLES_DET + LEARNED + ["burst"] + ADAPTIVE


def cell(root, capture, J, stride, weights):
    """-> {bin: (n_gt, point mAP@50, bootstrap vector)} or None if the run has no dump."""
    dump = load_dump(Path(root) / f"J{J:g}_{capture}" / "eval" / f"test_v{stride:g}.pt")
    if dump is None:
        return None
    m = Matches(dump["matches"])
    assert m.n == weights.shape[1], (capture, J, stride, m.n, weights.shape)
    out = {}
    for b in BINS:
        if b not in m.ranges:
            return None
        n_gt = int(sum(m.data[c, b][2].sum() for c in m.classes))
        out[b] = (n_gt, m.map50(area=b), np.array([m.map50(w, area=b) for w in weights]))
    return out


def best_single(res, J, s, b):
    """Detection-trained single with the highest test mAP@50 in this bin, or None."""
    have = [c for c in SINGLES_DET if (c, J, s) in res and np.isfinite(res[c, J, s][b][1])]
    return max(have, key=lambda c: res[c, J, s][b][1]) if have else None


def fig_tradeoff(res, Js, strides, path):
    fig, axes = plt.subplots(len(strides), len(Js), figsize=(3.1 * len(Js), 2.9 * len(strides)), squeeze=False)
    style = {"temporal_det": ("C3", "*"), "temporal_rec": ("C3", "x"), "pixel_det": ("C0", "*"),
             "pixel_rec": ("C0", "x"), "burst": ("C2", "s"), "burst_det": ("C2", "D"), "cond_det": ("C1", "*"),
             "blurcond_det": ("C4", "*"), "flinit_det": ("C5", "^"), "flutter_det": ("C6", "v"),
             "burst2_det": ("C8", "D"), "burst4_det": ("C9", "D")}
    for r, s in enumerate(strides):
        for q, J in enumerate(Js):
            ax = axes[r, q]
            pts = [(c, res[c, J, s]) for c in SINGLES_DET if (c, J, s) in res]
            ax.plot([p["blur_static"][1] for _, p in pts], [p["blur_fast"][1] for _, p in pts], "-o", c="0.4", ms=3,
                    label="single k, det-trained")
            for c, p in pts:
                ax.annotate(c.split("_")[1], (p["blur_static"][1], p["blur_fast"][1]), fontsize=6,
                            xytext=(2, 2), textcoords="offset points")
            for c, (col, mk) in style.items():
                if (c, J, s) not in res:
                    continue
                p = res[c, J, s]
                (xl, xh), (yl, yh) = ci(p["blur_static"][2]), ci(p["blur_fast"][2])
                x, y = p["blur_static"][1], p["blur_fast"][1]
                ax.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], c=col, marker=mk, ms=7,
                            lw=0.6, capsize=1.5, label=c)
            ax.set_title(f"J = {J:g}, stride {s:g}", fontsize=8)
            ax.tick_params(labelsize=6)
            if r == len(strides) - 1:
                ax.set_xlabel("mAP@50, static objects", fontsize=7)
            if q == 0:
                ax.set_ylabel("mAP@50, fast objects", fontsize=7)
    axes[0, 0].legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--Js", nargs="+", type=float, default=[3, 10, 30, 100, 300, 3000])
    ap.add_argument("--strides", nargs="+", type=float, default=[1, 2, 4])
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = video_ids(args.root, "test")

    res = {}
    for s in args.strides:
        w = cluster_bootstrap_weights(groups, args.n_boot, seed=int(10 * s))   # shared: paired across captures
        for J in args.Js:
            for c in CAPS:
                r = cell(args.root, c, J, s, w)
                if r is not None:
                    res[c, J, s] = r
            print(f"stride {s:g} J {J:g} done", flush=True)

    with open(out / "motion.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["capture", "J", "stride", "bin", "n_gt", "map50", "lo", "hi"])
        for (c, J, s), r in res.items():
            for b in BINS:
                n, p, v = r[b]
                wr.writerow([c, f"{J:g}", f"{s:g}", b, n, f"{p:.4f}", *(f"{x:.4f}" for x in ci(v))])

    L = ["# v2: test mAP@50 by object motion", "",
         "Bins by the blur length of the full-open exposure (track speed x stride, px): static < 1, slow 1-5, "
         "medium 5-15, fast >= 15. Detections that match no ground truth count as false positives in every bin. "
         f"95% CIs: video-level bootstrap ({args.n_boot} resamples), paired across captures.", "",
         "## Ground-truth objects per bin (test, all classes)", "",
         "| stride | " + " | ".join(b.split("_")[1] for b in BINS) + " |", "|---|" + "---|" * len(BINS)]
    for s in args.strides:
        r = next((res[k] for k in res if k[2] == s), None)
        if r is not None:
            L.append(f"| {s:g} | " + " | ".join(str(r[b][0]) for b in BINS) + " |")
    for b in BINS:
        for s in args.strides:
            L += ["", f"## {b.split('_')[1]} objects, stride {s:g}", "",
                  "| capture | " + " | ".join(f"J={J:g}" for J in args.Js) + " |", "|---|" + "---|" * len(args.Js)]
            for c in CAPS:
                cells = []
                for J in args.Js:
                    if (c, J, s) in res:
                        _, p, v = res[c, J, s][b]
                        lo, hi = ci(v)
                        cells.append(f"{p:.3f} [{lo:.3f}, {hi:.3f}]")
                    else:
                        cells.append("-")
                L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Capture - best detection-trained single of the same bin (picked on test)", "",
          "mAP@50 difference [95% paired CI]; * = CI excludes 0; (k) = exposure length of that single."]
    for c in [c for c in LEARNED + ADAPTIVE if any(k[0] == c for k in res)]:
        for b in BINS:
            L += ["", f"**{c}, {b.split('_')[1]} objects**", "",
                  "| J | " + " | ".join(f"stride {s:g}" for s in args.strides) + " |",
                  "|---|" + "---|" * len(args.strides)]
            for J in args.Js:
                cells = []
                for s in args.strides:
                    ref = best_single(res, J, s, b)
                    if (c, J, s) not in res or ref is None:
                        cells.append("-")
                        continue
                    d = res[c, J, s][b][2] - res[ref, J, s][b][2]
                    lo, hi = ci(d)
                    p = res[c, J, s][b][1] - res[ref, J, s][b][1]
                    cells.append(f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''} ({ref.split('_')[1]})")
                L.append(f"| {J:g} | " + " | ".join(cells) + " |")
    (out / "motion.md").write_text("\n".join(L) + "\n")
    fig_tradeoff(res, args.Js, args.strides, out / "fig_tradeoff.png")
    print(f"{len(res)} cells -> {out}")


if __name__ == "__main__":
    main()

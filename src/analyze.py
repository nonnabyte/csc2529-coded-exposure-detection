"""Setting A results: baselines, winner map, gains with paired CIs, theory, codes.

    python -m src.analyze --roots $RUNS/A_s0 $RUNS/A_s1 $RUNS/A_s2 --out results/settingA

The first root is the main grid (seed 0); its run dirs are J<J>_<capture> with
<run>/eval.csv and per-image dumps <run>/eval/<split>_v<speed>.pt from
src/evaluate.py, and optionally <root>/sharp.csv (sharp-target reference).
Later roots only add seed spread. Writes to --out:
  eval.csv                every main-grid row (val + test)
  summary.md              tables: test mAP@50 per (J, v), baselines, gains, winners, Kendall tau, seeds
  codes.json              final binary code + stats of every coded run
  theory.csv              Tendero & Morel predicted vs measured RMSE ratio, temporal codes
  fig_map_vs_J.png        mAP@50 vs J per speed, 95% bootstrap CIs
  fig_winner_map.png      best capture per (J, v) on test, ties = paired CI contains 0
  fig_gain_<ref>.png      capture - baseline, paired CI; ref = tuned / oracle single exposure,
                          and tuned_det / oracle_det (single exposure + detection-trained decoder)
  fig_theory.png          predicted vs measured RMSE ratio to the best snapshot
  fig_codes.png           learned codes per J

Baselines (EXPERIMENT_PLAN, Sec. 6, with the fairness fix): the *tuned* single
exposure picks one k per J (best val mAP averaged over speeds), like a camera
that meters light but cannot see motion; the *oracle* picks k per (J, v) on val.
Both are then read off the test split, so selection never sees test images.
"""
import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .evaluate import load_run
from .metrics import Matches, bootstrap_weights, cluster_bootstrap_weights
from .theory import code_stats, gain_over_best_snapshot

SINGLES = ["single_1", "single_2", "single_4", "single_8"]
FIXED = SINGLES + ["burst", "flutter"]
LEARNED = ["temporal_det", "temporal_rec", "pixel_det", "pixel_rec"]
SINGLES_DET = [f"single_{k}_det" for k in (1, 2, 3, 4, 8)]   # control: fixed code, detection-trained decoder
FOLLOW = ["cond_det", "flutter_det", "m16_temporal_det", "m16_flinit_det", "burst_det"] + \
    [f"m16_single_{k}_det" for k in (2, 3, 4, 6, 8)] + \
    ["blurcond_det", "flinit_det",             # V2_fast: code per image-blur bin; temporal code from a flutter init
     "burst2_det", "burst4_det"]               # V2_fast: bursts of 2 / 4 readouts (how many readouts are needed?)
SINGLES_FT = [f"single_{k}_ft" for k in (1, 2, 3, 4, 8)]     # no decoder, fine-tuned detector
CAPTURES = FIXED + LEARNED + SINGLES_DET + FOLLOW + SINGLES_FT
POOLS = {"tuned": SINGLES, "oracle": SINGLES, "tuned_det": SINGLES_DET, "oracle_det": SINGLES_DET,
         "tuned_ft": SINGLES_FT, "oracle_ft": SINGLES_FT}
BASELINES = ["tuned", "oracle", "tuned_det", "oracle_det", "tuned_ft", "oracle_ft", "oracle_test", "oracle_det_test"]
RUN_NAME = re.compile(r"^J(\d+(?:\.\d+)?)_(.+)$")
METRICS = ("map50", "map50_small", "map50_medium", "map50_large", "psnr", "ssim")
BLUR = ("map50_blur_static", "map50_blur_slow", "map50_blur_medium", "map50_blur_fast")
# set by --v2: Argoverse-HD, motion axis = stride (real frame intervals per exposure)
AXIS = {"label": "speed (px / frame)", "short": "v",
        "title": "Setting A: BDD100K daytime + synthetic uniform motion",
        "units": "Test split, Poisson noise, sigma_r = 2, M = 8. J = mean e- per pixel per full-open frame; "
                 "v = px of motion per frame.", "ci": "image"}


# -- loading ------------------------------------------------------------------
def read_root(root):
    """-> rows of the main grid in `root` (run dirs named J<J>_<capture>)."""
    rows = []
    for f in sorted(Path(root).glob("J*_*/eval.csv")):
        m = RUN_NAME.match(f.parent.name)
        if not m or m.group(2) not in CAPTURES:
            continue
        for r in csv.DictReader(open(f)):
            if r["run"] != f.parent.name:          # e.g. rows of a non-final ckpt
                continue
            r.update(capture=m.group(2), J=float(m.group(1)), speed=float(r["speed"]),
                     **{k: float(r[k]) for k in METRICS})
            rows.append(r)
    return rows


def table(rows, split, metric="map50"):
    """-> Js, speeds, {capture: [nJ, nV]} (NaN where missing)."""
    rows = [r for r in rows if r["split"] == split]
    Js = sorted({r["J"] for r in rows})
    speeds = sorted({r["speed"] for r in rows})
    out = {}
    for r in rows:
        a = out.setdefault(r["capture"], np.full((len(Js), len(speeds)), np.nan))
        a[Js.index(r["J"]), speeds.index(r["speed"])] = r[metric]
    return Js, speeds, out


class Boot:
    """Bootstrap mAP@50 vectors per (capture, J, speed) on test, lazily from the
    per-image dumps. One weight matrix per speed cell, shared by every capture, so
    differences are paired (same resampled images). groups: one id per image (its
    video); if given, whole videos are resampled instead of single images."""

    def __init__(self, root, n_boot, split="test", groups=None):
        self.root, self.n_boot, self.split, self.groups = Path(root), n_boot, split, groups
        self.cache, self.weights = {}, {}

    def __call__(self, capture, J, speed):
        key = (capture, J, speed)
        if key not in self.cache:
            dump = load_dump(self.root / f"J{J:g}_{capture}" / "eval" / f"{self.split}_v{speed:g}.pt")
            if dump is None:
                self.cache[key] = None
                return None
            m = Matches(dump["matches"])
            if (m.n, speed) not in self.weights:
                if self.groups is None:
                    w = bootstrap_weights(m.n, self.n_boot, seed=int(10 * speed))
                else:
                    assert len(self.groups) == m.n, (len(self.groups), m.n)
                    w = cluster_bootstrap_weights(self.groups, self.n_boot, seed=int(10 * speed))
                self.weights[m.n, speed] = w
            w = self.weights[m.n, speed]
            self.cache[key] = np.array([m.map50(wi) for wi in w])
        return self.cache[key]


def video_ids(root, split):
    """Video id of every evaluated image, in evaluation order (src.evaluate iterates
    make_dataset(cfg, split) unshuffled; all runs of a grid share the data config)."""
    from .train import make_dataset
    import yaml
    run = next(p for p in sorted(Path(root).glob("J*_*")) if (p / "config.yaml").exists())
    ds = make_dataset(yaml.safe_load((run / "config.yaml").read_text()), split)
    return [uid for uid, _ in ds.items]


def load_dump(f):
    """An evaluation dump, or None; reads the zstd-compressed copy (<name>.pt.zst) that
    replaces it on the cluster once a run is finished, to save disk quota."""
    if f.exists():
        return torch.load(f, weights_only=False)
    z = f.with_name(f.name + ".zst")
    if z.exists():
        raw = subprocess.run(["zstd", "-dcq", str(z)], check=True, capture_output=True).stdout
        return torch.load(io.BytesIO(raw), weights_only=False)
    return None


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5]) if x is not None else (np.nan, np.nan)


# -- baselines ------------------------------------------------------------------
def select_singles(val):
    """-> {baseline: [nJ][nV] chosen single capture} on val. tuned_*: one k per J
    (best mean over speeds); oracle_*: one k per (J, v)."""
    sel = {}
    for name, pool in POOLS.items():
        if not all(c in val for c in pool):
            # a grid without every exposure length (V2_fast has no single_3_det) still gets
            # its detection-trained baselines from the lengths it has
            pool = [c for c in pool if c in val]
            if len(pool) < 3 or not name.endswith("_det"):
                continue
        s = np.stack([val[c] for c in pool])                  # [k, nJ, nV]
        s = np.where(np.isnan(s), -np.inf, s)
        nJ, nV = s.shape[1:]
        if name.startswith("tuned"):
            k = s.mean(2).argmax(0)
            sel[name] = [[pool[k[i]]] * nV for i in range(nJ)]
        else:
            k = s.argmax(0)
            sel[name] = [[pool[k[i, j]] for j in range(nV)] for i in range(nJ)]
    return sel


def add_baselines(table, sel):
    for name, choice in sel.items():
        table[name] = np.array([[table[c][i, j] for j, c in enumerate(row)] for i, row in enumerate(choice)])


def baseline_capture(name, i, j, sel):
    return sel[name][i][j] if name in sel else name


# -- statistics -----------------------------------------------------------------
def kendall_tau(x, y):
    """Kendall tau-b, O(n^2); NaN pairs dropped."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    dx = np.sign(x[:, None] - x[None])
    dy = np.sign(y[:, None] - y[None])
    iu = np.triu_indices(len(x), 1)
    dx, dy = dx[iu], dy[iu]
    denom = np.sqrt((dx != 0).sum() * (dy != 0).sum())
    return float((dx * dy).sum() / denom) if denom > 0 else np.nan


def gains(test, boot, Js, speeds, ref, sel, caps):
    """-> {capture: (delta [nJ, nV], lo, hi)} of capture - ref with paired CIs."""
    out = {}
    for c in [c for c in caps if c in test]:
        d = test[c] - test[ref]
        lo, hi = np.full_like(d, np.nan), np.full_like(d, np.nan)
        for i, J in enumerate(Js):
            for j, v in enumerate(speeds):
                a, b = boot(c, J, v), boot(baseline_capture(ref, i, j, sel), J, v)
                if a is not None and b is not None:
                    lo[i, j], hi[i, j] = ci(a - b)
        out[c] = (d, lo, hi)
    return out


def winners(test, boot, Js, speeds):
    """-> best capture per cell and the captures tied with it (paired CI of the
    difference contains 0)."""
    caps = [c for c in CAPTURES if c in test]
    best, ties = {}, {}
    for i, J in enumerate(Js):
        for j, v in enumerate(speeds):
            vals = {c: test[c][i, j] for c in caps if not np.isnan(test[c][i, j])}
            if not vals:
                continue
            b = max(vals, key=vals.get)
            best[i, j], ties[i, j] = b, []
            bb = boot(b, J, v)
            for c in vals:
                bc = boot(c, J, v)
                if c != b and bb is not None and bc is not None and ci(bb - bc)[0] <= 0:
                    ties[i, j].append(c)
    return best, ties


# -- codes and theory ------------------------------------------------------------
def codes_of(root, Js):
    out = {}
    for J in Js:
        for c in CAPTURES:
            run = Path(root) / f"J{J:g}_{c}"
            if not (run / "ckpt_last.pt").exists():
                continue
            _, camera, _, _ = load_run(run, "cpu")
            code = getattr(camera, "code", None)
            if code is None or code.conditional:
                continue
            p = code.pattern().round().int()                       # [M, k, k]
            entry = {"pattern": p.tolist(), "open_frac": float(p.float().mean())}
            if p.shape[1:] == (1, 1):
                entry.update(code_stats(p.flatten().numpy()))
            out[run.name] = entry
    return out


def theory(codes, test_psnr, Js, speeds, sigma_r, oracle_psnr):
    """Predicted (Tendero & Morel Thm 1) vs measured RMSE ratio of the best
    centred snapshot to each temporal code. Measured: 10^(dPSNR / 20) against
    the best single exposure per cell (by test PSNR)."""
    rows = []
    for name, e in codes.items():
        J, cap = RUN_NAME.match(name).groups()
        J = float(J)
        p = np.array(e["pattern"])
        if p.shape[1:] != (1, 1) or cap not in test_psnr:
            continue
        i = Js.index(J)
        for j, v in enumerate(speeds):
            pred = gain_over_best_snapshot(p.ravel(), J, v, sigma_r)
            meas = 10 ** ((test_psnr[cap][i, j] - oracle_psnr[i, j]) / 20)
            rows.append({"run": name, "capture": cap, "J": J, "speed": v, "code": "".join(map(str, p.ravel())),
                         "pred_ratio": pred, "meas_ratio": float(meas)})
    return rows


# -- figures --------------------------------------------------------------------
STYLE = {"single_1": ("C0", ":"), "single_2": ("C1", ":"), "single_4": ("C2", ":"), "single_8": ("C3", ":"),
         "burst": ("C4", "--"), "flutter": ("C5", "--"), "temporal_det": ("C6", "-"), "temporal_rec": ("C7", "-"),
         "pixel_det": ("C8", "-"), "pixel_rec": ("C9", "-"), "tuned": ("k", "-."), "tuned_det": ("k", "-"), "sharp": ("grey", "-"),
         **{f"single_{k}_det": (c, (0, (5, 1))) for k, c in zip((1, 2, 3, 4, 8), ("C0", "C1", "olive", "C2", "C3"))},
         **{c: ("purple", "-") for c in FOLLOW}}


def fig_map_vs_J(test, boot, Js, speeds, sharp, path):
    fig, axes = plt.subplots(1, len(speeds), figsize=(3.1 * len(speeds), 3.4), sharey=True)
    for j, (ax, v) in enumerate(zip(np.atleast_1d(axes), speeds)):
        for c in [c for c in CAPTURES if c not in FOLLOW] + ["tuned", "tuned_det"]:
            if c not in test:
                continue
            col, ls = STYLE[c]
            y = test[c][:, j]
            err = None
            if c in CAPTURES:
                b = [ci(boot(c, J, v)) for J in Js]
                err = np.abs(np.array(b).T - y)
            ax.errorbar(Js, y, yerr=err, color=col, ls=ls, marker="o", ms=3, capsize=2, lw=1.2, label=c)
        if sharp is not None:
            ax.axhline(sharp, color="grey", lw=0.8, ls="-", label="sharp target")
        ax.set_xscale("log")
        ax.set_title(f"{AXIS['short']} = {v:g}", fontsize=9)
        ax.set_xlabel("J (e- / pixel / frame)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("test mAP@50")
    np.atleast_1d(axes)[-1].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_winner(test, best, ties, Js, speeds, path):
    caps = [c for c in CAPTURES if c in test]
    win = np.full((len(Js), len(speeds)), np.nan)
    fig, ax = plt.subplots(figsize=(1.5 * len(speeds) + 1.5, 0.8 * len(Js) + 1.2))
    for (i, j), b in best.items():
        win[i, j] = caps.index(b)
        tied = f"\n+{len(ties[i, j])} tied" if ties[i, j] else ""
        ax.text(j, i, f"{b}\n{test[b][i, j]:.3f}{tied}", ha="center", va="center", fontsize=6.5)
    ax.imshow(win, cmap=plt.get_cmap("tab20", len(caps)), vmin=-0.5, vmax=len(caps) - 0.5,
              origin="lower", alpha=0.6)
    ax.set_xticks(range(len(speeds)), [f"{v:g}" for v in speeds])
    ax.set_yticks(range(len(Js)), [f"{J:g}" for J in Js])
    ax.set_xlabel(AXIS["label"])
    ax.set_ylabel("J")
    ax.set_title("best capture per cell (test mAP@50)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_gain(g, Js, speeds, title, path):
    caps = list(g)
    cols = min(3, len(caps))
    rows = -(-len(caps) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, (0.45 * len(Js) + 0.9) * rows), squeeze=False)
    for ax in axes.flat[len(caps):]:
        ax.axis("off")
    lim = max(0.02, np.nanmax([np.nanmax(np.abs(d)) for d, _, _ in g.values()]))
    for ax, c in zip(axes.flat, caps):
        d, lo, hi = g[c]
        im = ax.imshow(d, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower")
        for i in range(len(Js)):
            for j in range(len(speeds)):
                sig = "*" if (lo[i, j] > 0 or hi[i, j] < 0) else ""
                ax.text(j, i, f"{d[i, j]:+.3f}{sig}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(speeds)), [f"{v:g}" for v in speeds])
        ax.set_yticks(range(len(Js)), [f"{J:g}" for J in Js])
        ax.set_title(c, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(AXIS["label"])
    for ax in axes[:, 0]:
        ax.set_ylabel("J")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label=title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_theory(rows, path):
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for cap in sorted({r["capture"] for r in rows}):
        rr = [r for r in rows if r["capture"] == cap and r["pred_ratio"] > 0]
        col, _ = STYLE[cap]
        ax.scatter([r["pred_ratio"] for r in rr], [r["meas_ratio"] for r in rr], s=12, color=col, label=cap)
    lims = [0.3, 1.5]
    ax.plot(lims, lims, "k:", lw=0.8)
    ax.axvline(1, color="grey", lw=0.5)
    ax.axhline(1, color="grey", lw=0.5)
    ax.set_xlabel("predicted RMSE ratio (Tendero & Morel)")
    ax.set_ylabel("measured RMSE ratio (PSNR)")
    ax.set_title("> 1: code beats the best snapshot", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_codes(codes, Js, path):
    learned = [c for c in LEARNED if any(f"J{J:g}_{c}" in codes for J in Js)]
    if not learned:
        return
    fig, axes = plt.subplots(len(Js), len(learned), figsize=(2.6 * len(learned), 0.9 * len(Js) + 0.8),
                             squeeze=False)
    for i, J in enumerate(Js):
        for k, c in enumerate(learned):
            ax = axes[i, k]
            e = codes.get(f"J{J:g}_{c}")
            if e is not None:
                p = np.array(e["pattern"])
                ax.imshow(p.reshape(len(p), -1).T, cmap="Greys", vmin=0, vmax=1, aspect="auto",
                          interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(c, fontsize=9)
            if k == 0:
                ax.set_ylabel(f"J={J:g}", rotation=0, ha="right", va="center", fontsize=8)
    fig.supxlabel("time slot (black = open); rows within a panel = pixels of the tile", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -- summary ----------------------------------------------------------------------
def md_grid(a, Js, speeds, fmt="{:.3f}"):
    lines = ["| J | " + " | ".join(f"{AXIS['short']}={v:g}" for v in speeds) + " |", "|---" * (len(speeds) + 1) + "|"]
    for i, J in enumerate(Js):
        lines.append(f"| {J:g} | " + " | ".join(fmt.format(x) if not isinstance(x, float) or not np.isnan(x)
                                               else "-" for x in a[i]) + " |")
    return lines


def blur_table(rows, Js, captures, strides=(1.0, 4.0)):
    """Test mAP@50 by ground-truth blur length (track speed x stride) -> markdown."""
    have = [r for r in rows if r["split"] == "test" and all(r.get(b) not in (None, "") for b in BLUR)]
    if not have:
        return []
    L = ["", "## Test mAP@50 by object blur length (px during the exposure)", "",
         "Bins: static < 1, slow 1-5, medium 5-15, fast >= 15 px; unmatched detections count as "
         "false positives in every bin.", "",
         "| capture | J | stride | " + " | ".join(b.split("_")[-1] for b in BLUR) + " |",
         "|---|---|---|" + "---|" * len(BLUR)]
    for c in captures:
        for J in Js:
            for st in strides:
                r = next((r for r in have if r["capture"] == c and r["J"] == J and r["speed"] == st), None)
                if r is not None:
                    L.append(f"| {c} | {J:g} | {st:g} | " + " | ".join(
                        "-" if r[b] in ("nan", "") else f"{float(r[b]):.3f}" for b in BLUR) + " |")
    return L


def summary(test, val, psnr, g, best, ties, sel, Js, speeds, sharp, seeds, taus, theory_rows, path, extra=()):
    L = [f"# {AXIS['title']}", "",
         f"{AXIS['units']} 95% CIs: {AXIS['ci']}-level bootstrap, paired across captures.", ""]
    if sharp is not None:
        L += [f"Sharp-target reference mAP@50: **{sharp:.3f}**", ""]
    L += ["## Single-exposure baselines (chosen on val)", "",
          "tuned: one k per J; oracle: one k per (J, v). *_det: the decoder is trained with the "
          "detection loss too (same losses as the learned *_det codes).", "",
          "| J | " + " | ".join(f"{n}" + (" " + str([f"{v:g}" for v in speeds]) if n.startswith("oracle") else "")
                               for n in sel) + " |", "|---" * (len(sel) + 1) + "|"]
    for i, J in enumerate(Js):
        L.append(f"| {J:g} | " + " | ".join(sel[n][i][0] if n.startswith("tuned") else ", ".join(sel[n][i])
                                           for n in sel) + " |")
    L += ["", "## Grid-mean test mAP@50 and PSNR", "", "| capture | mAP@50 | PSNR (dB) |", "|---|---|---|"]
    for c in sorted([c for c in CAPTURES + BASELINES if c in test], key=lambda c: -np.nanmean(test[c])):
        p = f"{np.nanmean(psnr[c]):.2f}" if c in psnr else ""
        L.append(f"| {c} | {np.nanmean(test[c]):.3f} | {p} |")
    for c in [c for c in CAPTURES + BASELINES if c in test]:
        L += ["", f"### {c}: test mAP@50", ""] + md_grid(test[c], Js, speeds)
    titles = {"tuned": "tuned-per-J single", "oracle": "per-cell oracle single (upper bound)",
              "tuned_det": "tuned-per-J single with a detection-trained decoder (main control)",
              "oracle_det": "per-cell oracle single with a detection-trained decoder",
              "tuned_ft": "tuned-per-J single, no decoder, fine-tuned detector",
              "oracle_ft": "per-cell oracle single, no decoder, fine-tuned detector",
              "oracle_test": "best single per cell picked on test (strict upper bound, no val selection noise)",
              "oracle_det_test": "best detection-trained single per cell picked on test (strict upper bound)"}
    for ref, gr in g.items():
        L += ["", f"## Gain over the {titles[ref]}", "",
              "mAP@50 difference [95% paired CI]; * = CI excludes 0.", ""]
        for c, (d, lo, hi) in gr.items():
            cells = [[f"{d[i, j]:+.3f} [{lo[i, j]:+.3f}, {hi[i, j]:+.3f}]"
                      + ("*" if lo[i, j] > 0 or hi[i, j] < 0 else "") for j in range(len(speeds))]
                     for i in range(len(Js))]
            L += [f"**{c}**", ""] + md_grid(cells, Js, speeds, "{}") + [""]
    L += ["## Winner per cell (ties: paired CI of the difference contains 0)", ""]
    cells = [[(f"{best[i, j]}" + (f" (= {', '.join(ties[i, j])})" if ties[i, j] else "")) if (i, j) in best else "-"
              for j in range(len(speeds))] for i in range(len(Js))]
    L += md_grid(cells, Js, speeds, "{}")
    L += ["", "## Does PSNR rank captures like mAP? (Kendall tau-b over captures x speeds, per J)", "",
          "| J | tau |", "|---|---|"] + [f"| {J:g} | {t:+.2f} |" for J, t in zip(Js, taus)]
    if theory_rows:
        pr = np.array([r["pred_ratio"] for r in theory_rows])
        me = np.array([r["meas_ratio"] for r in theory_rows])
        ok = pr > 0
        L += ["", "## Tendero & Morel prediction (temporal codes)", "",
              f"{len(theory_rows)} (code, J, v) points; predicted ratio > 1 at {int((pr > 1).sum())}, "
              f"measured > 1 at {int((me > 1).sum())}; Kendall tau(pred, meas) = "
              f"{kendall_tau(pr[ok], me[ok]):+.2f} over invertible codes. Full table: theory.csv."]
    if seeds:
        L += ["", "## Seed spread (test mAP@50, mean +- std over seeds)", "",
              "| capture | J | " + " | ".join(f"{AXIS['short']}={v:g}" for v in speeds) + " | seeds |",
              "|---|---|" + "---|" * (len(speeds) + 1)]
        for (c, J), a in sorted(seeds.items()):
            if len(a) < 2:
                continue
            a = np.stack(a)
            L.append(f"| {c} | {J:g} | " + " | ".join(f"{m:.3f} +- {s:.3f}" for m, s in
                                                    zip(a.mean(0), a.std(0, ddof=1))) + f" | {len(a)} |")
    L += list(extra)
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True, help="main grid first, then extra seeds")
    ap.add_argument("--out", default="results/settingA")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--resample", choices=["video", "image"], default="video",
                    help="bootstrap unit; video (default) is honest when frames of a video are correlated")
    ap.add_argument("--no_codes", action="store_true", help="skip loading checkpoints")
    ap.add_argument("--v2", action="store_true",
                    help="Argoverse-HD runs: motion axis is the stride; no Tendero comparison "
                         "(it assumes one known speed, v2 motion is real and per object)")
    args = ap.parse_args()

    if args.v2:
        AXIS.update(label="stride (real frame intervals per exposure)", short="s",
                    title="v2: Argoverse-HD (real 30 fps motion, RIFE) + unprocessed raw + ELD sensor",
                    units="Test split, exact Poisson shot noise, ELD read/row noise (Sony A7S2 calibration), "
                          "14-bit ADC, M = 8. J = mean e- per photosite for a full-open frame; "
                          "s = real frame intervals per exposure (0 = static scene).")
    AXIS["ci"] = args.resample
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.roots[0])
    rows = read_root(root)
    if not rows:
        raise SystemExit(f"no main-grid eval rows under {root}")
    with open(out / "eval.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if k != "capture"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    Js, speeds, test = table(rows, "test")
    _, _, val = table(rows, "val")
    _, _, psnr = table(rows, "test", "psnr")
    sel = select_singles(val)
    # val has few videos, so val-picked singles can be poor on test; also compare with
    # the single picked on test itself (an upper bound for any fixed single)
    sel.update({f"{k}_test": v for k, v in select_singles(test).items() if k in ("oracle", "oracle_det")})
    add_baselines(test, sel)
    add_baselines(psnr, sel)
    oracle_psnr = np.nanmax(np.stack([psnr[c] for c in SINGLES]), 0) if all(c in psnr for c in SINGLES) else None

    sharp = None
    if (root / "sharp.csv").exists():
        sharp = next((float(r["map50"]) for r in csv.DictReader(open(root / "sharp.csv")) if r["split"] == "test"), None)

    boot = Boot(root, args.n_boot, groups=video_ids(root, "test") if args.resample == "video" else None)
    g = {}
    for ref in sel:
        caps = {"tuned": LEARNED + ["burst", "flutter"] + SINGLES_DET, "oracle": LEARNED + ["burst", "flutter"],
                "tuned_ft": LEARNED + SINGLES_DET, "oracle_ft": LEARNED + SINGLES_DET,
                "oracle_test": LEARNED + ["burst", "flutter"], "oracle_det_test": LEARNED}.get(ref, LEARNED + FOLLOW[:5])
        g[ref] = gains(test, boot, Js, speeds, ref, sel, caps)
    best, ties = winners(test, boot, Js, speeds)
    taus = [kendall_tau(np.array([psnr[c][i] for c in CAPTURES if c in psnr]).ravel(),
                        np.array([test[c][i] for c in CAPTURES if c in test]).ravel()) for i in range(len(Js))]

    seeds = {}
    for r in args.roots:
        rJs, rv, t = table(read_root(r), "test")
        if rv != speeds:
            continue
        for c, a in t.items():
            for i, J in enumerate(rJs):
                if not np.isnan(a[i]).any():
                    seeds.setdefault((c, J), []).append(a[i])

    codes, theory_rows = {}, []
    if not args.no_codes:
        codes = codes_of(root, Js)
        (out / "codes.json").write_text(json.dumps(codes, indent=1) + "\n")
        sigma_r = float(rows[0]["sigma_read"])
        theory_rows = [] if args.v2 else theory(codes, psnr, Js, speeds, sigma_r, oracle_psnr)
        if theory_rows:
            with open(out / "theory.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(theory_rows[0]))
                w.writeheader()
                w.writerows(theory_rows)
            fig_theory(theory_rows, out / "fig_theory.png")
        fig_codes(codes, Js, out / "fig_codes.png")

    summary(test, val, psnr, g, best, ties, sel, Js, speeds, sharp, seeds, taus, theory_rows,
            out / "summary.md", blur_table(rows, Js, LEARNED + SINGLES_DET + ["burst"]))
    fig_map_vs_J(test, boot, Js, speeds, sharp, out / "fig_map_vs_J.png")
    fig_winner(test, best, ties, Js, speeds, out / "fig_winner_map.png")
    for ref, gr in g.items():
        fig_gain(gr, Js, speeds, f"mAP@50 - {ref} single", out / f"fig_gain_{ref}.png")
    print(f"{len(rows)} rows, J {Js}, speeds {speeds} -> {out}")


if __name__ == "__main__":
    main()

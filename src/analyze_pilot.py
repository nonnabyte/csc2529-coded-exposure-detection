"""Turn finished runs + eval grids into committed results: tables, codes, figures.

    python -m src.analyze_pilot --runs_root $RUNS --prefix pan_s --seeds 0 1 2 --out results/pan

Reads <runs_root>/<prefix><seed>/eval.csv and each run's ckpt_last.pt, writes
  <out>/eval_s<seed>.csv   copy of each seed's grid
  <out>/codes.json         final binary code of every coded run, per seed
  <out>/summary.md         grid-mean mAP@50 / PSNR (mean +- std over seeds), winners
  <out>/fig_*.png          codes, mAP vs light / speed, winner map, gain over the
                           tuned single exposure, example reconstructions
"""
import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.utils import draw_bounding_boxes

from .data import NFSPanFrames, pan_subframes
from .detector import FrozenDetector
from .evaluate import load_run

LEARNED = ["temporal_det", "temporal_rec", "pixel_det", "pixel_rec",
           # follow-ups: decoder sees the code, other inits, weaker det loss
           "pixel_det_ac", "pixel_rec_ac", "pixel_det_stagger", "temporal_det_flinit", "temporal_mix",
           # condition-adaptive codes (one code per light / light x speed bin)
           "cond_light_det", "cond_light_rec", "cond_ls_det"]
SINGLES = ["short", "single_2", "single_4", "single_8", "long"]   # 1, 2, 4, 8, 16 open slots
ORDER = LEARNED + SINGLES + ["burst4", "flutter", "stagger_4"]


def read_grid(path):
    rows = list(csv.DictReader(open(path)))
    lights = sorted({float(r["light"]) for r in rows})
    speeds = sorted({float(r["speed"]) for r in rows})
    grid = defaultdict(dict)                     # grid[metric][run] -> [n_light, n_speed]
    for r in rows:
        i, j = lights.index(float(r["light"])), speeds.index(float(r["speed"]))
        for m in ("map50", "psnr", "ssim", "map50_small", "map50_medium", "map50_large"):
            grid[m].setdefault(r["run"], np.full((len(lights), len(speeds)), np.nan))[i, j] = float(r[m])
    return grid, lights, speeds


def stack(grids, metric, runs):
    """-> {run: [n_seeds, n_light, n_speed]}"""
    return {r: np.stack([g[metric][r] for g in grids if r in g[metric]]) for r in runs}


def codes_of(seed_dir, runs):
    out = {}
    for r in runs:
        ckpt = seed_dir / r / "ckpt_last.pt"
        if not ckpt.exists():
            continue
        _, camera, _, _ = load_run(seed_dir / r, "cpu")
        code = getattr(camera, "code", None)
        if code is not None and code.conditional:
            for b, c in enumerate(code.pattern().round().int()):
                out[f"{r}[L{b // code.ns}v{b % code.ns}]"] = c.tolist()
        elif code is not None:
            out[r] = code.pattern().round().int().tolist()
    return out


def code_string(c):
    c = np.array(c)
    if c.ndim > 1 and c[0].size == 1:
        c = c.reshape(-1)                        # temporal code stored as [M, 1, 1]
    if c.ndim > 1 and (c == c.reshape(c.shape[0], -1)[:, :1, None]).all():
        c = c.reshape(c.shape[0], -1)[:, 0]      # spatially uniform per-pixel code
        return "".join(map(str, c)) + " (uniform over tile)"
    if c.ndim > 1:
        return f"per-pixel, open {c.mean():.2f}"
    return "".join(map(str, c))


def fig_codes(codes, path):
    runs = list(codes)
    rows = [np.array(codes[r]).reshape(len(codes[r]), -1).T for r in runs]   # [pixels, M]
    fig, axes = plt.subplots(len(runs), 1, figsize=(7, 0.45 * sum(max(1, len(x) ** 0.5) for x in rows) + 1),
                             gridspec_kw={"height_ratios": [max(1, len(x) ** 0.5) for x in rows]})
    for ax, r, x in zip(np.atleast_1d(axes), runs, rows):
        ax.imshow(x, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_yticks([])
        ax.set_xticks(range(x.shape[1]))
        ax.set_xticklabels([])
        ax.set_ylabel(r, rotation=0, ha="right", va="center", fontsize=9)
    np.atleast_1d(axes)[-1].set_xticklabels(range(rows[-1].shape[1]), fontsize=7)
    np.atleast_1d(axes)[-1].set_xlabel("time slot (black = open)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_lines(mp, axis, ticks, xlabel, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for r in ORDER:
        if r not in mp:
            continue
        v = np.nanmean(mp[r], axis=2 - axis)               # mean over the other condition
        mu, sd = v.mean(0), v.std(0)
        style = "-" if r in LEARNED else "--" if r in SINGLES else ":"
        ax.errorbar(ticks, mu, yerr=sd if len(v) > 1 else None, label=r, ls=style, marker="o", ms=3, capsize=2)
    if axis == 0:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mAP@50")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_winner(mp, lights, speeds, path):
    runs = [r for r in ORDER if r in mp]
    mean = np.stack([mp[r].mean(0) for r in runs])         # [runs, L, V]
    win = mean.argmax(0)
    cmap = plt.get_cmap("tab20", len(runs))
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.imshow(win, cmap=cmap, vmin=-0.5, vmax=len(runs) - 0.5, origin="lower")
    for i in range(len(lights)):
        for j in range(len(speeds)):
            ax.text(j, i, f"{runs[win[i, j]]}\n{mean[win[i, j], i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(speeds)), [f"{v:g}" for v in speeds])
    ax.set_yticks(range(len(lights)), [f"{l:g}" for l in lights])
    ax.set_xlabel("speed (px / frame)")
    ax.set_ylabel("light (e- / slot)")
    ax.set_title("best capture per cell (mAP@50)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tuned_single(mp, per="cell"):
    """Best single exposure per (light, speed) cell (oracle), or per light row
    (auto-exposure: a camera can meter light but chooses before seeing motion)."""
    s = np.stack([mp[r].mean(0) for r in SINGLES if r in mp])        # [singles, L, V]
    if per == "cell":
        return s.max(0)
    best = s.mean(2).argmax(0)                                        # per light row
    return np.stack([s[best[i], i] for i in range(s.shape[1])])


def fig_gain(mp, lights, speeds, path):
    """Learned code minus the per-cell best single exposure (an oracle-tuned baseline)."""
    tuned = tuned_single(mp, "cell")
    learned = [r for r in LEARNED if r in mp]
    cols = min(4, len(learned))
    rows = -(-len(learned) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows), squeeze=False)
    for ax in axes.flat[len(learned):]:
        ax.axis("off")
    for ax, r in zip(axes.flat, learned):
        d = mp[r].mean(0) - tuned
        im = ax.imshow(d, cmap="RdBu", vmin=-0.15, vmax=0.15, origin="lower")
        for i in range(len(lights)):
            for j in range(len(speeds)):
                ax.text(j, i, f"{d[i, j]:+.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(speeds)), [f"{v:g}" for v in speeds])
        ax.set_yticks(range(len(lights)), [f"{l:g}" for l in lights])
        ax.set_title(r, fontsize=9)
        ax.set_xlabel("speed")
    for ax in axes[:, 0]:
        ax.set_ylabel("light")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="mAP@50 - best single exposure")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def fig_examples(seed_dir, runs, conds, path, n_candidates=24):
    """One test crop (the one with most pseudo-boxes among a few), every run, given (light, speed)."""
    cfg0 = torch.load(seed_dir / runs[0] / "ckpt_last.pt", map_location="cpu", weights_only=False)["cfg"]
    dt, crop, M = cfg0["detector"], cfg0["data"]["crop"], cfg0["sim"]["M"]
    det = FrozenDetector(dt["arch"], True, dt["min_size"], dt["max_size"]).eval()
    ds = NFSPanFrames(cfg0["data"]["root"], "test", crop, 18, stride=8)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:n_candidates]
    raws = torch.stack([ds[int(i)] for i in idx])
    zero = torch.zeros(len(raws))
    _, sharp = pan_subframes(raws, zero, zero, 2, crop)
    labels = det.pseudo_label(sharp, dt["score_thr"])
    k = max(range(len(labels)), key=lambda i: len(labels[i]["boxes"]))
    raw, angle = raws[k:k + 1], torch.tensor([0.6])

    def show(img, boxes=None):
        img = (img.clamp(0, 1) * 255).byte()
        if boxes is not None and len(boxes):
            img = draw_bounding_boxes(img, boxes, colors="lime", width=2)
        return img.permute(1, 2, 0).numpy()

    models = {r: load_run(seed_dir / r, "cpu") for r in runs}
    fig, axes = plt.subplots(len(conds) * 2, len(runs) + 1, figsize=(1.9 * (len(runs) + 1), 4 * len(conds)))
    for c, (light, speed) in enumerate(conds):
        sub, target = pan_subframes(raw, torch.tensor([speed]), angle, M, crop)
        axes[2 * c, 0].imshow(show(target[0], labels[k]["boxes"]))
        axes[2 * c, 0].set_title("sharp + labels", fontsize=8)
        axes[2 * c + 1, 0].axis("off")
        axes[2 * c + 1, 0].text(0.5, 0.5, f"light {light:g}\nspeed {speed:g}", ha="center", va="center")
        for j, r in enumerate(runs, 1):
            _, camera, decoder, _ = models[r]
            torch.manual_seed(c)
            y = camera(sub, torch.tensor([light]), noise="poisson", speed=torch.tensor([speed]))
            recon = decoder(y).clamp(0, 1)
            p = det.predict(recon)[0]
            keep = p["scores"] >= dt["score_thr"]
            axes[2 * c, j].imshow(show(y[0, :3] ** (1 / 2.2)))
            axes[2 * c, j].set_title(r, fontsize=8)
            axes[2 * c + 1, j].imshow(show(recon[0], p["boxes"][keep]))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 1].set_ylabel("capture", fontsize=8)
    axes[1, 1].set_ylabel("recon + det", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary(mp, ps, lights, speeds, codes, seeds, path):
    runs = [r for r in ORDER if r in mp]
    mean = lambda x: x.reshape(len(x), -1).mean(1)           # grid mean per seed
    lines = [f"# Pan setting, seeds {seeds}", "",
             "Grid mean over light {} x speed {} (test split, Poisson noise). "
             "mean +- std over seeds.".format([f"{l:g}" for l in lights], [f"{v:g}" for v in speeds]), "",
             "| run | mAP@50 | PSNR (dB) | code (seed 0) |", "|---|---|---|---|"]
    c0 = codes.get(str(seeds[0]), {})
    for r in sorted(runs, key=lambda r: -mean(mp[r]).mean()):
        m, p = mean(mp[r]), mean(ps[r])
        code = (code_string(c0[r]) if r in c0 else
                f"{sum(k.startswith(r + '[') for k in c0)} bins, see codes.json" if any(k.startswith(r + "[") for k in c0)
                else "-")
        lines.append(f"| {r} | {m.mean():.3f} +- {m.std():.3f} | {p.mean():.2f} +- {p.std():.2f} | `{code}` |")
    for name, per in (("auto-exposure single (best per light)", "light"), ("oracle single (best per cell)", "cell")):
        lines.append(f"| *{name}* | {tuned_single(mp, per).mean():.3f} | | |")
    stackm = np.stack([mp[r].mean(0) for r in runs])
    lines += ["", "Best run per cell (rows light, cols speed " + str([f"{v:g}" for v in speeds]) + "):", "",
              "| light | " + " | ".join(f"v={v:g}" for v in speeds) + " |",
              "|---" * (len(speeds) + 1) + "|"]
    for i, l in enumerate(lights):
        lines.append(f"| {l:g} | " + " | ".join(f"{runs[stackm[:, i, j].argmax()]} {stackm[:, i, j].max():.2f}"
                                               for j in range(len(speeds))) + " |")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_root", required=True)
    ap.add_argument("--prefix", default="pan_s")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--out", default="results/pan")
    ap.add_argument("--no_examples", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.runs_root)
    seeds = [s for s in args.seeds if (root / f"{args.prefix}{s}" / "eval.csv").exists()]
    grids, codes = [], {}
    for s in seeds:
        d = root / f"{args.prefix}{s}"
        shutil.copy(d / "eval.csv", out / f"eval_s{s}.csv")
        g, lights, speeds = read_grid(d / "eval.csv")
        grids.append(g)
        codes[str(s)] = codes_of(d, ORDER)
    (out / "codes.json").write_text(json.dumps(codes, indent=1) + "\n")

    runs = [r for r in ORDER if all(r in g["map50"] for g in grids)]
    mp, ps = stack(grids, "map50", runs), stack(grids, "psnr", runs)
    summary(mp, ps, lights, speeds, codes, seeds, out / "summary.md")
    fig_codes(codes[str(seeds[0])], out / "fig_codes.png")
    fig_lines(mp, 0, lights, "light (e- / slot, white pixel)", out / "fig_map_vs_light.png")
    fig_lines(mp, 1, speeds, "speed (px / frame)", out / "fig_map_vs_speed.png")
    fig_winner(mp, lights, speeds, out / "fig_winner_map.png")
    fig_gain(mp, lights, speeds, out / "fig_gain_vs_tuned_single.png")
    if not args.no_examples:
        fig_examples(root / f"{args.prefix}{seeds[0]}", runs, [(3.0, 16.0), (30.0, 32.0)],
                     out / "fig_examples.png")
    print(f"seeds {seeds} -> {out}")


if __name__ == "__main__":
    main()

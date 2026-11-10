"""Read-only diagnostics on finished v2 runs (no weights are changed).

    python scripts/grad_probe.py --runs $RUNS/V2_s0/J100_single_2 $RUNS/V2_s0/J100_single_2_det \
        --out $P/results/v2_diag/probe.json

A. Gradients at the trained weights, on training batches (training noise model):
   decoder-gradient norms of the recon and detection losses, their cosine, the
   weighted total vs the clip threshold, and the share of the gradient on the
   decoder output that comes from near-black pixels (gamma's slope blows up there).
B. Generalisation: mAP@0.5 on images spread over all train videos vs all val
   videos (the in-training val uses the first 100 val frames, ~one video).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import load_detector, load_run                       # noqa: E402
from src.isp import apply_ccm, apply_gains_rgb                           # noqa: E402
from src.train import make_batch, make_dataset, make_loader, render     # noqa: E402


def spread(ds, n):
    step = max(1, len(ds) // n)
    return Subset(ds, list(range(0, len(ds), step))[:n])


def linear_display(camera, out):
    """The ISP's input to gamma (process_rgb before the 1/2.2 power)."""
    md = camera._ctx["md"]
    x = apply_gains_rgb((out * camera._ctx["level"].view(-1, 1, 1, 1)).clamp_min(0), md).clamp(0, 1)
    return apply_ccm(x, md["cam2rgb"] * md["rgb_gain"].view(-1, 1, 1)).clamp(0, 1)


def grad_part(cfg, camera, decoder, detector, n_batches, dev):
    params = [p for p in decoder.parameters()]
    for p in params:
        p.requires_grad_(True)
    loader = make_loader(cfg, "train", shuffle=True)
    g = torch.Generator(device=dev).manual_seed(7)
    torch.manual_seed(7)
    w_det, w_rec = cfg["loss"]["det"], cfg["loss"]["recon"]
    clip = cfg["train"].get("clip", 1.0)
    rows = []
    for i, raw in enumerate(loader):
        if i == n_batches:
            break
        sub, target, J, speed, targets = make_batch(raw, cfg, dev, g)
        cap = camera(sub, J, noise="gaussian", speed=speed)
        out = decoder(cap)
        out.retain_grad()
        recon = camera.finish(out)
        l_rec = F.l1_loss(recon, target)
        g_rec = torch.autograd.grad(l_rec, params + [out], retain_graph=True, allow_unused=True)
        l_det, _ = detector.loss(recon, targets)
        g_det = torch.autograd.grad(l_det, params + [out], allow_unused=True)

        def norm(gs):
            return float(torch.sqrt(sum((x.double() ** 2).sum() for x in gs if x is not None)))
        gr, gd = g_rec[:-1], g_det[:-1]
        dot = float(sum((a.double() * b.double()).sum() for a, b in zip(gr, gd) if a is not None and b is not None))
        tot = [w_rec * a + w_det * b for a, b in zip(gr, gd) if a is not None and b is not None]
        with torch.no_grad():
            dark = linear_display(camera, out.detach()).amin(1, keepdim=True).expand_as(out) < 1e-3
            share = {}
            for name, go in (("rec", g_rec[-1]), ("det", g_det[-1])):
                a = go.abs()
                share[name] = float(a[dark].sum() / a.sum().clamp_min(1e-30))
        rows.append({"rec": float(l_rec), "det": float(l_det), "g_rec": norm(gr), "g_det": norm(gd),
                     "cos": dot / max(norm(gr) * norm(gd), 1e-30), "g_total": norm(tot),
                     "dark_px": float(dark[:, 0].float().mean()),
                     "dark_share_rec": share["rec"], "dark_share_det": share["det"]})
    for p in params:
        p.requires_grad_(False)
    keys = rows[0].keys()
    summ = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    summ["frac_clipped_weighted"] = sum(r["g_total"] > clip for r in rows) / len(rows)
    summ["max_g_total"] = max(r["g_total"] for r in rows)
    return summ


@torch.no_grad()
def map_part(cfg, camera, decoder, detector, split, n, strides, dev):
    from torchmetrics.detection import MeanAveragePrecision
    ds = spread(make_dataset(cfg, split), n)
    loader = make_loader(cfg, split, shuffle=False, dataset=ds)
    res = {}
    for v in strides:
        g = torch.Generator(device=dev).manual_seed(1234)
        torch.manual_seed(1234)
        metric = MeanAveragePrecision(iou_thresholds=[0.5])
        for raw in loader:
            sub, target, J, speed, targets = make_batch(raw, cfg, dev, g, speed=v)
            recon = render(camera, decoder, sub, J, "poisson", speed).clamp(0, 1)
            metric.update([{k: x.cpu() for k, x in d.items()} for d in detector.predict(recon)],
                          [{k: x.cpu() for k, x in d.items()} for d in targets])
        res[f"map50_{split}_s{v:g}"] = float(metric.compute()["map_50"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_batches", type=int, default=25)
    ap.add_argument("--n_images", type=int, default=200)
    ap.add_argument("--strides", nargs="+", type=float, default=[1.0, 4.0])
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="checkpoint file inside each run dir")
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = {}
    for run in args.runs:
        cfg, camera, decoder, step = load_run(run, dev, args.ckpt)
        detector = load_detector(run, cfg, dev, args.ckpt)
        row = {"step": step}
        row.update(grad_part(cfg, camera, decoder, detector, args.n_batches, dev))
        for split in ("train", "val"):
            row.update(map_part(cfg, camera, decoder, detector, split, args.n_images, args.strides, dev))
        out[Path(run).name] = row
        print(Path(run).name, json.dumps(row), flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

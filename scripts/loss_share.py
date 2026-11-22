"""Which objects does the detection loss of a trained run come from?

    python scripts/loss_share.py --runs $RUNS/V2_main/J100_temporal_det ... --out results/loss_share.csv

For each run: its capture + decoder render val clips at strides sampled as in training
(sim.speed), the frozen detector computes its training loss, and every sampled RoI
proposal's share of loss_classifier + loss_box_reg is attributed to the blur bin
(metrics.BLUR_BINS: track speed x stride) of the ground-truth object it is matched to,
or to "background". The RPN terms are not attributed (their anchors are not per object).
Per run and bin: number of ground-truth objects, share of objects, share of the RoI loss,
and mean loss per object (relative to the static bin). If moving objects already carry
most of the loss, re-weighting them cannot change much.
"""
import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import load_detector, load_run                     # noqa: E402
from src.metrics import BLUR_BINS                                    # noqa: E402
from src.train import code_condition, make_batch, make_loader, render  # noqa: E402

BINS = list(BLUR_BINS) + ["background"]


@torch.no_grad()
def run_share(run_dir, n_batches, device, seed=0):
    cfg, camera, decoder, _ = load_run(run_dir, device)
    detector = load_detector(run_dir, cfg, device)
    loader = make_loader(cfg, "val", shuffle=False)
    g = torch.Generator(device=device).manual_seed(seed)
    torch.manual_seed(seed)
    loss = {b: 0.0 for b in BINS}
    n_gt = {b: 0 for b in BINS}
    for i, raw in enumerate(loader):
        if i >= n_batches:
            break
        sub, target, J, stride, targets = make_batch(raw, cfg, device, g)
        recon = render(camera, decoder, sub, J, "poisson", code_condition(cfg, stride, targets)).clamp(0, 1)
        detector.loss(recon, targets, [torch.ones(len(t["labels"]), device=device) for t in targets])
        roi = detector.last_roi
        logits, box = roi["pred"]
        labels, reg = torch.cat(roi["labels"]), torch.cat(roi["reg"])
        N = len(labels)
        per = F.cross_entropy(logits, labels, reduction="none") / N         # sums to loss_classifier
        pos = torch.where(labels > 0)[0]
        box = box.reshape(N, -1, 4)
        per[pos] += F.smooth_l1_loss(box[pos, labels[pos]], reg[pos], beta=1 / 9, reduction="none").sum(1) / N
        # blur bin of every proposal's matched object (-1 = background)
        which = torch.cat([torch.where(l > 0, torch.bucketize(t["speed"] * s, edges(device), right=True)[m]
                                       if len(t["speed"]) else torch.zeros_like(l), torch.full_like(l, -1))
                           for l, m, t, s in zip(roi["labels"], roi["matched"], targets, stride)])
        for k, b in enumerate(BLUR_BINS):
            loss[b] += float(per[which == k].sum())
            n_gt[b] += sum(int((torch.bucketize(t["speed"] * s, edges(device), right=True) == k).sum())
                           for t, s in zip(targets, stride))
        loss["background"] += float(per[which == -1].sum())
    return loss, n_gt


def edges(device):
    """Inner edges of BLUR_BINS (1, 5, 15 px): bucketize(right=True) -> bin index."""
    return torch.tensor([lo for lo, _ in list(BLUR_BINS.values())[1:]], device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_batches", type=int, default=150)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for run in args.runs:
        loss, n_gt = run_share(run, args.n_batches, device)
        tot_l, tot_n = sum(loss.values()), sum(n_gt.values())
        ref = loss["blur_static"] / max(n_gt["blur_static"], 1)
        for b in BINS:
            per_obj = loss[b] / n_gt[b] if n_gt[b] else float("nan")
            rows.append({"run": Path(run).name, "bin": b, "n_gt": n_gt[b],
                         "object_share": f"{n_gt[b] / tot_n:.4f}" if b != "background" else "",
                         "loss_share": f"{loss[b] / tot_l:.4f}",
                         "loss_per_object_vs_static": f"{per_obj / ref:.3f}" if b != "background" and ref else ""})
        print(Path(run).name, {b: round(loss[b] / tot_l, 3) for b in BINS}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

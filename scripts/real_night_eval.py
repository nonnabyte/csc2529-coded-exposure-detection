"""Stage 5 check: zero-shot on real night images (PLAN_V2, Stage 5).

    python scripts/real_night_eval.py --runs $RUNS/V2_s0/J10_single_8 $RUNS/V2_s0/J10_single_8_det ... \
        --bdd $DATA/bdd100k --out $P/results/v2_night

Real night photos (BDD100K official-val night images, real boxes) already hold real
low light and real noise, so no sensor noise is added: each photo is unprocessed to
raw (Brooks, random camera metadata as in training), normalised as the camera
normalises its readout (mean 1), decoded by a trained single-exposure decoder and
finished by the camera ISP. Captures compared on the same images:
  jpeg      the detector on the photo itself (the reference);
  isp_only  the raw round trip without a decoder (bilinear demosaic + ISP);
  <run>     each run's decoder.
The same on BDD daytime images (the frozen test list) separates the Argoverse -> BDD
domain gap from the night gap. Only single-exposure runs apply: a real photo was not
taken through a code or as a burst. Classes: the 6 shared with BDD.
Reports mAP@0.5 and the paired bootstrap CI of each capture minus jpeg.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import COCO_CLASSES, BDDFrames, collate_targets   # noqa: E402
from src.decoder import RawToneMap                              # noqa: E402
from src.evaluate import capture_name, load_run                 # noqa: E402
from src.isp import random_metadata, unprocess                  # noqa: E402
from src.metrics import Matches, bootstrap_weights, match_image # noqa: E402
from src.train import build_detector                            # noqa: E402

SIZE = (540, 960)


def as_capture(camera, img, md):
    """Real photo -> the camera's normalised readout (mean 1); sets the context the
    camera ISP (camera.finish) needs."""
    bay = unprocess(img, md)                                         # RGGB [B, 4, h, w]
    level = bay.mean(dim=(1, 2, 3)).clamp_min(1e-6)
    camera._ctx = {"md": md, "level": level}
    return bay / level.view(-1, 1, 1, 1)


@torch.no_grad()
def run_split(root, split, n_max, runs, detector, isp_camera, dev, batch):
    ds = BDDFrames(root, split, size=SIZE)
    if n_max and len(ds) > n_max:
        ds = Subset(ds, np.linspace(0, len(ds) - 1, n_max).round().astype(int).tolist())
    loader = DataLoader(ds, batch_size=batch, num_workers=4, collate_fn=collate_targets)
    names = ["jpeg", "isp_only"] + [r[0] for r in runs]
    matches = {n: [] for n in names}
    tone = RawToneMap(1)
    i0 = 0
    for imgs, targets in loader:
        imgs = imgs.to(dev)
        B = imgs.shape[0]
        md = random_metadata(B, torch.Generator().manual_seed(5000 + i0), dev)
        i0 += B
        outs = {"jpeg": imgs, "isp_only": isp_camera.finish(tone(as_capture(isp_camera, imgs, md)))}
        for name, _, camera, decoder in runs:
            outs[name] = camera.finish(decoder(as_capture(camera, imgs, md)))
        for n, x in outs.items():
            for p, t in zip(detector.predict(x.clamp(0, 1)), targets):
                matches[n].append(match_image({k: v.cpu() for k, v in p.items()}, t, COCO_CLASSES))
    return matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bdd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_night", type=int, default=0, help="0 = all official-val night images")
    ap.add_argument("--n_day", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--ckpt", default="ckpt_last.pt", help="checkpoint file inside each run dir")
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs, cfg0 = [], None
    for r in args.runs:
        cfg, camera, decoder, step = load_run(r, dev, args.ckpt)
        assert cfg["sim"].get("pipeline") == "v2" and not cfg["detector"].get("trainable")
        assert getattr(camera, "n", 1) == 1 and not camera.append_code, f"{r}: not a single-readout capture"
        assert cfg["code"]["type"] == "single", f"{r}: a real photo has no code; single exposures only"
        runs.append((Path(r).name, f"J{cfg['sim']['J']:g}_{capture_name(cfg)}", camera, decoder))
        cfg0 = cfg0 or cfg
    detector = build_detector(cfg0).to(dev).eval()
    isp_camera = runs[0][2]

    rows = []
    for split, n_max in (("night_val", args.n_night), ("test", args.n_day)):
        m = run_split(args.bdd, split, n_max, runs, detector, isp_camera, dev, args.batch)
        n = len(m["jpeg"])
        W = bootstrap_weights(n, args.n_boot)
        ref = Matches(m["jpeg"])
        ref_boot = np.array([ref.map50(w) for w in W])
        for name, mm in m.items():
            mt = Matches(mm)
            boot = np.array([mt.map50(w) for w in W]) - ref_boot
            label = next((lab for nm, lab, *_ in runs if nm == name), name)
            rows.append({"split": "night" if split == "night_val" else "day", "capture": label, "run": name,
                         "map50": mt.map50(), "minus_jpeg": mt.map50() - ref.map50(),
                         "lo": float(np.nanpercentile(boot, 2.5)), "hi": float(np.nanpercentile(boot, 97.5)),
                         "n_images": n})
            print(json.dumps(rows[-1]), flush=True)
        with open(out / "real_night.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()

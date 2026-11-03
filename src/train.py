"""Train an exposure code + U-Net decoder against a frozen detector.

    python -m src.train --config configs/temporal_det.yaml [--set train.steps=100 ...]
    python -m src.train --config configs/temporal_det.yaml --overfit   # Week-1 gate

Loss = w_det * L_det + w_rec * L1(recon, sharp middle frame) + w_reg * open-fraction penalty.
Resumes from <run_dir>/ckpt_last.pt if present; on SIGUSR1/SIGTERM it saves and
exits so the sbatch wrapper can requeue.
"""
import argparse
import csv
import math
import os
import signal
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .capture import build_camera
from .codes import open_fraction_penalty
from .data import NFSClips, NFSPanFrames, pan_subframes, sample_conditions
from .decoder import UNet
from .detector import FrozenDetector


def merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    """YAML config; a `base:` key (path relative to this file) is loaded first and
    overridden; `--set a.b=value` overrides are applied last."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base = load_config(Path(path).parent / cfg.pop("base"))
        cfg = merge(base, cfg)
    for item in overrides:
        key, val = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        node[leaf] = yaml.safe_load(val)
    cfg["data"]["root"] = os.path.expandvars(cfg["data"]["root"])
    return cfg


def infinite(loader):
    while True:
        yield from loader


def make_loader(cfg, split, shuffle):
    d, sim = cfg["data"], cfg["sim"]
    if d["setting"] == "pan":
        margin = math.ceil(sim["speed"][1] / 2) + 2
        ds = NFSPanFrames(d["root"], split, d["crop"], margin, d.get("stride", 8))
    elif d["setting"] == "video":
        ds = NFSClips(d["root"], split, sim["M"], d["crop"], d.get("max_skip", 4))
    else:
        raise ValueError(f"unknown setting {d['setting']!r}")
    return DataLoader(ds, d["batch_size"], shuffle=shuffle, num_workers=d.get("workers", 4),
                      drop_last=shuffle, pin_memory=True, persistent_workers=shuffle)


def make_batch(raw, cfg, device, generator=None):
    """raw loader batch -> (sub-frames [B,M,3,S,S], sharp target, light [B], speed [B]);
    speed is None for real-motion clips."""
    sim = cfg["sim"]
    raw = raw.to(device, non_blocking=True)
    B = raw.shape[0]
    light, speed, angle = sample_conditions(B, sim["light"], sim["speed"], device, generator)
    if cfg["data"]["setting"] == "pan":
        sub, target = pan_subframes(raw, speed, angle, sim["M"], cfg["data"]["crop"])
    else:
        sub, target, speed = raw, raw[:, sim["M"] // 2], None
    return sub, target, light, speed


def psnr(x, y):
    mse = F.mse_loss(x.clamp(0, 1), y, reduction="none").flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp_min(1e-10))).mean()


class Trainer:
    def __init__(self, cfg, run_dir):
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.get("seed", 0))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        sim, L = cfg["sim"], cfg["loss"]
        self.camera = build_camera(cfg["code"], sim["M"], sim["sigma_read"], sim).to(self.dev)
        dc = cfg["decoder"]
        self.decoder = UNet(self.camera.in_channels, 3, dc["base"], dc["depth"]).to(self.dev)
        dt = cfg["detector"]
        self.detector = FrozenDetector(dt["arch"], dt.get("pretrained", True),
                                       dt["min_size"], dt["max_size"]).to(self.dev)

        groups = [{"params": self.decoder.parameters(), "lr": dc["lr"]}]
        self.code = getattr(self.camera, "code", None)
        if self.code is not None and self.code.learnable:
            groups.append({"params": self.code.parameters(), "lr": cfg["code"]["lr"]})
        self.opt = torch.optim.Adam(groups)
        self.w_det, self.w_rec = L["det"], L["recon"]
        self.step = 0
        self.stop = False
        self._resume()

    # -- checkpointing -------------------------------------------------------
    def _state(self):
        return {"step": self.step, "cfg": self.cfg, "camera": self.camera.state_dict(),
                "decoder": self.decoder.state_dict(), "opt": self.opt.state_dict()}

    def save(self, name="ckpt_last.pt"):
        tmp = self.run_dir / (name + ".tmp")
        torch.save(self._state(), tmp)
        os.replace(tmp, self.run_dir / name)

    def _resume(self):
        path = self.run_dir / "ckpt_last.pt"
        if not path.exists():
            return
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.camera.load_state_dict(s["camera"])
        self.decoder.load_state_dict(s["decoder"])
        self.opt.load_state_dict(s["opt"])
        self.step = s["step"]
        print(f"resumed from {path} at step {self.step}", flush=True)

    # -- one optimisation step ------------------------------------------------
    def losses(self, sub, target, light, speed, targets, noise="gaussian"):
        y = self.camera(sub, light, noise=noise, speed=speed)
        recon = self.decoder(y)
        terms = {"recon": F.l1_loss(recon, target)}
        total = self.w_rec * terms["recon"]
        if self.w_det > 0:
            det, parts = self.detector.loss(recon, targets)
            terms["det"] = det
            terms.update(parts)
            total = total + self.w_det * det
        oc = self.cfg["code"]
        if self.code is not None and self.code.learnable and oc.get("open_frac"):
            reg = open_fraction_penalty(self.code.open_fraction(), *oc["open_frac"])
            terms["reg"] = reg
            total = total + oc.get("reg_weight", 1.0) * reg
        terms["loss"] = total
        return total, terms, recon

    def train_step(self, sub, target, light, speed, targets):
        self.camera.train(); self.decoder.train()
        total, terms, recon = self.losses(sub, target, light, speed, targets)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), self.cfg["train"].get("clip", 1.0))
        self.opt.step()
        terms["psnr"] = psnr(recon.detach(), target)
        if self.code is not None:
            terms["open_frac"] = self.code.open_fraction().detach()
        return {k: float(v.detach()) for k, v in terms.items()}

    def labels(self, target):
        dt = self.cfg["detector"]
        return self.detector.pseudo_label(target, dt["score_thr"], dt.get("classes"))

    # -- validation -----------------------------------------------------------
    @torch.no_grad()
    def validate(self, loader, n_batches):
        from torchmetrics.detection import MeanAveragePrecision
        self.camera.eval(); self.decoder.eval()
        g = torch.Generator(device=self.dev).manual_seed(1234)   # same conditions every time
        metric = MeanAveragePrecision(iou_thresholds=[0.5])
        psnrs = []
        for i, raw in enumerate(loader):
            if i >= n_batches:
                break
            sub, target, light, speed = make_batch(raw, self.cfg, self.dev, g)
            recon = self.decoder(self.camera(sub, light, noise="poisson", speed=speed)).clamp(0, 1)
            psnrs.append(float(psnr(recon, target)))
            metric.update([{k: v.cpu() for k, v in d.items()} for d in self.detector.predict(recon)],
                          [{k: v.cpu() for k, v in d.items()} for d in self.labels(target)])
        m = metric.compute()
        return {"val_psnr": sum(psnrs) / len(psnrs), "val_map50": float(m["map_50"])}

    # -- main loops -------------------------------------------------------------
    def fit(self, overfit=False):
        tc = self.cfg["train"]
        train_loader = make_loader(self.cfg, "train", shuffle=True)
        val_loader = None if overfit else make_loader(self.cfg, "val", shuffle=False)
        batches = infinite(train_loader)
        log = CSVLog(self.run_dir / ("overfit.csv" if overfit else "log.csv"))
        if overfit:
            fixed = make_batch(next(batches), self.cfg, self.dev)
            fixed_targets = self.labels(fixed[1])
            n = sum(len(t["boxes"]) for t in fixed_targets)
            print(f"overfit batch: {fixed[0].shape[0]} images, {n} pseudo-label boxes", flush=True)
        t0 = time.time()
        while self.step < tc["steps"] and not self.stop:
            if overfit:
                sub, target, light, speed = fixed
                targets = fixed_targets
            else:
                sub, target, light, speed = make_batch(next(batches), self.cfg, self.dev)
                targets = self.labels(target) if self.w_det > 0 else None
            row = self.train_step(sub, target, light, speed, targets)
            self.step += 1
            if self.step % tc["log_every"] == 0 or self.step == 1:
                row.update(step=self.step, sec=round(time.time() - t0, 1))
                log.write(row)
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in row.items()), flush=True)
            if not overfit and self.step % tc["val_every"] == 0:
                v = self.validate(val_loader, tc.get("val_batches", 25))
                v["step"] = self.step
                CSVLog(self.run_dir / "val.csv").write(v)
                print("VAL", v, flush=True)
                if self.code is not None:
                    torch.save(self.code.pattern().cpu(), self.run_dir / f"code_{self.step:07d}.pt")
            if not overfit and self.step % tc["ckpt_every"] == 0:
                self.save()
        if not overfit:
            self.save()
        return self.step


class CSVLog:
    def __init__(self, path):
        self.path = Path(path)

    def write(self, row):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row), extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_dir", default=None, help="default: $RUNS/<config name>")
    ap.add_argument("--set", nargs="*", default=[], action="extend", help="overrides, e.g. train.steps=100")
    ap.add_argument("--overfit", action="store_true", help="train on one fixed batch")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    name = cfg.get("name", Path(args.config).stem) + ("_overfit" if args.overfit else "")
    run_dir = args.run_dir or Path(os.environ.get("RUNS", "runs")) / name
    trainer = Trainer(cfg, run_dir)
    with open(Path(run_dir) / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    def handle(signum, _):
        print(f"signal {signum}: saving and exiting", flush=True)
        trainer.stop = True
    signal.signal(signal.SIGUSR1, handle)
    signal.signal(signal.SIGTERM, handle)

    trainer.fit(overfit=args.overfit)
    if trainer.stop:
        trainer.save()


if __name__ == "__main__":
    main()

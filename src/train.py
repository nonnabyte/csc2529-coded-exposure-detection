"""Train an exposure code + U-Net decoder against a frozen detector.

    python -m src.train --config configs/A/J30_temporal_det.yaml [--set train.steps=100 ...]
    python -m src.train --config ... --overfit        # fit one fixed batch (pipeline check)

Loss = w_det * L_det + w_rec * L1(recon, sharp middle frame) + w_reg * open-fraction penalty.
`code.type: conditional` picks one learned code per motion bin (code_condition).
`loss.motion_weight` > 0 up-weights objects that move during the exposure in L_det (motion_weights).
Each Setting-A run has one light level J (EXPERIMENT_PLAN, Sec. 6); speeds and
directions are sampled per image. The code is held fixed for the first
`train.code_warmup` steps so the decoder can adapt before the code moves
(DCE / Hu staged training, shortened). `code.freeze` + `code.init_from` retrain a
decoder behind a code taken from another run (RQ2 code-only comparison).
`decoder.type: none` feeds the tone-mapped capture to the detector directly, and
`detector.trainable` fine-tunes the detector (the fine-tuned-detector baseline).
`sim.motion: objects` moves each labelled object on its own (data.object_subframes)
instead of panning the whole image.
Resumes from <run_dir>/ckpt_last.pt if present; on SIGUSR1/SIGTERM it saves and
exits so the sbatch wrapper can requeue. The final checkpoint drops the optimizer
state (disk quota).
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
from torch.utils.data import DataLoader, Subset

from .argo import ArgoClips
from .capture import build_camera, expose, srgb_to_linear
from .capture_v2 import CameraV2, to_slots
from .isp import process_rgb, random_metadata, unprocess
from .codes import open_fraction_penalty
from .data import (BDDFrames, NFSClips, NFSPanFrames, collate_targets, object_subframes,
                   pan_subframes, sample_conditions)
from .decoder import build_decoder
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


def light(sim):
    """Light setting: J (Setting A) or the pilot's per-slot `light` range."""
    return sim["J"] if "J" in sim else sim["light"]


def make_dataset(cfg, split):
    d, sim = cfg["data"], cfg["sim"]
    if d["setting"] == "argo":
        every = 1 if split == "train" else d.get("eval_every", 6)
        return ArgoClips(d["root"], split, max_stride=sim["speed"][1], every=every,
                         flip=split == "train" and d.get("flip", False))
    if d["setting"] == "bdd":
        return BDDFrames(d["root"], split)
    if d["setting"] == "pan":
        margin = math.ceil(sim["speed"][1] / 2) + 2
        return NFSPanFrames(d["root"], split, d["crop"], margin, d.get("stride", 8))
    if d["setting"] == "video":
        return NFSClips(d["root"], split, sim["M"], d["crop"], d.get("max_skip", 4))
    raise ValueError(f"unknown setting {d['setting']!r}")


def make_loader(cfg, split, shuffle, dataset=None):
    d = cfg["data"]
    ds = dataset if dataset is not None else make_dataset(cfg, split)
    workers = d.get("workers", 4)
    return DataLoader(ds, d["batch_size"], shuffle=shuffle, num_workers=workers,
                      drop_last=shuffle, pin_memory=True, persistent_workers=shuffle and workers > 0,
                      collate_fn=collate_targets if d["setting"] in ("bdd", "argo") else None)


_INTERP = {}


def interpolator(device):
    """One frozen RIFE per device (src/interp.py), created on first use."""
    if device not in _INTERP:
        from .interp import Interpolator
        _INTERP[device] = Interpolator().to(device)
    return _INTERP[device]


def make_batch_v2(raw, cfg, device, generator=None, speed=None):
    """v2 (Argoverse): real 30 fps clips -> RIFE sub-frames over an exposure of
    `stride` frame intervals centred on the labelled frame -> linear camera RGB
    per slot. `speed` here is the stride (motion multiplier); a float fixes it."""
    sim = cfg["sim"]
    clips, targets = raw
    clips = clips.to(device, non_blocking=True)
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    B, Fn = clips.shape[:2]
    h = Fn // 2
    J, s, _ = sample_conditions(B, light(sim), sim["speed"], device, generator)
    if speed is not None:
        s = torch.full_like(s, float(speed))
    M, R = sim["M"], sim.get("sub_per_slot", 2)
    N = M * R
    k = (torch.arange(N, device=device, dtype=clips.dtype) + 0.5) / N - 0.5
    times = h + k[None] * s[:, None]                                   # [B, N] frame units
    assert float(times.min()) >= 0 and float(times.max()) <= Fn - 1, "stride exceeds the clip"
    sub = interpolator(device)(clips, times)
    seed = int(torch.randint(2 ** 31 - 1, (1,), generator=generator, device=device)) if generator is not None \
        else int(torch.randint(2 ** 31 - 1, (1,)))
    md = random_metadata(B, torch.Generator().manual_seed(seed), device)
    slots = to_slots(sub, md, M, generator)
    target = process_rgb(unprocess(clips[:, h], md, mosaic_out=False), md)
    return {"slots": slots, "md": md}, target, J, s, targets


def make_batch(raw, cfg, device, generator=None, speed=None):
    """Loader batch -> (sub-frames [B,M,3,H,W] linear with full-open mean 1,
    sharp sRGB target, J [B], speed [B] or None, real targets or None).
    `speed` (a float) overrides the sampled speed (fixed-speed evaluation)."""
    sim, setting = cfg["sim"], cfg["data"]["setting"]
    if setting == "argo":
        return make_batch_v2(raw, cfg, device, generator, speed)
    targets = None
    if setting == "bdd":
        raw, targets = raw
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    raw = raw.to(device, non_blocking=True)
    B = raw.shape[0]
    J, v, angle = sample_conditions(B, light(sim), sim["speed"], device, generator)
    if speed is not None:
        v = torch.full_like(v, float(speed))
    if setting == "video":
        lin = srgb_to_linear(raw)
        sub, tgt, v = lin, lin[:, sim["M"] // 2], None
    elif sim.get("motion", "pan") == "objects":
        # every labelled object gets its own speed and direction (in evaluation all
        # objects move at the cell's speed); the background pans slowly
        K = sim.get("max_objects", 8)
        _, bg_v, bg_a = sample_conditions(B, 1.0, sim.get("bg_speed", [0.0, 4.0]), device, generator)
        u = torch.rand(2, B, K, device=device, generator=generator)
        lo, hi = sim["speed"]
        obj_v = lo + (hi - lo) * u[0] if speed is None else torch.full((B, K), float(speed), device=device)
        v = obj_v.mean(1)
        sub, tgt = object_subframes(srgb_to_linear(raw), [t["boxes"] for t in targets], obj_v,
                                    2 * math.pi * u[1], bg_v, bg_a, sim["M"])
    else:
        size = tuple(raw.shape[-2:]) if setting == "bdd" else cfg["data"]["crop"]
        sub, tgt = pan_subframes(srgb_to_linear(raw), v, angle, sim["M"], size)
    sub, target = expose(sub, tgt)
    return sub, target, J, v, targets


def make_camera(cfg):
    sim = cfg["sim"]
    if sim.get("pipeline") == "v2":
        return CameraV2(cfg["code"], sim["M"], sim)
    return build_camera(cfg["code"], sim["M"], sim["sigma_read"], sim)


def render(camera, decoder, sub, J, noise="gaussian", speed=None):
    """Capture -> decoder -> sRGB (v2 cameras finish with the camera ISP)."""
    out = decoder(camera(sub, J, noise=noise, speed=speed))
    return camera.finish(out) if hasattr(camera, "finish") else out


def motion_weights(targets, stride, lc):
    """Per-object detection-loss weights: 1 + loss.motion_weight for objects whose
    blur over the full-open exposure (track speed x stride, px; the quantity behind
    metrics.BLUR_BINS) is at least loss.motion_thr. None (plain loss) when
    loss.motion_weight is 0 or the data has no track speeds."""
    lam = lc.get("motion_weight", 0.0)
    if not lam or stride is None or targets is None or any("speed" not in t for t in targets):
        return None
    thr = lc.get("motion_thr", 5.0)
    return [1.0 + lam * (t["speed"] * s >= thr).float() for t, s in zip(targets, stride)]


def code_condition(cfg, stride, targets):
    """What a conditional code is selected by, per image. Default: the stride (the
    scene's motion scale, known to the camera like ego-speed). code.cond_on: blur
    uses the blur length (px over the full-open exposure) of the image's objects:
    the code.cond_q quantile (default 0.9) of track speed x stride, 0 without
    objects. It comes from the labels, i.e. an oracle motion estimate (a camera
    would measure it from the previous frames), so it bounds what adapting to the
    scene's motion can give."""
    oc = cfg["code"]
    if oc.get("cond_on", "stride") != "blur":
        return stride
    if targets is None or any("speed" not in t for t in targets):
        raise ValueError("code.cond_on: blur needs the labelled track speeds (loss.det > 0, Argoverse data)")
    q = oc.get("cond_q", 0.9)
    return torch.stack([torch.quantile(t["speed"].float(), q) * s if len(t["speed"]) else s * 0
                        for t, s in zip(targets, stride)])


def psnr(x, y):
    mse = F.mse_loss(x.clamp(0, 1), y, reduction="none").flatten(1).mean(1)
    return (-10 * torch.log10(mse.clamp_min(1e-10))).mean()


def build_detector(cfg):
    dt = cfg["detector"]
    return FrozenDetector(dt["arch"], dt.get("pretrained", True), dt["min_size"], dt["max_size"],
                          dt.get("classes"), dt.get("trainable", False))


class Trainer:
    def __init__(self, cfg, run_dir):
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(cfg.get("seed", 0))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        sim, L, oc = cfg["sim"], cfg["loss"], cfg["code"]
        self.camera = make_camera(cfg).to(self.dev)
        dc = cfg["decoder"]
        self.decoder = build_decoder(cfg, self.camera).to(self.dev)
        self.detector = build_detector(cfg).to(self.dev)

        self.code = getattr(self.camera, "code", None)
        if oc.get("init_from"):
            src = torch.load(os.path.expandvars(oc["init_from"]), map_location=self.dev, weights_only=False)
            self.code.load_state_dict({k[len("code."):]: v for k, v in src["camera"].items()
                                       if k.startswith("code.")})
        self.learn_code = self.code is not None and self.code.learnable and not oc.get("freeze", False)
        groups = []
        if any(True for _ in self.decoder.parameters()):
            groups.append({"params": list(self.decoder.parameters()), "lr": dc["lr"], "name": "decoder"})
        if self.detector.trainable:
            groups.append({"params": [p for p in self.detector.parameters() if p.requires_grad],
                           "lr": cfg["detector"]["lr"], "name": "detector"})
        if self.learn_code:
            groups.append({"params": list(self.code.parameters()), "lr": oc["lr"], "name": "code"})
        elif self.code is not None:
            self.code.requires_grad_(False)
        self.opt = torch.optim.Adam(groups)
        self.code_group = next((g for g in self.opt.param_groups if g["name"] == "code"), None)
        self.trained = [p for g in self.opt.param_groups if g["name"] != "code" for p in g["params"]]
        self.w_det, self.w_rec = L["det"], L["recon"]
        self.step = 0
        self.stop = False
        self._resume()

    # -- checkpointing -------------------------------------------------------
    def _state(self, final=False):
        s = {"step": self.step, "cfg": self.cfg, "camera": self.camera.state_dict(),
             "decoder": self.decoder.state_dict()}
        if self.detector.trainable:
            s["detector"] = self.detector.state_dict()
        if not final:
            s["opt"] = self.opt.state_dict()
        return s

    def save(self, name="ckpt_last.pt", final=False):
        tmp = self.run_dir / (name + ".tmp")
        torch.save(self._state(final), tmp)
        os.replace(tmp, self.run_dir / name)

    def _resume(self):
        path = self.run_dir / "ckpt_last.pt"
        if not path.exists():
            return
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.camera.load_state_dict(s["camera"])
        self.decoder.load_state_dict(s["decoder"])
        if "detector" in s:
            self.detector.load_state_dict(s["detector"])
        if "opt" in s:
            self.opt.load_state_dict(s["opt"])
        self.step = s["step"]
        print(f"resumed from {path} at step {self.step}", flush=True)

    # -- one optimisation step ------------------------------------------------
    def losses(self, sub, target, J, speed, targets, noise="gaussian"):
        recon = render(self.camera, self.decoder, sub, J, noise, code_condition(self.cfg, speed, targets))
        terms = {"recon": F.l1_loss(recon, target)}
        total = self.w_rec * terms["recon"]
        if self.w_det > 0:
            det, parts = self.detector.loss(recon, targets, motion_weights(targets, speed, self.cfg["loss"]))
            terms["det"] = det
            terms.update(parts)
            total = total + self.w_det * det
        oc = self.cfg["code"]
        if self.learn_code and oc.get("open_frac"):
            reg = open_fraction_penalty(self.code.open_fraction(), *oc["open_frac"])
            terms["reg"] = reg
            total = total + oc.get("reg_weight", 1.0) * reg
        terms["loss"] = total
        return total, terms, recon

    def train_step(self, sub, target, J, speed, targets):
        self.camera.train(); self.decoder.train()
        if self.learn_code:   # code held fixed during the decoder warm-up
            warm = self.step < self.cfg["train"].get("code_warmup", 0)
            self.code_group["lr"] = 0.0 if warm else self.cfg["code"]["lr"]
        total, terms, recon = self.losses(sub, target, J, speed, targets)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.trained, self.cfg["train"].get("clip", 1.0))
        self.opt.step()
        terms["psnr"] = psnr(recon.detach(), target)
        if self.code is not None:
            terms["open_frac"] = self.code.open_fraction().detach()
        return {k: float(v.detach()) for k, v in terms.items()}

    def labels(self, target, targets=None):
        """Real boxes when the data has them (BDD), else pseudo-labels on the sharp frame."""
        if targets is not None:
            return targets
        dt = self.cfg["detector"]
        return self.detector.pseudo_label(target, dt["score_thr"])

    # -- validation -----------------------------------------------------------
    @torch.no_grad()
    def validate(self, loader):
        """Fixed images, directions and noise at the run's light and fixed speeds."""
        from torchmetrics.detection import MeanAveragePrecision
        self.camera.eval(); self.decoder.eval()
        row = {}
        for v in self.cfg["train"].get("val_speeds", [0.0, 10.0]):
            g = torch.Generator(device=self.dev).manual_seed(1234)
            torch.manual_seed(1234)
            metric = MeanAveragePrecision(iou_thresholds=[0.5])
            psnrs = []
            for raw in loader:
                sub, target, J, speed, targets = make_batch(raw, self.cfg, self.dev, g, speed=v)
                recon = render(self.camera, self.decoder, sub, J, "poisson",
                               code_condition(self.cfg, speed, targets)).clamp(0, 1)
                psnrs.append(float(psnr(recon, target)))
                metric.update([{k: x.cpu() for k, x in d.items()} for d in self.detector.predict(recon)],
                              [{k: x.cpu() for k, x in d.items()} for d in self.labels(target, targets)])
            row[f"psnr_v{v:g}"] = sum(psnrs) / len(psnrs)
            row[f"map50_v{v:g}"] = float(metric.compute()["map_50"])
        torch.manual_seed(self.cfg.get("seed", 0) + self.step)
        return row

    # -- main loops -------------------------------------------------------------
    def fit(self, overfit=False):
        tc = self.cfg["train"]
        train_loader = make_loader(self.cfg, "train", shuffle=True)
        val_loader = None
        if not overfit:
            val_ds = make_dataset(self.cfg, "val")
            n_val = min(tc.get("val_images", 100), len(val_ds))
            val_loader = make_loader(self.cfg, "val", shuffle=False, dataset=Subset(val_ds, range(n_val)))
        batches = infinite(train_loader)
        log = CSVLog(self.run_dir / ("overfit.csv" if overfit else "log.csv"))
        if overfit:
            fixed = make_batch(next(batches), self.cfg, self.dev)
            fixed_targets = self.labels(fixed[1], fixed[4])
            n = sum(len(t["boxes"]) for t in fixed_targets)
            print(f"overfit batch: {fixed[1].shape[0]} images, {n} boxes", flush=True)
        keep = set(tc.get("keep_ckpts", ()))
        t0 = time.time()
        while self.step < tc["steps"] and not self.stop:
            if overfit:
                sub, target, J, speed, _ = fixed
                targets = fixed_targets
            else:
                sub, target, J, speed, targets = make_batch(next(batches), self.cfg, self.dev)
                targets = self.labels(target, targets) if self.w_det > 0 else None
            row = self.train_step(sub, target, J, speed, targets)
            self.step += 1
            if self.step % tc["log_every"] == 0 or self.step == 1:
                row.update(step=self.step, sec=round(time.time() - t0, 1))
                log.write(row)
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                               for k, v in row.items()), flush=True)
            if not overfit and self.step % tc["val_every"] == 0:
                v = self.validate(val_loader)
                v["step"] = self.step
                CSVLog(self.run_dir / "val.csv").write(v)
                print("VAL", v, flush=True)
                if self.code is not None:
                    torch.save(self.code.pattern().cpu(), self.run_dir / f"code_{self.step:07d}.pt")
            if not overfit and self.step % tc["ckpt_every"] == 0:
                self.save()
            if not overfit and self.step in keep:     # learning-curve snapshots
                self.save(f"ckpt_{self.step:07d}.pt")
        if not overfit:
            self.save(final=self.step >= tc["steps"])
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

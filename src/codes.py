"""Exposure codes: learnable temporal / per-pixel binary codes and fixed baselines.

A code is an on/off pattern over M time slots within one frame. Every code
module's `forward(H, W)` returns a float tensor [M, H, W] with values in {0, 1}.
Temporal codes are constant over space; per-pixel codes are a k x k tile
repeated over the image (a hardware-like constraint, as in Neural Sensors / L-SVPE).
"""
import math

import torch
from torch import nn


class _SignIncludingZero(torch.autograd.Function):
    """Forward: logits >= 0 -> 1 else 0. Backward: gradient passed through,
    clamped to [-1, 1] (L-SVPE, shutters/shutter_utils.py)."""

    @staticmethod
    def forward(ctx, logits):
        return (logits >= 0).to(logits.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad.clamp(-1, 1)


binarize_ste = _SignIncludingZero.apply


def tile_code(c, H, W):
    """[M, k, k] -> [M, H, W] by repeating the tile (top-left aligned)."""
    M, kh, kw = c.shape
    if kh == 1 and kw == 1:
        return c.expand(M, H, W)
    reps_h, reps_w = -(-H // kh), -(-W // kw)
    return c.repeat(1, reps_h, reps_w)[:, :H, :W]


def init_pattern(shape, init, init_open=0.5, init_len=4, g=None):
    """Starting pattern of a learned code; shape (M, k, k)."""
    M, k, _ = shape
    if init == "random":
        return (torch.rand(shape, generator=g) < init_open).float()
    if init == "long":
        return torch.ones(shape)
    if init == "flutter":
        seed = int(torch.randint(0, 2 ** 31, (), generator=g))
        return random_flutter(M, init_open, seed)[:, None, None].expand(shape).clone()
    if init == "stagger":
        return stagger_pattern(M, k, init_len)
    raise ValueError(f"unknown init {init!r}")


class LearnedCode(nn.Module):
    """Learnable binary code. tile=None gives a temporal (global) code."""

    learnable = True
    conditional = False

    def __init__(self, M, tile=None, init="random", init_open=0.5, init_scale=0.5, seed=0, init_len=4):
        super().__init__()
        shape = (M, 1, 1) if tile is None else (M, tile, tile)
        g = torch.Generator().manual_seed(seed)
        p = init_pattern(shape, init, init_open, init_len, g)
        # Small jitter so slots that start equal can still diverge.
        jitter = 0.05 * torch.randn(shape, generator=g)
        self.logits = nn.Parameter((2 * p - 1) * init_scale + jitter)

    def forward(self, H, W):
        return tile_code(binarize_ste(self.logits), H, W)

    def pattern(self):
        """Hard pattern [M, k, k] for logging and visualization."""
        return (self.logits.detach() >= 0).float()

    def open_fraction(self):
        """Fraction of open slots (STE: hard value, soft gradient)."""
        return binarize_ste(self.logits).mean()


class ConditionalCode(nn.Module):
    """A lookup table of learnable codes, one per (light, speed) bin, chosen per
    sample from the capture conditions (light is what auto-exposure meters;
    speed would come from ego-motion). Bins are uniform in log-light and speed, or
    split at `speed_edges` (ascending inner edges, e.g. blur lengths in px) if given.
    forward(H, W, light, speed) -> [B, M, H, W]."""

    learnable = True
    conditional = True

    def __init__(self, M, tile=None, light_bins=3, speed_bins=1, light_range=(1, 100),
                 speed_range=(0, 32), init="random", init_open=0.5, init_scale=0.5, seed=0, init_len=4,
                 speed_edges=None):
        super().__init__()
        k = 1 if tile is None else tile
        self.speed_edges = None if speed_edges is None else [float(e) for e in speed_edges]
        if self.speed_edges is not None:
            assert self.speed_edges == sorted(self.speed_edges), "speed_edges must be ascending"
            speed_bins = len(self.speed_edges) + 1
        self.nl, self.ns = light_bins, speed_bins
        self.light_range, self.speed_range = tuple(light_range), tuple(speed_range)
        g = torch.Generator().manual_seed(seed)
        p = torch.stack([init_pattern((M, k, k), init, init_open, init_len, g)
                         for _ in range(light_bins * speed_bins)])
        jitter = 0.05 * torch.randn(p.shape, generator=g)
        self.logits = nn.Parameter((2 * p - 1) * init_scale + jitter)     # [bins, M, k, k]

    @staticmethod
    def _bin(v, lo, hi, n):
        return ((v - lo) / (hi - lo) * n).floor().long().clamp(0, n - 1)

    def bin_index(self, light, speed=None):
        if self.nl == 1:                       # light fixed per run (Setting A): speed only
            i = torch.zeros(light.shape, dtype=torch.long, device=light.device)
        else:
            lo, hi = math.log(self.light_range[0]), math.log(self.light_range[1])
            i = self._bin(light.log(), lo, hi, self.nl)
        if self.ns == 1:
            return i
        if speed is None:
            raise ValueError("speed-conditioned code needs the speed of each sample")
        if self.speed_edges is not None:       # bin b holds edges[b-1] <= speed < edges[b]
            j = torch.bucketize(speed, torch.tensor(self.speed_edges, device=speed.device, dtype=speed.dtype),
                                right=True)
        else:
            j = self._bin(speed, *self.speed_range, self.ns)
        return i * self.ns + j

    def forward(self, H, W, light, speed=None):
        c = binarize_ste(self.logits)[self.bin_index(light, speed)]       # [B, M, k, k]
        B, M, kh, kw = c.shape
        if kh == 1 and kw == 1:
            return c.expand(B, M, H, W)
        return c.repeat(1, 1, -(-H // kh), -(-W // kw))[..., :H, :W]

    def pattern(self):
        """[light_bins * speed_bins, M, k, k], light-major."""
        return (self.logits.detach() >= 0).float()

    def open_fraction(self):
        return binarize_ste(self.logits).mean()


class FixedCode(nn.Module):
    learnable = False
    conditional = False

    def __init__(self, pattern):
        super().__init__()
        pattern = torch.as_tensor(pattern, dtype=torch.float32)
        if pattern.dim() == 1:
            pattern = pattern[:, None, None]
        self.register_buffer("code", pattern)

    def forward(self, H, W):
        return tile_code(self.code, H, W)

    def pattern(self):
        return self.code

    def open_fraction(self):
        return self.code.mean()


def single_exposure(M, length):
    """One contiguous open window of `length` slots, centred in the frame."""
    if not 1 <= length <= M:
        raise ValueError(f"length must be in [1, {M}], got {length}")
    start = (M - length) // 2
    p = torch.zeros(M)
    p[start:start + length] = 1
    return p


def random_flutter(M, open_frac=0.5, seed=0):
    """Fixed random binary code with round(open_frac * M) open slots (DECENT-style)."""
    g = torch.Generator().manual_seed(seed)
    n_open = max(1, round(open_frac * M))
    p = torch.zeros(M)
    p[torch.randperm(M, generator=g)[:n_open]] = 1
    return p


BAYER4 = torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])


def stagger_pattern(M, tile, length):
    """Per-pixel staggered exposures: every pixel of the k x k tile opens one
    window of `length` slots, start times spread over the frame in ordered-dither
    order so neighbouring pixels sample different times. [M, k, k]."""
    n = tile * tile
    if tile == 4:
        rank = BAYER4
    else:
        rank = torch.arange(n).view(tile, tile)
    start = torch.round(rank.float() * (M - length) / max(n - 1, 1)).long()
    t = torch.arange(M).view(M, 1, 1)
    return ((t >= start) & (t < start + length)).float()


def open_fraction_penalty(frac, lo, hi):
    """Quadratic penalty outside [lo, hi]; zero inside."""
    return torch.relu(lo - frac) ** 2 + torch.relu(frac - hi) ** 2


def build_code(cfg, M, sim=None):
    """Code from a config dict. Burst capture is not a code; see capture.build_camera.
    `sim` (light / speed ranges) is only needed by the conditional code."""
    kind = cfg["type"]
    init = dict(init=cfg.get("init", "random"), init_open=cfg.get("init_open", 0.5),
                seed=cfg.get("seed", 0), init_len=cfg.get("init_len", 4))
    if kind == "temporal":
        return LearnedCode(M, None, **init)
    if kind == "pixel":
        return LearnedCode(M, cfg.get("tile", 4), **init)
    if kind == "conditional":
        sim = sim or {}
        J = sim.get("J")
        light_range = cfg.get("light_range", J if isinstance(J, (list, tuple)) else (3, 3000))
        return ConditionalCode(M, cfg.get("tile"), cfg.get("light_bins", 3), cfg.get("speed_bins", 1),
                               light_range, sim.get("speed", (0, 20)), **init, speed_edges=cfg.get("cond_edges"))
    if kind == "stagger":
        return FixedCode(stagger_pattern(M, cfg.get("tile", 4), cfg["length"]))
    if kind == "short":
        return FixedCode(single_exposure(M, 1))
    if kind == "long":
        return FixedCode(torch.ones(M))
    if kind == "single":
        return FixedCode(single_exposure(M, cfg["length"]))
    if kind == "flutter":
        return FixedCode(random_flutter(M, cfg.get("flutter_open", 0.5), cfg.get("seed", 0)))
    raise ValueError(f"unknown code type {kind!r}")

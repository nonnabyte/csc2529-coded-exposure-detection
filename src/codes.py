"""Exposure codes: learnable temporal / per-pixel binary codes and fixed baselines.

A code is an on/off pattern over M time slots within one frame. Every code
module's `forward(H, W)` returns a float tensor [M, H, W] with values in {0, 1}.
Temporal codes are constant over space; per-pixel codes are a k x k tile
repeated over the image (a hardware-like constraint, as in Neural Sensors / L-SVPE).
"""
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


class LearnedCode(nn.Module):
    """Learnable binary code. tile=None gives a temporal (global) code."""

    learnable = True

    def __init__(self, M, tile=None, init="random", init_open=0.5, init_scale=0.5, seed=0):
        super().__init__()
        shape = (M, 1, 1) if tile is None else (M, tile, tile)
        g = torch.Generator().manual_seed(seed)
        if init == "random":
            p = (torch.rand(shape, generator=g) < init_open).float()
        elif init == "long":
            p = torch.ones(shape)
        else:
            raise ValueError(f"unknown init {init!r}")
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


class FixedCode(nn.Module):
    learnable = False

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


def random_flutter(M, open_frac=0.6, seed=0):
    """Fixed random binary code with round(open_frac * M) open slots (DECENT-style)."""
    g = torch.Generator().manual_seed(seed)
    n_open = max(1, round(open_frac * M))
    p = torch.zeros(M)
    p[torch.randperm(M, generator=g)[:n_open]] = 1
    return p


def open_fraction_penalty(frac, lo, hi):
    """Quadratic penalty outside [lo, hi]; zero inside."""
    return torch.relu(lo - frac) ** 2 + torch.relu(frac - hi) ** 2


def build_code(cfg, M):
    """Code from a config dict. Burst capture is not a code; see capture.build_camera."""
    kind = cfg["type"]
    if kind == "temporal":
        return LearnedCode(M, None, cfg.get("init", "random"), cfg.get("init_open", 0.5),
                           seed=cfg.get("seed", 0))
    if kind == "pixel":
        return LearnedCode(M, cfg.get("tile", 4), cfg.get("init", "random"),
                           cfg.get("init_open", 0.5), seed=cfg.get("seed", 0))
    if kind == "short":
        return FixedCode(single_exposure(M, 1))
    if kind == "long":
        return FixedCode(torch.ones(M))
    if kind == "single":
        return FixedCode(single_exposure(M, cfg["length"]))
    if kind == "flutter":
        return FixedCode(random_flutter(M, cfg.get("flutter_open", 0.6), cfg.get("seed", 0)))
    raise ValueError(f"unknown code type {kind!r}")

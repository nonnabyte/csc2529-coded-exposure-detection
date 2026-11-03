"""Simulated capture: coded exposure over M sharp sub-frames with shot and read noise.

    y(p) = Poisson( L * sum_t c_t(p) * x_t(p) ) + N(0, sigma_read^2)

x_t are linear-intensity sub-frames in [0, 1] and L is the light level in
photo-electrons per sub-frame slot for a white pixel. The measurement is divided
by its expected white level (L * number of open slots) before the decoder, so the
decoder sees a roughly [0, 1] image whose noise level depends on light and code.
"""
import torch
from torch import nn

from .codes import build_code

NOISE_MODES = ("gaussian", "poisson", "none")


def srgb_to_linear(x):
    return x.clamp(0, 1) ** 2.2


def add_noise(rate, sigma_read, mode):
    """rate: expected electrons. 'gaussian' is the reparameterized shot-noise
    approximation used for training; 'poisson' is exact (no gradient)."""
    if mode == "none":
        return rate
    if mode == "gaussian":
        shot = rate + rate.clamp_min(1e-8).sqrt() * torch.randn_like(rate)
    elif mode == "poisson":
        shot = torch.poisson(rate.detach().clamp_min(0))
    else:
        raise ValueError(f"noise mode must be one of {NOISE_MODES}, got {mode!r}")
    return shot + sigma_read * torch.randn_like(rate)


class CodedCamera(nn.Module):
    """One readout per frame through a (learned or fixed) code."""

    def __init__(self, code, M, sigma_read=2.0, append_code=False):
        super().__init__()
        self.code, self.M, self.sigma_read = code, M, sigma_read
        self.append_code = append_code
        self.in_channels = 3 + (M if append_code else 0)

    def forward(self, x, light, noise="gaussian", normalize=True, speed=None):
        """x: [B, M, 3, H, W] sRGB sub-frames; light: [B] electrons per slot;
        speed: [B] px / frame, only read by a conditional code."""
        B, M, _, H, W = x.shape
        assert M == self.M, f"expected {self.M} sub-frames, got {M}"
        if self.code.conditional:
            c = self.code(H, W, light, speed)                 # [B, M, H, W]
        else:
            c = self.code(H, W).unsqueeze(0).expand(B, -1, -1, -1)
        L = light.view(B, 1, 1, 1)
        rate = L * torch.einsum("bmchw,bmhw->bchw", srgb_to_linear(x), c)
        y = add_noise(rate, self.sigma_read, noise)
        if normalize:
            y = y / (L * c.sum(1, keepdim=True).clamp_min(1))
        if self.append_code:
            y = torch.cat([y, c], 1)
        return y


class BurstCamera(nn.Module):
    """N separate readouts of M/N slots each; read noise is paid N times.
    The decoder gets the N normalized frames stacked as channels."""

    def __init__(self, n, M, sigma_read=2.0):
        super().__init__()
        if M % n:
            raise ValueError(f"M={M} must be divisible by burst length n={n}")
        self.n, self.M, self.sigma_read = n, M, sigma_read
        self.in_channels = 3 * n

    def forward(self, x, light, noise="gaussian", normalize=True, speed=None):
        B, M, C, H, W = x.shape
        L = light.view(B, 1, 1, 1, 1)
        rate = L * srgb_to_linear(x).view(B, self.n, M // self.n, C, H, W).sum(2)
        y = add_noise(rate, self.sigma_read, noise)
        if normalize:
            y = y / (L * (M // self.n))
        return y.reshape(B, self.n * C, H, W)


def build_camera(cfg, M, sigma_read, sim=None):
    if cfg["type"] == "burst":
        return BurstCamera(cfg["n"], M, sigma_read)
    return CodedCamera(build_code(cfg, M, sim), M, sigma_read, cfg.get("append_code", False))

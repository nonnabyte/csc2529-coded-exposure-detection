"""Simulated capture: coded exposure over M sharp sub-frames with shot and read noise.

    y(p) = Poisson( (J / M) * sum_t c_t(p) * x_t(p) ) + N(0, sigma_r^2)   per readout

x_t are linear sub-frames scaled per image so that the full-open frame
(1/M) sum_t x_t has mean 1 (`expose`): J is then the mean number of
photo-electrons per pixel for a full-open frame (EXPERIMENT_PLAN, Sec. 4), and
scaling every image to the same mean plays the role of auto-exposure metering.
The measurement is divided by its expected level (J/M * open slots) before the
decoder. The sharp target is the same normalised middle frame, tone-mapped at a
fixed mid-grey (`tone_map`), so the decoder never has to guess the scene's
absolute brightness.
"""
import torch
from torch import nn

from .codes import build_code

NOISE_MODES = ("gaussian", "poisson", "none")
MID_GREY = 0.18          # linear value the image mean is mapped to for display / detection


def srgb_to_linear(x):
    return x.clamp(0, 1) ** 2.2


def linear_to_srgb(x):
    return x.clamp(0, 1) ** (1 / 2.2)


def expose(sub, target):
    """Linear sub-frames [B, M, 3, H, W] and linear sharp target [B, 3, H, W] ->
    (sub-frames scaled so the full-open frame has mean 1, sRGB target at MID_GREY)."""
    scale = sub.mean(dim=(1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
    return sub / scale, tone_map(target / scale[:, 0])


def tone_map(x):
    """Normalised linear image (mean ~1) -> sRGB with the mean at MID_GREY."""
    return linear_to_srgb(MID_GREY * x)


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

    def forward(self, x, J, noise="gaussian", normalize=True, speed=None):
        """x: [B, M, 3, H, W] linear sub-frames from `expose`; J: [B] electrons per
        pixel for a full-open frame; speed: [B] px / frame, only read by a
        conditional code."""
        B, M, _, H, W = x.shape
        assert M == self.M, f"expected {self.M} sub-frames, got {M}"
        if self.code.conditional:
            c = self.code(H, W, J, speed)                     # [B, M, H, W]
        else:
            c = self.code(H, W).unsqueeze(0).expand(B, -1, -1, -1)
        per_slot = (J / M).view(B, 1, 1, 1)
        rate = per_slot * torch.einsum("bmchw,bmhw->bchw", x, c)
        y = add_noise(rate, self.sigma_read, noise)
        if normalize:
            y = y / (per_slot * c.sum(1, keepdim=True).clamp_min(1))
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

    def forward(self, x, J, noise="gaussian", normalize=True, speed=None):
        B, M, C, H, W = x.shape
        per_slot = (J / M).view(B, 1, 1, 1, 1)
        rate = per_slot * x.view(B, self.n, M // self.n, C, H, W).sum(2)
        y = add_noise(rate, self.sigma_read, noise)
        if normalize:
            y = y / (per_slot * (M // self.n))
        return y.reshape(B, self.n * C, H, W)


def build_camera(cfg, M, sigma_read, sim=None):
    if cfg["type"] == "burst":
        return BurstCamera(cfg.get("n", M), M, sigma_read)
    return CodedCamera(build_code(cfg, M, sim), M, sigma_read, cfg.get("append_code", False))

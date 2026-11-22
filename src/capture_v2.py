"""v2 coded capture on unprocessed raw with a physics-based sensor (PLAN_V2, Stage 2).

Order follows RSBlur (Rim et al., ECCV 2022): sharp sRGB sub-frames (interpolated)
-> linear camera RGB (Brooks unprocessing, src/isp.py) -> saturation synthesis
-> average within each code slot -> code -> RGGB mosaic -> sensor (src/sensor.py:
shot noise, ELD read and row noise, auto-ISO gain, full well, 14-bit ADC).

Units. Let bay[m] be the mosaicked linear slot frames. Electrons per slot are
    rate[m] = scale * bay[m] / M,   scale = J / mean(bay)
so a full-open exposure (all M slots) collects J e- per photosite on average
(J = light level; exposure metering, as in v1). A code collects
    e = sum_m c[m] * rate[m].
Each capture sets its ISO gain K from its own expected mean e- (auto-ISO); its raw
DN divided by K * expected mean is the decoder input (mean ~ 1).

Saturation (RSBlur Eqs. 1-2): 8-bit sources are clipped, so a pixel that is white
(>= SAT_LEVEL) in a source frame gets alpha ~ U(0.25, 1.75) of white added before
averaging; the sensor's full well and ADC then clip as a real camera would.

The decoder predicts full-resolution linear camera RGB divided by the scene's
mean linear level (known to the camera from metering); `finish` multiplies the
level back and runs the camera's known ISP (white balance, colour matrix, gamma,
tone curve) to sRGB for the detector.
"""
import torch
from torch import nn

from .codes import build_code
from .isp import mosaic, process_rgb, unprocess
from .sensor import Sensor

SAT_LEVEL = 0.99


def to_slots(sub_srgb, md, M, generator=None, saturation=True):
    """sub_srgb [B, N, 3, H, W] (N = M * R sub-frames, sRGB) -> linear camera RGB
    per slot [B, M, 3, H, W] (mean over the R sub-frames of each slot)."""
    B, N, C, H, W = sub_srgb.shape
    assert N % M == 0, f"{N} sub-frames do not split into {M} slots"
    lin = unprocess(sub_srgb, md, mosaic_out=False)
    if saturation:
        alpha = torch.empty(B, 1, 1, 1, 1, device=lin.device).uniform_(0.25, 1.75, generator=generator)
        lin = lin + alpha * (sub_srgb >= SAT_LEVEL).float()
    return lin.view(B, M, N // M, C, H, W).mean(2)


class CameraV2(nn.Module):
    """Coded (or burst) capture of slot frames into normalized raw for the decoder."""

    def __init__(self, code_cfg, M, sim=None):
        super().__init__()
        sim = sim or {}
        self.M = M
        self.sensor = Sensor(target=sim.get("iso_target", 0.18), read_scale=sim.get("read_scale", 1.0))
        self.burst = code_cfg["type"] == "burst"
        self.n = code_cfg.get("n", M) if self.burst else 1
        if self.burst and M % self.n:
            raise ValueError(f"M={M} must be divisible by burst length n={self.n}")
        self.code = None if self.burst else build_code(code_cfg, M, sim)
        self.append_code = code_cfg.get("append_code", False) and not self.burst
        self.in_channels = 4 * self.n + (4 * M if self.append_code else 0)
        self._ctx = None

    def forward(self, batch, J, noise="gaussian", speed=None, generator=None):
        """batch: {"slots": [B, M, 3, H, W] linear camera RGB, "md": metadata};
        J: [B] e- per photosite for a full-open frame. Returns the decoder
        input [B, C, H/2, W/2]."""
        slots, md = batch["slots"], batch["md"]
        B, M, _, H, W = slots.shape
        assert M == self.M
        bay = mosaic(slots)                                              # [B, M, 4, h, w]
        level = bay.mean(dim=(1, 2, 3, 4)).clamp_min(1e-6)               # scene mean (linear)
        rate = (J / level).view(B, 1, 1, 1, 1) * bay / M                 # e- per slot
        if self.burst:
            per = rate.view(B, self.n, M // self.n, *rate.shape[2:]).sum(2)    # [B, n, 4, h, w]
            expected = per.mean(dim=(1, 2, 3, 4))                        # [B] e- per readout
            K = self.sensor.gain(expected)                               # same ISO for every readout
            D = self.sensor.capture(per.flatten(1, 2), K, generator, noise, readouts=self.n).view_as(per)
            y = (D / (K * expected).view(B, 1, 1, 1, 1)).flatten(1, 2)
        else:
            c = self.code(H, W, J, speed) if self.code.conditional else \
                self.code(H, W).unsqueeze(0).expand(B, -1, -1, -1)       # [B, M, H, W]
            cb = mosaic(c.unsqueeze(2).expand(B, M, 3, H, W))            # code at each photosite
            e = (cb * rate).sum(1)                                       # [B, 4, h, w]
            expected = e.mean(dim=(1, 2, 3)).clamp_min(1e-6)
            K = self.sensor.gain(expected)
            D = self.sensor.capture(e, K, generator, noise)
            y = D / (K * expected).view(B, 1, 1, 1)
            if self.append_code:
                y = torch.cat([y, cb.flatten(1, 2)], 1)
        self._ctx = {"md": md, "level": level, "K": K.detach(), "expected": expected.detach()}
        return y

    def finish(self, dec_out):
        """Decoder output [B, 3, H, W] (linear camera RGB / scene level) -> sRGB."""
        return process_rgb(dec_out * self._ctx["level"].view(-1, 1, 1, 1), self._ctx["md"])

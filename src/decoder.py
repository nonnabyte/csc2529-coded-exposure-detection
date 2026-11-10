"""U-Net decoder: coded measurement -> sharp middle frame (sRGB).

Adapted from L-SVPE's nets/unet.py: conv-ReLU double blocks, max-pool down,
bilinear up + skip concatenation. Inputs of any size are reflect-padded to a
multiple of 2**depth and cropped back.
"""
import torch
import torch.nn.functional as F
from torch import nn


def double_conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch, out_ch=3, base=32, depth=4):
        super().__init__()
        self.depth = depth
        chs = [base * 2 ** i for i in range(depth + 1)]
        self.down = nn.ModuleList([double_conv(in_ch, chs[0])] +
                                  [double_conv(chs[i], chs[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([double_conv(chs[i + 1] + chs[i], chs[i])
                                 for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for block in self.up:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], 1))
        return self.out(x)[..., :H, :W]


class ToneMapOnly(nn.Module):
    """No decoder: the normalized capture is tone-mapped like the target and fed to
    the detector as is (gate 3, and the fine-tuned-detector baseline). Burst
    frames (3n channels) are averaged; appended code channels are dropped."""

    def __init__(self, in_ch, n_frames=1):
        super().__init__()
        self.n = n_frames

    def forward(self, y):
        from .capture import tone_map
        B, _, H, W = y.shape
        x = y[:, :3 * self.n].reshape(B, self.n, 3, H, W).mean(1)
        return tone_map(x)


class RawUNet(nn.Module):
    """v2: half-resolution packed raw [B, C, H/2, W/2] -> full-resolution linear
    camera RGB [B, 3, H, W]. Residual: a bilinear demosaic of the capture (burst
    readouts averaged) plus a U-Net correction (12 channels + pixel shuffle) whose
    last layer starts at zero, so training starts from the plain capture rather
    than from a black image (whose clamped, gamma-encoded output gives vanishing
    or exploding gradients)."""

    def __init__(self, in_ch, base=32, depth=4, n_frames=1):
        super().__init__()
        self.n = n_frames
        self.net = UNet(in_ch, 12, base, depth)
        nn.init.zeros_(self.net.out.weight)
        nn.init.zeros_(self.net.out.bias)

    def forward(self, y):
        from .isp import demosaic
        B, _, h, w = y.shape
        base = demosaic(y[:, :4 * self.n].reshape(B, self.n, 4, h, w).mean(1))
        return base + F.pixel_shuffle(self.net(y), 2)


class RawToneMap(nn.Module):
    """v2, no decoder: bilinear demosaic of the (first readout of the) raw; the
    camera's ISP then makes sRGB (camera.finish). Burst readouts are averaged."""

    def __init__(self, n_frames=1):
        super().__init__()
        self.n = n_frames

    def forward(self, y):
        from .isp import demosaic
        B, _, h, w = y.shape
        return demosaic(y[:, :4 * self.n].reshape(B, self.n, 4, h, w).mean(1))


def build_decoder(cfg, camera):
    """cfg: the run config; decoder.type 'unet' (default) or 'none'. v2 cameras
    (sim.pipeline: v2) take packed raw and output full-resolution linear RGB."""
    dc = cfg["decoder"]
    v2 = cfg.get("sim", {}).get("pipeline") == "v2"
    if dc.get("type", "unet") == "none":
        return RawToneMap(getattr(camera, "n", 1)) if v2 else ToneMapOnly(camera.in_channels, getattr(camera, "n", 1))
    if v2:
        return RawUNet(camera.in_channels, dc["base"], dc["depth"], getattr(camera, "n", 1))
    return UNet(camera.in_channels, 3, dc["base"], dc["depth"])

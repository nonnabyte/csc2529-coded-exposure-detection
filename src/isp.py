"""sRGB <-> camera raw, ported from Brooks et al., "Unprocessing Images for Learned
Raw Denoising" (CVPR 2019), google-research/unprocessing (unprocess.py, process.py).

Unprocess: inverse smoothstep tone curve -> inverse gamma (2.2) -> inverse colour
correction (random convex mix of four XYZ->camera matrices) -> inverse white
balance and brightening (random gains; saturated pixels protected) -> RGGB mosaic.
Process: white balance -> bilinear demosaic -> colour correction -> gamma
(the reference `process` omits the tone curve; `process(..., tone=True)` adds the
smoothstep back so that process(unprocess(x)) returns x).

Differences from the reference, on purpose:
  - batched PyTorch; metadata is per image;
  - `unprocess(..., mosaic=False)` returns linear camera RGB, because coded
    sub-frames are summed before the mosaic (the mosaic is linear, so the order
    does not matter, and it keeps the full-resolution frames for motion).
"""
import torch
import torch.nn.functional as F

XYZ2CAMS = torch.tensor([[[1.0234, -0.2969, -0.2266], [-0.5625, 1.6328, -0.0469], [-0.0703, 0.2188, 0.6406]],
                         [[0.4913, -0.0541, -0.0202], [-0.613, 1.3513, 0.2906], [-0.1564, 0.2151, 0.7183]],
                         [[0.838, -0.263, -0.0639], [-0.2887, 1.0725, 0.2496], [-0.0627, 0.1427, 0.5438]],
                         [[0.6596, -0.2079, -0.0562], [-0.4782, 1.3016, 0.1933], [-0.097, 0.1581, 0.5181]]])
RGB2XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]])


def random_ccm(B, generator=None, device="cpu"):
    """[B, 3, 3] RGB -> camera matrices, rows normalized to sum 1."""
    w = torch.empty(B, 4, 1, 1).uniform_(1e-8, 1e8, generator=generator)
    xyz2cam = (XYZ2CAMS[None] * w).sum(1) / w.sum(1)
    rgb2cam = xyz2cam @ RGB2XYZ
    return (rgb2cam / rgb2cam.sum(-1, keepdim=True)).to(device)


def random_gains(B, generator=None, device="cpu"):
    """Brightening and white-balance gains [B] (Brooks' distributions)."""
    rgb = 1.0 / (0.8 + 0.1 * torch.randn(B, generator=generator))
    red = torch.empty(B).uniform_(1.9, 2.4, generator=generator)
    blue = torch.empty(B).uniform_(1.5, 1.9, generator=generator)
    return rgb.to(device), red.to(device), blue.to(device)


def random_metadata(B, generator=None, device="cpu"):
    rgb2cam = random_ccm(B, generator, device)
    rgb_gain, red_gain, blue_gain = random_gains(B, generator, device)
    return {"rgb2cam": rgb2cam, "cam2rgb": torch.linalg.inv(rgb2cam), "rgb_gain": rgb_gain,
            "red_gain": red_gain, "blue_gain": blue_gain}


def _bcast(v, x):
    """[B] metadata -> broadcastable over x [B, ..., C, H, W]."""
    return v.view(-1, *([1] * (x.dim() - 1)))


def inverse_smoothstep(x):
    x = x.clamp(0, 1)
    return 0.5 - torch.sin(torch.asin(1.0 - 2.0 * x) / 3.0)


def smoothstep(x):
    x = x.clamp(0, 1)
    return 3 * x ** 2 - 2 * x ** 3


def apply_ccm(x, ccm):
    """x [B, ..., 3, H, W], ccm [B, 3, 3] -> ccm @ pixel."""
    shape = x.shape
    x = x.reshape(shape[0], -1, 3, shape[-2] * shape[-1])
    return (ccm[:, None] @ x).reshape(shape)


def safe_invert_gains(x, md):
    gains = torch.stack([1.0 / md["red_gain"], torch.ones_like(md["red_gain"]), 1.0 / md["blue_gain"]], -1)
    gains = gains / md["rgb_gain"][:, None]                               # [B, 3]
    gains = gains.view(gains.shape[0], *([1] * (x.dim() - 4)), 3, 1, 1)
    gray = x.mean(-3, keepdim=True)
    mask = ((gray - 0.9).clamp_min(0) / 0.1) ** 2
    return x * torch.maximum(mask + (1 - mask) * gains, gains)


def mosaic(x):
    """[..., 3, H, W] -> RGGB planes [..., 4, H/2, W/2]."""
    return torch.stack([x[..., 0, 0::2, 0::2], x[..., 1, 0::2, 1::2],
                        x[..., 1, 1::2, 0::2], x[..., 2, 1::2, 1::2]], -3)


def unprocess(srgb, md, mosaic_out=True):
    """sRGB [B, ..., 3, H, W] in [0, 1] -> linear camera raw in [0, 1]
    (RGGB [B, ..., 4, H/2, W/2], or camera RGB if mosaic_out=False)."""
    x = inverse_smoothstep(srgb)
    x = x.clamp_min(1e-8) ** 2.2
    x = apply_ccm(x, md["rgb2cam"])
    x = safe_invert_gains(x, md).clamp(0, 1)
    return mosaic(x) if mosaic_out else x


def apply_gains(bayer, md):
    g = torch.stack([md["red_gain"], torch.ones_like(md["red_gain"]),
                     torch.ones_like(md["red_gain"]), md["blue_gain"]], -1)
    return bayer * g.view(g.shape[0], *([1] * (bayer.dim() - 4)), 4, 1, 1)


def demosaic(bayer):
    """Bilinear demosaic of RGGB planes [B, 4, h, w] -> RGB [B, 3, 2h, 2w]."""
    B, _, h, w = bayer.shape
    H, W = 2 * h, 2 * w
    raw = torch.zeros(B, 1, H, W, dtype=bayer.dtype, device=bayer.device)
    raw[:, 0, 0::2, 0::2] = bayer[:, 0]
    raw[:, 0, 0::2, 1::2] = bayer[:, 1]
    raw[:, 0, 1::2, 0::2] = bayer[:, 2]
    raw[:, 0, 1::2, 1::2] = bayer[:, 3]
    masks = torch.zeros(3, 1, H, W, dtype=bayer.dtype, device=bayer.device)
    masks[0, 0, 0::2, 0::2] = 1
    masks[1, 0, 0::2, 1::2] = 1
    masks[1, 0, 1::2, 0::2] = 1
    masks[2, 0, 1::2, 1::2] = 1
    k_rb = torch.tensor([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=bayer.dtype,
                        device=bayer.device)
    k_g = torch.tensor([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=bayer.dtype,
                       device=bayer.device)
    out = []
    for c, k in ((0, k_rb), (1, k_g), (2, k_rb)):
        plane = F.pad(raw * masks[c], (1, 1, 1, 1), mode="reflect")
        out.append(F.conv2d(plane, k.view(1, 1, 3, 3)))
    return torch.cat(out, 1)


def process(bayer, md, tone=True):
    """RGGB raw [B, 4, h, w] -> sRGB [B, 3, 2h, 2w] (Brooks' process, + tone curve)."""
    x = apply_gains(bayer, md).clamp(0, 1)
    x = demosaic(x)
    x = apply_ccm(x, md["cam2rgb"] * md["rgb_gain"].view(-1, 1, 1)).clamp(0, 1)
    x = x.clamp_min(1e-8) ** (1 / 2.2)
    return smoothstep(x) if tone else x


def apply_gains_rgb(rgb, md):
    """White balance on full-resolution camera RGB [B, 3, H, W]."""
    g = torch.stack([md["red_gain"], torch.ones_like(md["red_gain"]), md["blue_gain"]], -1)
    return rgb * g.view(-1, 3, 1, 1)


def process_rgb(rgb, md, tone=True):
    """Linear camera RGB [B, 3, H, W] -> sRGB: the same steps as `process`
    without the demosaic (the decoder outputs full-resolution RGB)."""
    x = apply_gains_rgb(rgb.clamp_min(0), md).clamp(0, 1)
    x = apply_ccm(x, md["cam2rgb"] * md["rgb_gain"].view(-1, 1, 1)).clamp(0, 1)
    x = x.clamp_min(1e-8) ** (1 / 2.2)
    return smoothstep(x) if tone else x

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

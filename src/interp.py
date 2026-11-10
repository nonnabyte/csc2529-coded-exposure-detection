"""Frame interpolation with RIFE (Huang et al., ECCV 2022), the authors' maintained
Practical-RIFE v4.25 model (arbitrary timestep). Used as RSBlur does: off-the-shelf,
in sRGB, to fill the gaps between 30 fps frames before averaging (PLAN_V2, Stage 2.1).

Setup (cluster): $P/repos/Practical-RIFE (git clone hzwer/Practical-RIFE) with the
v4.25 weights unpacked into its train_log/ (IFNet_HDv3.py, flownet.pkl).
"""
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

RIFE_DIR = Path(os.path.expandvars(os.environ.get("RIFE_DIR", "$P/repos/Practical-RIFE")))


class Interpolator(torch.nn.Module):
    """frames [B, F, 3, H, W] (sRGB, real frames at integer times 0..F-1),
    times [B, T] (in frame units) -> [B, T, 3, H, W]. Frozen; no gradients."""

    def __init__(self, rife_dir=RIFE_DIR, scale=1.0, chunk=8, half=False):
        super().__init__()
        sys.path.insert(0, str(rife_dir))
        from train_log.IFNet_HDv3 import IFNet          # noqa: E402  (official code)
        self.flownet = IFNet()
        state = torch.load(Path(rife_dir) / "train_log" / "flownet.pkl", map_location="cpu", weights_only=True)
        # As the official loader (RIFE_HDv3.load_model, strict=False): the file also
        # holds "teacher" and "caltime", which IFNet_HDv3.py comments out as "not used
        # during inference". Every inference weight must load; nothing else may be extra.
        res = self.flownet.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
        extra = [k for k in res.unexpected_keys if not k.startswith(("teacher.", "caltime."))]
        if res.missing_keys or extra:
            raise RuntimeError(f"RIFE weights do not match: missing {res.missing_keys[:5]}, unexpected {extra[:5]}")
        self.flownet.eval().requires_grad_(False)
        self.scale, self.chunk, self.half = scale, chunk, half

    @torch.no_grad()
    def forward(self, frames, times):
        B, Fn, C, H, W = frames.shape
        T = times.shape[1]
        i0 = times.floor().clamp(0, Fn - 2).long()                       # [B, T]
        frac = (times - i0).clamp(0, 1)
        b = torch.arange(B, device=frames.device)[:, None].expand(B, T)
        img0, img1 = frames[b, i0].flatten(0, 1), frames[b, i0 + 1].flatten(0, 1)   # [B*T, 3, H, W]
        frac = frac.flatten()
        out = torch.empty_like(img0)
        exact0, exact1 = frac < 1e-4, frac > 1 - 1e-4
        out[exact0], out[exact1] = img0[exact0], img1[exact1]
        mid = ~(exact0 | exact1)
        if mid.any():
            out[mid] = self._rife(img0[mid], img1[mid], frac[mid])
        return out.view(B, T, C, H, W)

    def _rife(self, a, b, t):
        pad = max(128, int(128 / self.scale))
        H, W = a.shape[-2:]
        ph, pw = math.ceil(H / pad) * pad - H, math.ceil(W / pad) * pad - W
        a, b = F.pad(a, (0, pw, 0, ph)), F.pad(b, (0, pw, 0, ph))
        scale_list = [16 / self.scale, 8 / self.scale, 4 / self.scale, 2 / self.scale, 1 / self.scale]
        outs = []
        for s in range(0, len(t), self.chunk):
            sl = slice(s, s + self.chunk)
            ts = t[sl].view(-1, 1, 1, 1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.half and a.is_cuda):
                _, _, merged = self.flownet(torch.cat([a[sl], b[sl]], 1), ts, scale_list)
            outs.append(merged[-1].float())
        return torch.cat(outs)[..., :H, :W].clamp(0, 1)

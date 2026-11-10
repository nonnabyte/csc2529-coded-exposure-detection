"""Does fp16 RIFE change the interpolated frames? PSNR(fp16, fp32) and speed."""
import sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.argo import ArgoClips      # noqa: E402
from src.interp import Interpolator  # noqa: E402

dev = torch.device("cuda")
full, half = Interpolator().to(dev), Interpolator(half=True).to(dev)
ds = ArgoClips(sys.argv[1], "test", max_stride=4)
k = (torch.arange(16, device=dev) + 0.5) / 16 - 0.5
ps = []
for i in torch.linspace(0, len(ds) - 1, 20).long().tolist():
    clip = ds[i][0].to(dev)[None]
    t = (2 + k * 4)[None]
    a, b = full(clip, t), half(clip, t)
    ps.append(float(-10 * torch.log10((a - b).pow(2).mean())))
clips = torch.rand(4, 5, 3, 600, 960, device=dev)
t = (2 + k * 4)[None].expand(4, 16).contiguous()
for name, m in (("fp32", full), ("fp16", half)):
    m(clips, t); torch.cuda.synchronize(); t0 = time.time()
    for _ in range(3):
        m(clips, t)
    torch.cuda.synchronize()
    print(name, "ms per batch of 4x16:", round((time.time() - t0) / 3 * 1000, 1))
print("PSNR(fp16 vs fp32) over 20 clips: min", round(min(ps), 2), "mean", round(sum(ps) / len(ps), 2))

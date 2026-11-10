"""CPU tests for the v2 simulator: unprocessing (Brooks), ELD sensor model."""
import math

import pytest
import torch

from src.isp import demosaic, mosaic, process, random_metadata, unprocess
from src.sensor import Sensor, tukey_lambda


def test_unprocess_process_round_trip_on_flat_colours():
    g = torch.Generator().manual_seed(0)
    md = random_metadata(6, g)
    colours = torch.rand(6, 3, generator=g) * 0.7 + 0.1             # away from black / white
    x = colours[:, :, None, None].expand(6, 3, 8, 8).contiguous()
    y = process(unprocess(x, md), md)
    assert torch.allclose(y, x, atol=2e-3)


def test_demosaic_inverts_mosaic_on_smooth_images():
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 32), torch.linspace(0, 1, 48), indexing="ij")
    img = torch.stack([0.2 + 0.5 * xx, 0.3 + 0.4 * yy, 0.6 - 0.3 * xx])[None]
    out = demosaic(mosaic(img))
    assert torch.allclose(out[..., 2:-2, 2:-2], img[..., 2:-2, 2:-2], atol=0.02)


def test_unprocess_keeps_linear_raw_in_range_and_shapes():
    md = random_metadata(2)
    raw = unprocess(torch.rand(2, 5, 3, 16, 20), md)                # sub-frame stack
    assert raw.shape == (2, 5, 4, 8, 10) and raw.min() >= 0 and raw.max() <= 1


def test_tukey_lambda_moments():
    n = (1, 200000)
    one = torch.ones(1)
    logistic = tukey_lambda(n, torch.zeros(1), 2 * one)
    assert logistic.mean().abs() < 0.05
    assert logistic.std() == pytest.approx(2 * math.pi / math.sqrt(3), rel=0.03)
    near_gauss = tukey_lambda(n, 0.14 * one, one)
    kurt = ((near_gauss - near_gauss.mean()) ** 4).mean() / near_gauss.var() ** 2
    assert kurt == pytest.approx(3.0, abs=0.15)                      # ~ Gaussian
    heavy = tukey_lambda(n, -0.14 * one, one)
    kh = ((heavy - heavy.mean()) ** 4).mean() / heavy.var() ** 2
    assert kh > 4.0                                                  # long tail


def test_sensor_auto_iso_and_clipping():
    s = Sensor()
    K = s.gain(torch.tensor([0.5, 1e6]))
    assert K[0] == pytest.approx(s.p["K_max"]) and K[1] == pytest.approx(s.p["K_min"])
    e = torch.full((1, 4, 8, 8), 3 * s.full_well)
    out = s.capture(e, torch.tensor([s.p["K_min"]]), noise="none")
    assert torch.all(out == s.white)


def test_sensor_noise_is_unbiased_with_expected_variance():
    torch.manual_seed(0)
    s = Sensor()
    K = torch.tensor([1.0])
    e = torch.full((1, 4, 256, 256), 400.0)
    D = s.capture(e, K)
    assert D.round().equal(D) and D.min() >= -s.p["black"] and D.max() <= s.white
    assert D.mean().item() == pytest.approx(400.0, rel=0.01)
    read_e = float(s.read_noise_e(K))
    # shot variance (K^2 e = 400) plus read + row noise, whose per-image scale is
    # jittered (ELD's sigma), so allow a wide band around the median
    assert 400.0 < D.var().item() < 400.0 + 4 * read_e ** 2 + 20


# -- v2 capture: unit accounting and identity checks -------------------------------
from src.capture_v2 import CameraV2, to_slots
from src.decoder import RawToneMap
from src.isp import process_rgb

M = 8


def _smooth_scene(B=2, H=32, W=48):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    img = torch.stack([0.2 + 0.4 * xx, 0.3 + 0.3 * yy, 0.5 - 0.2 * xx])
    return img[None].expand(B, 3, H, W).contiguous()


@pytest.mark.parametrize("cfg,open_slots", [({"type": "single", "length": 8}, 8),
                                             ({"type": "single", "length": 2}, 2),
                                             ({"type": "flutter", "flutter_open": 0.5}, 4)])
def test_v2_electron_accounting(cfg, open_slots):
    """Static scene: a code with k open slots collects J * k / M electrons on average."""
    md = random_metadata(2, torch.Generator().manual_seed(1))
    sub = _smooth_scene()[:, None].expand(2, 2 * M, 3, 32, 48)
    slots = to_slots(sub, md, M, saturation=False)
    cam = CameraV2(cfg, M)
    J = torch.tensor([30.0, 300.0])
    y = cam({"slots": slots, "md": md}, J, noise="none")
    assert torch.allclose(cam._ctx["expected"], J * open_slots / M, rtol=1e-4)
    assert torch.allclose(y.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-3)     # normalized input


def test_v2_noise_free_full_open_recovers_the_target():
    """No noise, static smooth scene, full-open code, demosaic as decoder:
    finish() must return process_rgb(unprocess(target)) -- the whole scale chain."""
    md = random_metadata(2, torch.Generator().manual_seed(2))
    target = _smooth_scene()
    sub = target[:, None].expand(2, 2 * M, 3, 32, 48)
    slots = to_slots(sub, md, M, saturation=False)
    cam = CameraV2({"type": "single", "length": 8}, M)
    y = cam({"slots": slots, "md": md}, torch.tensor([1000.0, 1000.0]), noise="none")
    out = cam.finish(RawToneMap()(y))
    ref = process_rgb(unprocess(target, md, mosaic_out=False), md)
    assert torch.allclose(out[..., 2:-2, 2:-2], ref[..., 2:-2, 2:-2], atol=0.02)


def test_v2_burst_readouts_and_noise_scale():
    md = random_metadata(1, torch.Generator().manual_seed(3))
    sub = _smooth_scene(1)[:, None].expand(1, 2 * M, 3, 32, 48)
    slots = to_slots(sub, md, M, saturation=False)
    cam = CameraV2({"type": "burst", "n": M}, M)
    J = torch.tensor([80.0])
    y = cam({"slots": slots, "md": md}, J, noise="none")
    assert y.shape == (1, 4 * M, 16, 24)
    assert torch.allclose(cam._ctx["expected"], J / M, rtol=1e-4)       # each readout gets 1/M


def test_v2_gradient_reaches_learned_code():
    torch.manual_seed(0)
    md = random_metadata(2)
    sub = torch.rand(2, 2 * M, 3, 32, 48)
    slots = to_slots(sub, md, M, saturation=False)
    cam = CameraV2({"type": "temporal"}, M)
    y = cam({"slots": slots, "md": md}, torch.tensor([30.0, 30.0]), noise="gaussian")
    (y * torch.randn_like(y)).sum().backward()
    assert cam.code.logits.grad is not None and cam.code.logits.grad.abs().sum() > 0


def test_v2_poisson_noise_is_unbiased_in_the_dark():
    """At J = 3 the raw mean must still match the expected level (no clipping bias)."""
    torch.manual_seed(0)
    md = random_metadata(1, torch.Generator().manual_seed(4))
    sub = _smooth_scene(1, 64, 96)[:, None].expand(1, 2 * M, 3, 64, 96)
    slots = to_slots(sub, md, M, saturation=False)
    cam = CameraV2({"type": "single", "length": 1}, M)
    ys = torch.stack([cam({"slots": slots, "md": md}, torch.tensor([3.0]), noise="poisson") for _ in range(20)])
    assert ys.mean().item() == pytest.approx(1.0, abs=0.05)


def test_raw_unet_starts_at_the_demosaicked_capture():
    from src.decoder import RawUNet
    from src.isp import demosaic
    torch.manual_seed(0)
    for n in (1, M):
        y = torch.rand(2, 4 * n, 16, 24)
        net = RawUNet(4 * n, base=8, depth=2, n_frames=n)
        base = demosaic(y.view(2, n, 4, 16, 24).mean(1))
        assert torch.allclose(net(y), base, atol=1e-6)
        net(y).sum().backward()
        assert net.net.out.weight.grad.abs().sum() > 0          # the correction still learns


def test_nfs_real_slots_match_the_training_sub_frame_times(monkeypatch):
    """scripts/nfs_real_eval: with frames whose value is their 240 fps index, each
    real slot (trapezoid) must equal the mean time of that slot's training sub-frames."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "nfs_real_eval", Path(__file__).resolve().parents[1] / "scripts" / "nfs_real_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "to_linear", lambda frames, md, alpha: frames)
    R = 2
    N = M * R
    k = (torch.arange(N, dtype=torch.float64) + 0.5) / N - 0.5
    for s in (1, 2, 4):
        n = 8 * s + 1
        frames = torch.arange(n, dtype=torch.float64).view(1, n, 1, 1, 1).expand(1, n, 3, 2, 2)
        slots = mod.real_slots(frames, None, None, M, s)[0, :, 0, 0, 0]
        times = (k * s * 8 + 4 * s).view(M, R).mean(1)            # 240 fps units from the window start
        assert torch.allclose(slots, times)


def test_real_night_round_trip_returns_the_photo():
    """scripts/real_night_eval: photo -> raw readout (mean 1) -> demosaic -> camera ISP
    gives the photo back (the isp_only capture is a fair stand-in for the jpeg)."""
    import importlib.util
    from pathlib import Path
    from src.decoder import RawToneMap
    spec = importlib.util.spec_from_file_location(
        "real_night_eval", Path(__file__).resolve().parents[1] / "scripts" / "real_night_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = random_metadata(2, torch.Generator().manual_seed(3))
    img = _smooth_scene(2, 64, 96) * 0.8 + 0.1
    cam = CameraV2({"type": "single", "length": 8}, M)
    y = mod.as_capture(cam, img, md)
    assert y.mean().item() == pytest.approx(1.0, abs=1e-4)
    out = cam.finish(RawToneMap(1)(y))
    assert (out - img).abs().mean().item() < 0.01


def test_argo_flip_mirrors_boxes_with_the_image(tmp_path):
    """A box drawn into the frame must still cover the drawn pixels after the flip."""
    import json
    from torchvision.io import write_jpeg
    from src.argo import ArgoClips
    H, W = 48, 64
    box = [10.0, 8.0, 30.0, 20.0]
    frames = []
    for fid in range(3):
        d = tmp_path / "frames" / "train" / "v0"
        d.mkdir(parents=True, exist_ok=True)
        img = torch.zeros(3, H, W, dtype=torch.uint8)
        img[:, 8:20, 10:30] = 255
        write_jpeg(img, str(d / f"{fid:04d}.jpg"), quality=100)
        frames.append({"fid": fid, "boxes": [{"box": box, "label": 3, "track": 1, "iscrowd": 0, "ignore": 0}]})
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "train.json").write_text(json.dumps({"v0": {"frames": frames}}))
    (tmp_path / "split.json").write_text(json.dumps({"train": ["v0"], "official": {"v0": "train"}}))
    ds = ArgoClips(tmp_path, "train", max_stride=2, flip=True)
    seen = set()
    for seed in range(12):
        torch.manual_seed(seed)
        clip, t = ds[0]
        x1, y1, x2, y2 = t["boxes"][0].round().long().tolist()
        inside = clip[1, 0, y1:y2, x1:x2]
        assert inside.mean() > 0.9 and clip[1, 0].sum() / 1.0 == pytest.approx(inside.sum().item(), rel=0.05)
        seen.add(x1)
    assert seen == {10, 34}                                   # both orientations occur

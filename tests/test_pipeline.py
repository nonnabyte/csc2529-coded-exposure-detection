"""Tiny CPU tests: shapes, STE gradients, noise statistics, motion, overfitting."""
import math

import pytest
import torch
import torch.nn.functional as F

from src.capture import BurstCamera, CodedCamera, add_noise, build_camera, srgb_to_linear
from src.codes import (ConditionalCode, FixedCode, LearnedCode, binarize_ste, build_code,
                       open_fraction_penalty, random_flutter, single_exposure, stagger_pattern,
                       tile_code)
from src.data import pan_subframes, sample_conditions
from src.decoder import UNet

M = 8


# -- codes ----------------------------------------------------------------------
def test_ste_forward_binary_backward_clamped():
    logits = torch.tensor([-2.0, -0.1, 0.0, 0.3, 5.0], requires_grad=True)
    out = binarize_ste(logits)
    assert out.tolist() == [0, 0, 1, 1, 1]
    (out * torch.tensor([3.0, -3.0, 0.5, 1.0, -0.2])).sum().backward()
    assert logits.grad.tolist() == pytest.approx([1.0, -1.0, 0.5, 1.0, -0.2])


@pytest.mark.parametrize("tile", [None, 4])
def test_learned_code_shapes_values_and_gradient(tile):
    code = LearnedCode(M, tile, seed=1)
    c = code(10, 13)
    assert c.shape == (M, 10, 13)
    assert set(c.unique().tolist()) <= {0.0, 1.0}
    c.sum().backward()
    assert code.logits.grad is not None and code.logits.grad.abs().sum() > 0


def test_tiling_repeats_tile():
    tile = torch.randint(0, 2, (M, 4, 4)).float()
    c = tile_code(tile, 9, 10)
    assert torch.equal(c[:, :4, :4], tile) and torch.equal(c[:, 4:8, 4:8], tile)
    assert torch.equal(c[:, 8, :4], tile[:, 0])


def test_fixed_baselines():
    assert single_exposure(M, 1).sum() == 1 and single_exposure(M, M).sum() == M
    assert torch.equal(single_exposure(8, 2), torch.tensor([0, 0, 0, 1, 1, 0, 0, 0.]))
    assert random_flutter(10, 0.6).sum() == 6
    assert torch.equal(random_flutter(16, seed=3), random_flutter(16, seed=3))
    assert build_code({"type": "long"}, M)(2, 2).sum() == M * 4
    assert not build_code({"type": "flutter"}, M).learnable


def test_open_fraction_penalty():
    assert open_fraction_penalty(torch.tensor(0.5), 0.2, 0.8) == 0
    assert open_fraction_penalty(torch.tensor(0.1), 0.2, 0.8) == pytest.approx(0.01)


# -- capture ----------------------------------------------------------------------
def test_noise_statistics():
    torch.manual_seed(0)
    rate = torch.full((200_000,), 20.0)
    for mode in ("gaussian", "poisson"):
        y = add_noise(rate, sigma_read=3.0, mode=mode)
        assert y.mean() == pytest.approx(20.0, abs=0.1)
        assert y.var() == pytest.approx(20.0 + 9.0, rel=0.03)
    assert torch.equal(add_noise(rate, 3.0, "none"), rate)


def test_gaussian_noise_is_differentiable():
    rate = torch.full((10,), 5.0, requires_grad=True)
    add_noise(rate, 2.0, "gaussian").sum().backward()
    assert rate.grad is not None and torch.isfinite(rate.grad).all()


def test_coded_capture_noiseless_matches_forward_model():
    x = torch.rand(2, M, 3, 6, 6)
    code = FixedCode(random_flutter(M, 0.5))
    cam = CodedCamera(code, M, sigma_read=0.0)
    light = torch.tensor([10.0, 3.0])
    y = cam(x, light, noise="none", normalize=False)
    c = code.code.view(M, 1, 1, 1)
    expected = light.view(2, 1, 1, 1) * (c * srgb_to_linear(x)).sum(1)
    assert torch.allclose(y, expected, atol=1e-5)
    # Normalized: static white scene -> 1 regardless of light and code.
    ones = torch.ones(2, M, 3, 4, 4)
    assert torch.allclose(cam(ones, light, noise="none"), torch.ones(2, 3, 4, 4))


def test_append_code_channels():
    cam = build_camera({"type": "pixel", "tile": 4, "append_code": True}, M, 2.0)
    y = cam(torch.rand(1, M, 3, 8, 8), torch.tensor([5.0]))
    assert y.shape == (1, 3 + M, 8, 8) == (1, cam.in_channels, 8, 8)


def test_stagger_pattern_one_window_per_pixel():
    p = stagger_pattern(16, 4, 4)
    assert p.shape == (16, 4, 4)
    assert (p.sum(0) == 4).all()                                      # every pixel open 4 slots
    first = (p.cumsum(0) == 0).sum(0)                                 # first open slot
    assert first.min() == 0 and first.max() == 12                     # starts span the frame
    assert len(first.unique()) > 8
    assert (first[0, 0] != first[0, 1]) and (first[0, 0] != first[1, 0])   # neighbours differ


def test_learned_code_inits():
    assert (LearnedCode(M, 4, init="stagger").pattern() == stagger_pattern(M, 4, 4)).all()
    fl = LearnedCode(M, None, init="flutter", init_open=0.6).pattern().flatten()
    assert fl.sum() == round(0.6 * M)
    # default random init unchanged by the refactor (same generator draws)
    g = torch.Generator().manual_seed(0)
    p = (torch.rand((M, 1, 1), generator=g) < 0.5).float()
    assert (LearnedCode(M).pattern() == p).all()


def test_conditional_code_bins_and_capture():
    code = ConditionalCode(M, None, light_bins=3, speed_bins=2, light_range=(1, 100), speed_range=(0, 32))
    light = torch.tensor([1.0, 4.0, 30.0, 100.0])
    speed = torch.tensor([0.0, 31.0, 10.0, 32.0])
    assert code.bin_index(light, speed).tolist() == [0, 1, 4, 5]
    c = code(6, 6, light, speed)
    assert c.shape == (4, M, 6, 6)
    assert torch.equal(c[2, :, 0, 0], code.pattern()[4].flatten())
    # per-sample code inside the camera: white static scene still normalizes to 1
    cam = CodedCamera(code, M, sigma_read=0.0, append_code=True)
    y = cam(torch.ones(4, M, 3, 6, 6), light, noise="none", speed=speed)
    assert torch.allclose(y[:, :3], torch.ones(4, 3, 6, 6)) and y.shape[1] == 3 + M
    # gradient reaches only the bins that were used
    cam(torch.rand(4, M, 3, 6, 6), light, speed=speed).sum().backward()
    used = code.logits.grad.flatten(1).abs().sum(1) > 0
    assert used.tolist() == [True, True, False, False, True, True]


def test_conditional_code_light_only_tiled():
    code = build_code({"type": "conditional", "tile": 4, "light_bins": 3}, M, {"light": [1, 100]})
    c = code(8, 8, torch.tensor([2.0, 50.0]))
    assert c.shape == (2, M, 8, 8) and torch.equal(c[:, :, :4, :4], c[:, :, 4:, 4:])


def test_burst_pays_read_noise_n_times():
    torch.manual_seed(0)
    n, sigma, light = 4, 3.0, 50.0
    x = torch.full((1, M, 3, 64, 64), 0.5)
    long = CodedCamera(FixedCode(torch.ones(M)), M, sigma)
    burst = BurstCamera(n, M, sigma)
    # Noise-free electrons first (signal only).
    y_long = long(x, torch.tensor([light]), noise="none", normalize=False)
    y_b = burst(x, torch.tensor([light]), noise="none", normalize=False)
    assert y_b.shape == (1, 3 * n, 64, 64)
    # Summing the burst gives the same signal as one long exposure.
    assert torch.allclose(y_b.view(1, n, 3, 64, 64).sum(1), y_long, atol=1e-3)
    gl = long(x, torch.tensor([light]), noise="poisson", normalize=False) - y_long
    gb = burst(x, torch.tensor([light]), noise="poisson", normalize=False).view(1, n, 3, 64, 64).sum(1) - y_long
    sig = light * M * 0.5 ** 2.2
    assert gl.var().item() == pytest.approx(sig + sigma ** 2, rel=0.1)
    assert gb.var().item() == pytest.approx(sig + n * sigma ** 2, rel=0.1)


# -- motion -----------------------------------------------------------------------
def test_pan_zero_speed_is_static_centre_crop():
    big = torch.rand(2, 3, 40, 48)
    z = torch.zeros(2)
    sub, target = pan_subframes(big, z, z, M, 24)
    centre = big[..., 8:32, 12:36]
    assert torch.allclose(target, centre, atol=1e-5)
    assert torch.allclose(sub, centre[:, None].expand_as(sub), atol=1e-5)


def test_pan_integer_shift():
    big = torch.rand(1, 3, 40, 40)
    M2 = 2      # slot offsets are -speed/4 and +speed/4
    sub, _ = pan_subframes(big, torch.tensor([8.0]), torch.tensor([0.0]), M2, 16)
    assert torch.allclose(sub[0, 0], big[0, :, 12:28, 10:26], atol=1e-5)
    assert torch.allclose(sub[0, 1], big[0, :, 12:28, 14:30], atol=1e-5)


def test_sample_conditions_ranges():
    light, speed, angle = sample_conditions(1000, (1, 100), (0, 32), "cpu")
    assert light.min() >= 1 and light.max() <= 100
    assert 0.3 < (light < 10).float().mean() < 0.7          # log-uniform: median ~10
    assert speed.min() >= 0 and speed.max() <= 32
    assert angle.min() >= 0 and angle.max() <= 2 * math.pi


# -- decoder ----------------------------------------------------------------------
@pytest.mark.parametrize("hw", [(32, 32), (37, 50)])
def test_unet_shape(hw):
    net = UNet(7, 3, base=8, depth=3)
    assert net(torch.rand(2, 7, *hw)).shape == (2, 3, *hw)


def test_overfit_one_batch_reconstruction():
    """Learned temporal code + U-Net on one fixed batch: L1 must drop a lot."""
    torch.manual_seed(0)
    big = torch.rand(2, 3, 48, 48)
    big = F.avg_pool2d(big, 3, 1, 1)             # some structure to learn
    sub, target = pan_subframes(big, torch.tensor([6.0, 6.0]), torch.tensor([0.0, 1.0]), M, 32)
    cam = build_camera({"type": "temporal", "seed": 0}, M, 1.0)
    net = UNet(cam.in_channels, 3, base=16, depth=2)
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": 2e-3},
                            {"params": cam.parameters(), "lr": 1e-2}])
    light = torch.tensor([200.0, 200.0])
    losses = []
    for _ in range(150):
        loss = F.l1_loss(net(cam(sub, light)), target)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.4 * losses[0], (losses[0], losses[-1])
    assert cam.code.logits.grad is not None


# -- detector (random weights, no download) ----------------------------------------
def test_detector_loss_gradient_reaches_images():
    from src.detector import FrozenDetector
    det = FrozenDetector(pretrained=False, min_size=128, max_size=128)
    img = torch.rand(2, 3, 96, 96, requires_grad=True)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 60.0]]), "labels": torch.tensor([1])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)}]
    loss, parts = det.loss(img, targets)
    assert torch.isfinite(loss) and set(parts) >= {"loss_classifier", "loss_box_reg"}
    loss.backward()
    assert img.grad is not None and img.grad.abs().sum() > 0
    assert all(p.grad is None for p in det.parameters())
    assert not det.model.training
    labels = det.pseudo_label(img.detach(), score_thr=0.0)
    assert len(labels) == 2 and labels[0]["boxes"].shape[-1] == 4


def test_split_is_balanced_disjoint_and_deterministic():
    from src.data import make_split
    seqs = [f"seq_{i}" for i in range(100)]
    s = make_split(seqs)
    assert [len(s[k]) for k in ("train", "val", "test")] == [80, 10, 10]
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == set(seqs)
    assert not set(s["val"]) & set(s["test"])
    assert make_split(list(reversed(seqs))) == s

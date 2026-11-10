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
    out = s.capture(e, torch.tensor([s.p["K_min"]]), noise=False)
    assert torch.all(out == s.white)


def test_sensor_noise_is_unbiased_with_expected_variance():
    torch.manual_seed(0)
    s = Sensor()
    K = torch.tensor([1.0])
    e = torch.full((1, 4, 256, 256), 400.0)
    D = s.capture(e, K)
    assert D.round().equal(D) and D.min() >= 0 and D.max() <= s.white
    assert D.mean().item() == pytest.approx(400.0, rel=0.01)
    read_e = float(s.read_noise_e(K))
    # shot variance (K^2 e = 400) plus read + row noise, whose per-image scale is
    # jittered (ELD's sigma), so allow a wide band around the median
    assert 400.0 < D.var().item() < 400.0 + 4 * read_e ** 2 + 20

"""Tiny CPU tests: shapes, STE gradients, noise statistics, motion, overfitting."""
import math
import shutil

import pytest
import torch
import torch.nn.functional as F

from src.capture import BurstCamera, CodedCamera, add_noise, build_camera, expose, tone_map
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
    J = torch.tensor([10.0, 3.0])
    y = cam(x, J, noise="none", normalize=False)
    c = code.code.view(M, 1, 1, 1)
    expected = (J / M).view(2, 1, 1, 1) * (c * x).sum(1)
    assert torch.allclose(y, expected, atol=1e-5)
    # Normalized: static flat scene -> 1 regardless of light and code.
    ones = torch.ones(2, M, 3, 4, 4)
    assert torch.allclose(cam(ones, J, noise="none"), torch.ones(2, 3, 4, 4))


def test_expose_sets_full_open_mean_to_J():
    """J = mean electrons per pixel of a noiseless full-open frame."""
    torch.manual_seed(0)
    sub = torch.rand(3, M, 3, 10, 12) * torch.tensor([0.05, 0.3, 1.0]).view(3, 1, 1, 1, 1)
    x, target = expose(sub, sub[:, M // 2])
    assert torch.allclose(x.mean(dim=(1, 2, 3, 4)), torch.ones(3), atol=1e-5)
    long = CodedCamera(FixedCode(torch.ones(M)), M, 0.0)
    for J in (3.0, 30.0, 3000.0):
        y = long(x, torch.full((3,), J), noise="none", normalize=False)
        assert torch.allclose(y.mean(dim=(1, 2, 3)), torch.full((3,), J), rtol=1e-5)
    # the target is tone-mapped at mid grey whatever the scene brightness
    assert torch.allclose(target, tone_map(sub[:, M // 2] / sub.mean(dim=(1, 2, 3, 4)).view(3, 1, 1, 1)))


@pytest.mark.parametrize("k", [1, 4, 8])
def test_capture_noise_mean_and_variance(k):
    """Plan step 2 check: mean J*k/M, variance J*k/M + sigma_r^2, within 2%."""
    torch.manual_seed(0)
    J, sigma = 30.0, 2.0
    cam = CodedCamera(FixedCode(single_exposure(M, k)), M, sigma)
    x = torch.ones(1, M, 3, 400, 400)
    y = cam(x, torch.tensor([J]), noise="poisson", normalize=False)
    rate = J * k / M
    assert y.mean().item() == pytest.approx(rate, rel=0.02)
    assert y.var().item() == pytest.approx(rate + sigma ** 2, rel=0.02)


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


def test_conditional_code_speed_edges_and_blur_condition():
    from src.train import code_condition
    code = build_code({"type": "conditional", "light_bins": 1, "cond_edges": [1, 5, 15]}, M, {"J": 30, "speed": [0, 8]})
    assert code.ns == 4 and code.logits.shape[0] == 4
    J = torch.full((6,), 30.0)
    blur = torch.tensor([0.0, 0.99, 1.0, 4.9, 15.0, 400.0])
    assert code.bin_index(J, blur).tolist() == [0, 0, 1, 1, 3, 3]
    assert torch.equal(code(8, 8, J, blur)[4], code(8, 8, J, blur)[5])
    stride = torch.tensor([2.0, 4.0, 4.0])
    targets = [{"speed": torch.tensor([0.0, 1.0, 10.0])}, {"speed": torch.zeros(0)}, {"speed": torch.tensor([3.0])}]
    assert code_condition({"code": {"type": "conditional"}}, stride, targets) is stride
    b = code_condition({"code": {"cond_on": "blur", "cond_q": 1.0}}, stride, targets)
    assert b.tolist() == [20.0, 0.0, 12.0]


def test_conditional_code_light_only_tiled():
    code = build_code({"type": "conditional", "tile": 4, "light_bins": 3}, M, {"J": [1, 100]})
    c = code(8, 8, torch.tensor([2.0, 50.0]))
    assert c.shape == (2, M, 8, 8) and torch.equal(c[:, :, :4, :4], c[:, :, 4:, 4:])


def test_conditional_code_speed_only_at_fixed_J():
    code = build_code({"type": "conditional", "light_bins": 1, "speed_bins": 4}, M, {"J": 30, "speed": [0, 20]})
    J = torch.full((5,), 30.0)
    assert code.bin_index(J, torch.tensor([0.0, 2.0, 5.0, 10.0, 20.0])).tolist() == [0, 0, 1, 2, 3]


def test_burst_row_noise_is_independent_per_readout():
    from src.sensor import Sensor
    torch.manual_seed(0)
    s, n = Sensor(), 8
    K = torch.full((1,), s.p["K_max"])
    D = s.capture(torch.zeros(1, 4 * n, 64, 256), K, readouts=n).view(n, 4, 64, 256)
    rows = D.mean(3)                                    # [n, 4, 64]: row noise + averaged read noise
    c = torch.corrcoef(rows.flatten(0, 1))              # [4n, 4n] between (readout, plane) row profiles
    same = c[0, 1:4].mean()                             # planes of one readout share its banding
    other = c[:4, 4:].abs().mean()                      # different readouts do not
    assert same > 0.6 and other < 0.3, (float(same), float(other))
    single = s.capture(torch.zeros(1, 4, 64, 256), K).view(4, 64, 256).mean(2)
    assert torch.corrcoef(single)[0, 1:].mean() > 0.6


def test_burst_pays_read_noise_n_times():
    torch.manual_seed(0)
    n, sigma, light = M, 3.0, 50.0                  # one readout per slot, as in the plan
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
    sig = light * 0.5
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


def test_pan_rectangular_zero_speed_is_identity():
    big = torch.rand(2, 3, 36, 64)
    z = torch.zeros(2)
    sub, target = pan_subframes(big, z, z, M, (36, 64))
    assert sub.shape == (2, M, 3, 36, 64)
    assert torch.allclose(target, big, atol=1e-5)


def test_pan_integer_shift():
    big = torch.rand(1, 3, 40, 40)
    M2 = 2      # slot offsets are -speed/4 and +speed/4
    sub, _ = pan_subframes(big, torch.tensor([8.0]), torch.tensor([0.0]), M2, 16)
    assert torch.allclose(sub[0, 0], big[0, :, 12:28, 10:26], atol=1e-5)
    assert torch.allclose(sub[0, 1], big[0, :, 12:28, 14:30], atol=1e-5)


def test_sample_conditions_ranges():
    J, _, _ = sample_conditions(5, 30, (0, 20), "cpu")
    assert torch.allclose(J, torch.full((5,), 30.0))                 # fixed light level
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
def test_weighted_detector_loss_matches_plain_loss_and_weights_objects():
    from src.detector import FrozenDetector
    from src.train import motion_weights
    det = FrozenDetector(pretrained=False, min_size=128, max_size=128)
    img = torch.rand(2, 3, 96, 96)
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 60.0], [40.0, 30.0, 90.0, 80.0]]),
                "labels": torch.tensor([1, 3]), "speed": torch.tensor([0.5, 4.0])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64), "speed": torch.zeros(0)}]

    def run(weights):
        torch.manual_seed(0)                      # same proposal sampling in every call
        return det.loss(img, targets, weights)[1]
    plain = run(None)
    ones = run([torch.ones(2), torch.ones(0)])
    for k in plain:                               # all-ones weights = torchvision's loss
        assert torch.allclose(plain[k], ones[k], rtol=1e-5, atol=1e-7), (k, plain[k], ones[k])
    heavy = run([torch.tensor([1.0, 50.0]), torch.ones(0)])
    assert not torch.allclose(heavy["loss_classifier"], plain["loss_classifier"])
    assert torch.allclose(heavy["loss_rpn_box_reg"], plain["loss_rpn_box_reg"])     # RPN terms unweighted
    assert "select_training_samples" not in vars(det.model.roi_heads)               # patch removed
    assert len(det.model.roi_heads.box_predictor._forward_hooks) == 0

    stride = torch.tensor([2.0, 2.0])
    assert motion_weights(targets, stride, {"det": 1.0}) is None
    w = motion_weights(targets, stride, {"motion_weight": 4.0, "motion_thr": 5.0})
    assert w[0].tolist() == [1.0, 5.0] and len(w[1]) == 0      # blur 1 px and 8 px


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


def test_one_stage_detectors_give_loss_gradients_and_predictions():
    from src.detector import FrozenDetector
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 50.0, 60.0]]), "labels": torch.tensor([1])},
               {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)}]
    for arch in ("retinanet_resnet50_fpn_v2", "fcos_resnet50_fpn"):
        det = FrozenDetector(arch, pretrained=False, min_size=128, max_size=128, classes=[1, 3])
        img = torch.rand(2, 3, 96, 96, requires_grad=True)
        loss, parts = det.loss(img, targets)
        assert torch.isfinite(loss) and len(parts) >= 2
        loss.backward()
        assert img.grad is not None and img.grad.abs().sum() > 0
        assert all(p.grad is None for p in det.parameters())
        assert not det.model.training
        out = det.predict(img.detach())
        assert len(out) == 2 and all(set(d) >= {"boxes", "labels", "scores"} for d in out)
        with pytest.raises(ValueError):
            det.loss(img, targets, weights=[torch.ones(1), torch.ones(0)])


def test_split_is_balanced_disjoint_and_deterministic():
    from src.data import make_split
    seqs = [f"seq_{i}" for i in range(100)]
    s = make_split(seqs)
    assert [len(s[k]) for k in ("train", "val", "test")] == [80, 10, 10]
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == set(seqs)
    assert not set(s["val"]) & set(s["test"])
    assert make_split(list(reversed(seqs))) == s


# -- BDD100K labels -----------------------------------------------------------------
def _bdd_record(name, tod, labels):
    return {"name": name, "attributes": {"timeofday": tod},
            "labels": [{"category": c, "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}}
                       for c, (x1, y1, x2, y2) in labels]}


def test_bdd_targets_map_classes_and_scale():
    from src.data import bdd_targets
    rec = _bdd_record("a.jpg", "daytime", [("car", (100, 50, 300, 250)), ("traffic sign", (0, 0, 10, 10)),
                                           ("rider", (10, 10, 30, 60)), ("pedestrian", (0, 0, 2, 2)),
                                           ("truck", (0, 0, 640, 360))])
    t = bdd_targets(rec, 0.5)
    assert t["labels"].tolist() == [3, 1, 8]            # sign dropped, tiny pedestrian dropped
    assert torch.allclose(t["boxes"][0], torch.tensor([50.0, 25.0, 150.0, 125.0]))
    empty = bdd_targets({"name": "b.jpg", "labels": None}, 0.5)
    assert empty["boxes"].shape == (0, 4)


def test_bdd_split_daytime_disjoint(tmp_path):
    import json
    from src.data import make_bdd_split
    d = tmp_path / "labels" / "det_20"
    d.mkdir(parents=True)
    tods = ["daytime", "night", "dawn/dusk"]
    for split, n in (("train", 30), ("val", 40)):
        recs = [_bdd_record(f"{split}{i}.jpg", tods[i % 3], []) for i in range(n)]
        (d / f"det_{split}.json").write_text(json.dumps(recs))
    s = make_bdd_split(tmp_path, n_val=5)
    assert len(s["train"]) == 10 and len(s["val"]) == 5 and len(s["test"]) == 14 - 5 + 0
    assert all(n.startswith("train") for n in s["train"])
    assert not set(s["val"]) & set(s["test"])
    assert make_bdd_split(tmp_path, n_val=5) == s


# -- metrics ------------------------------------------------------------------------
def _random_dets(n_img, seed):
    g = torch.Generator().manual_seed(seed)
    preds, gts = [], []
    for _ in range(n_img):
        n_g = int(torch.randint(0, 6, (), generator=g))
        xy = torch.rand(n_g, 2, generator=g) * 200
        wh = torch.rand(n_g, 2, generator=g) * 150 + 4
        gb = torch.cat([xy, xy + wh], 1)
        gl = torch.randint(1, 4, (n_g,), generator=g)
        keep = torch.rand(n_g, generator=g) < 0.7               # some detected, jittered
        pb = gb[keep] + torch.randn(int(keep.sum()), 4, generator=g) * 6
        n_fp = int(torch.randint(0, 4, (), generator=g))
        fxy = torch.rand(n_fp, 2, generator=g) * 200
        pb = torch.cat([pb, torch.cat([fxy, fxy + 30], 1)])
        pl = torch.cat([gl[keep], torch.randint(1, 4, (n_fp,), generator=g)])
        ps = torch.rand(len(pl), generator=g)
        preds.append({"boxes": pb, "scores": ps, "labels": pl})
        gts.append({"boxes": gb, "labels": gl})
    return preds, gts


def test_fast_map_matches_pycocotools():
    """Reference: pycocotools COCOeval at IoU 0.5 (torchmetrics' wrapper differs
    slightly on the size ranges, so compare with COCOeval itself)."""
    import contextlib
    import io

    import numpy as np
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from src.metrics import Matches, match_image
    preds, gts = _random_dets(60, 0)
    m = Matches([match_image(p, t, [1, 2, 3]) for p, t in zip(preds, gts)])
    anns, dets = [], []
    for i, (p, g) in enumerate(zip(preds, gts)):
        for (x1, y1, x2, y2), l in zip(g["boxes"].tolist(), g["labels"].tolist()):
            anns.append(dict(id=len(anns) + 1, image_id=i, category_id=l, iscrowd=0,
                             bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1)))
        for (x1, y1, x2, y2), l, sc in zip(p["boxes"].tolist(), p["labels"].tolist(), p["scores"].tolist()):
            dets.append(dict(image_id=i, category_id=l, bbox=[x1, y1, x2 - x1, y2 - y1], score=sc))
    coco = COCO()
    coco.dataset = dict(images=[dict(id=i) for i in range(60)], annotations=anns,
                        categories=[dict(id=c) for c in (1, 2, 3)])
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        E = COCOeval(coco, coco.loadRes(dets), "bbox")
        E.params.iouThrs = np.array([0.5])
        E.evaluate()
        E.accumulate()
    P = E.eval["precision"][0, :, :, :, 2]                 # [recall, class, area] at 100 dets
    for a, area in enumerate(("all", "small", "medium", "large")):
        ref = np.mean([P[:, k, a].mean() for k in range(3) if P[0, k, a] > -1])
        assert m.map50(area=area) == pytest.approx(ref, abs=1e-6), area


def test_bootstrap_weights_and_identity():
    import numpy as np
    from src.metrics import Matches, bootstrap_ci, bootstrap_weights, match_image
    preds, gts = _random_dets(40, 1)
    m = Matches([match_image(p, t, [1, 2, 3]) for p, t in zip(preds, gts)])
    w = bootstrap_weights(40, 200, seed=0)
    assert w.shape == (200, 40) and (w.sum(1) == 40).all()
    point, lo, hi = bootstrap_ci(m.map50, w)
    assert point == pytest.approx(m.map50()) and lo <= point <= hi
    # duplicating every image leaves AP unchanged
    assert m.map50(np.full(40, 2.0)) == pytest.approx(m.map50())


# -- theory (Tendero & Morel 2016, Theorem 1) ------------------------------------------
def test_tendero_static_scene_and_bound():
    import numpy as np
    from src.theory import best_snapshot, code_stats, gain_over_best_snapshot, mse
    # static scene: the longest exposure is best; MSE = (l1 J + s^2) / l1^2
    k, m = best_snapshot(8, 30.0, 0.0, 2.0)
    assert k == 8 and m == pytest.approx((30.0 + 4.0) / 1.0, rel=1e-3)
    assert mse(np.r_[1, 1, 0, 0, 0, 0, 0, 0], 30.0, 0.0, 2.0) == pytest.approx((0.25 * 30 + 4) / 0.25 ** 2, rel=1e-3)
    # any code gains little over the best snapshot (bound ~1.18 for a continuous snapshot)
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = rng.integers(0, 2, 8)
        if c.sum() == 0:
            continue
        for J, v, s in ((3, 5, 2), (30, 10, 0.8), (300, 20, 5)):
            assert gain_over_best_snapshot(c, J, v, s) < 1.3
    assert code_stats([1, 0, 1, 1])["transitions"] == 2


# -- follow-ups: independent object motion, no decoder, fine-tuned detector -------
def test_object_subframes_move_only_the_object():
    from src.data import object_subframes
    img = torch.full((1, 3, 64, 96), 0.2)
    img[:, :, 20:36, 30:46] = 1.0                          # bright object, box below
    boxes = [torch.tensor([[30.0, 20.0, 46.0, 36.0]])]
    v = torch.tensor([[16.0]])                             # px / frame along +x
    zero = torch.zeros(1)
    sub, tgt = object_subframes(img, boxes, v, torch.zeros(1, 1), zero, zero, M, feather=0.5)
    assert torch.allclose(tgt[:, :, 22:34, 32:44], img[:, :, 22:34, 32:44], atol=1e-4)
    xs = torch.arange(96.0) + 0.5
    for t in (0, M - 1):
        w = (sub[0, t, 0] - 0.2).clamp_min(0)              # object brightness above background
        cx = float((w.sum(0) * xs).sum() / w.sum())
        assert cx == pytest.approx(38.0 + ((t + 0.5) / M - 0.5) * 16.0, abs=0.6)
    # far from the object the static background is untouched
    assert torch.allclose(sub[0, :, :, :, :8], torch.full_like(sub[0, :, :, :, :8], 0.2), atol=1e-5)


def test_inpaint_fills_hole_from_surroundings():
    from src.data import inpaint
    img = torch.full((1, 3, 40, 40), 0.5)
    hole = torch.zeros(1, 1, 40, 40)
    hole[..., 10:30, 10:30] = 1
    out = inpaint(img * (1 - hole) + hole, hole)           # hole held garbage (1.0)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-4)


def test_no_decoder_tone_maps_the_capture():
    from src.decoder import build_decoder
    cfg = {"decoder": {"type": "none"}}
    cam = build_camera({"type": "burst", "n": M}, M, 0.0)
    dec = build_decoder(cfg, cam)
    x = torch.ones(2, M, 3, 8, 8)
    y = cam(x, torch.tensor([50.0, 50.0]), noise="none")
    assert torch.allclose(dec(y), tone_map(torch.ones(2, 3, 8, 8)))
    assert sum(p.numel() for p in dec.parameters()) == 0


def test_trainable_detector_has_gradients():
    from src.detector import FrozenDetector
    det = FrozenDetector(pretrained=False, min_size=128, max_size=128, trainable=True)
    imgs = torch.rand(1, 3, 96, 128)
    tgt = [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 60.0]]), "labels": torch.tensor([3])}]
    loss, _ = det.loss(imgs, tgt)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in det.parameters())


def test_blur_bins_split_ground_truth_by_blur_length():
    from src.metrics import BLUR_BINS, Matches, match_image
    gt = {"boxes": torch.tensor([[0., 0, 20, 20], [40, 40, 60, 60], [80, 80, 100, 100]]),
          "labels": torch.tensor([3, 3, 3]), "speed": torch.tensor([0.2, 2.0, 10.0])}
    pred = {"boxes": gt["boxes"].clone(), "scores": torch.tensor([0.9, 0.8, 0.7]), "labels": gt["labels"].clone()}
    m = match_image(pred, gt, [3], blur_scale=2.0)                 # blur = 0.4, 4, 20 px
    n = {k: m[3]["n_gt"][k] for k in BLUR_BINS}
    assert n == {"blur_static": 1, "blur_slow": 1, "blur_medium": 0, "blur_fast": 1}
    # detections matched to ground truth outside a bin are ignored there (as COCO does for area)
    assert Matches([m]).map50(area="blur_fast") == pytest.approx(1.0)
    # an unmatched, higher-scoring detection counts as a false positive in every bin
    pred2 = {"boxes": torch.cat([torch.tensor([[200., 200, 220, 220]]), pred["boxes"]]),
             "scores": torch.tensor([0.95, 0.9, 0.8, 0.7]), "labels": torch.tensor([3, 3, 3, 3])}
    m2 = Matches([match_image(pred2, gt, [3], blur_scale=2.0)])
    assert m2.map50(area="blur_fast") < 0.6 and m2.map50(area="blur_static") < 0.6


def test_blur_table_reads_eval_rows():
    from src.analyze import BLUR, blur_table
    row = {"split": "test", "capture": "temporal_det", "J": 30.0, "speed": 1.0,
           **{b: "0.5" for b in BLUR}}
    row["map50_blur_fast"] = "nan"
    L = blur_table([row], [30.0], ["temporal_det"])
    assert L[-1] == "| temporal_det | 30 | 1 | 0.500 | 0.500 | 0.500 | - |"
    assert blur_table([{**row, "split": "val"}], [30.0], ["temporal_det"]) == []


@pytest.mark.skipif(shutil.which("zstd") is None, reason="needs the zstd command")
def test_analysis_reads_zstd_compressed_eval_dumps(tmp_path):
    import subprocess
    from src.analyze import load_dump
    dump = {"matches": [{"a": torch.arange(3)}], "psnr": [1.5], "ssim": [0.5]}
    f = tmp_path / "test_v0.pt"
    torch.save(dump, f)
    plain = load_dump(f)
    subprocess.run(["zstd", "-q", "--rm", str(f)], check=True)
    assert not f.exists()
    packed = load_dump(f)
    assert packed["psnr"] == plain["psnr"] and torch.equal(packed["matches"][0]["a"], torch.arange(3))
    assert load_dump(tmp_path / "missing.pt") is None


def test_cluster_bootstrap_resamples_whole_videos():
    from src.metrics import cluster_bootstrap_weights
    groups = ["a"] * 5 + ["b"] * 3 + ["c"] * 2
    w = cluster_bootstrap_weights(groups, n_boot=200, seed=1)
    assert w.shape == (200, 10)
    for row in w:                                   # every frame of a video gets the same count
        assert len(set(row[:5])) == 1 and len(set(row[5:8])) == 1 and len(set(row[8:])) == 1
        assert row[[0, 5, 8]].sum() == 3            # 3 videos drawn per resample
    assert w.std(0).max() > 0

"""Synthetic light transport and uncropped studio calibration fixtures."""

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.framing import registration_frame, sensor_intrinsics
from gaussian_head_actor.volumetric.train.backing import PhotographicBacking, paired_loss


def test_original_coverage_identifies_opaque_hair_with_exact_dark_match():
    bg = torch.tensor([0.16, 0.17, 0.19])
    plate = torch.tensor([0.795, 0.80, 0.81])
    alpha = torch.zeros(24, 24, 1)
    alpha[:, 8] = 0.24
    alpha[:, 9] = 0.72
    alpha[:, 10:16] = 1.0
    alpha[:, 16] = 0.36
    fore = torch.tensor([0.02, 0.016, 0.034])
    target = fore * alpha + bg * (1.0 - alpha)
    photo = fore * alpha + plate * (1.0 - alpha)
    exact = paired_loss(target, alpha, target, photo, plate, bg)
    assert float(exact) < 1e-7
    # Even a perfect dark RGB rendering with offsetting foreground color
    # still has to transmit the photographed amount of background light.
    wrong = alpha.clone()
    wrong[:, 8] = 0.91
    wrong[:, 16] = 0.1
    wrong.requires_grad_()
    bad = paired_loss(target, wrong, target, photo, plate, bg)
    assert float(bad.detach()) > 0.01
    bad.backward()
    assert torch.all(wrong.grad[:, 8] > 0)
    assert torch.all(wrong.grad[:, 16] < 0)
    assert torch.all(wrong.grad[:, 12] == 0)


def test_opaque_interior_holes_cannot_hide_in_color_or_outside_edge_weight():
    bg = torch.tensor([0.14, 0.15, 0.18])
    plate = torch.tensor([0.8, 0.8, 0.8])
    target = torch.full((24, 24, 3), 0.16)
    alpha = torch.ones(24, 24, 1)
    assert paired_loss(target, alpha, target, target, plate, bg).abs() < 1e-7
    alpha[6:18, 6:18] = 0.4
    alpha.requires_grad_()
    rendered = target.clone().requires_grad_()
    bad = paired_loss(rendered, alpha, target, target, plate, bg)
    assert bad.detach() > 0.05
    bad.backward()
    assert torch.all(alpha.grad[6:18, 6:18] < 0)
    assert torch.all(rendered.grad[6:18, 6:18] > 0)
    assert torch.all(alpha.grad[:4] == 0)


def test_pair_uses_only_train_views_and_rejects_a_missing_background():
    src = np.full((3, 25, 25, 3), 193, "u1")
    src[1] = 0
    pair = PhotographicBacking(src, src.shape, [2, 0], "cpu")
    assert pair.indices == {2: 0, 0: 1}
    torch.testing.assert_close(pair.colors, torch.full((2, 3), 193 / 255.0))
    with pytest.raises(ValueError, match="neutral studio"):
        PhotographicBacking(src, src.shape, [1, 2], "cpu")
    with pytest.raises(ValueError, match="original RGB"):
        PhotographicBacking(src, (3, 20, 25, 3), [1], "cpu")


def test_retains_all_four_sides_and_lifts_pinhole_without_stretch():
    portrait = np.full((960, 720, 3), 209, "u1")
    for y in (0, 956):
        for x in (0, 716):
            portrait[y:y + 4, x:x + 4, :] = [90, 51, 17]
    proxy = registration_frame(portrait)
    assert proxy.shape == (720, 720, 3)
    assert np.all(proxy[:, :90] == 209) and np.all(proxy[:, 630:] == 209)
    np.testing.assert_array_equal(proxy[[0, 0, -1, -1], [90, 629, 90, 629]], [[90, 51, 17]] * 4)
    assert registration_frame(proxy) is proxy
    K = np.array([[1950.0, 0, 360], [0, 1950, 360], [0, 0, 1]])
    native = sensor_intrinsics(K, portrait.shape[:2])
    np.testing.assert_allclose(native, [[2600, 0, 360], [0, 2600, 480], [0, 0, 1]])
    np.testing.assert_array_equal(sensor_intrinsics(K, proxy.shape[:2]), K)
    with pytest.raises(ValueError):
        registration_frame(portrait[:, :540])

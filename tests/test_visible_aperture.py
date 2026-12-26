"""Conservative scleral support, split guards and differentiable visibility checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.eye_motion import white_visibility_loss
from gaussian_head_actor.raw.ocular import aperture
from gaussian_head_actor.raw.visible_aperture import visibility_gains


def exposure():
    image = np.full((720, 720, 3), [183, 112, 93], dtype=np.uint8)
    y, x = np.mgrid[:720, :720]
    hints = np.zeros((1, 478, 2), dtype=np.float32)
    up = ((33, 246, 161, 160, 159, 158, 157, 173, 133), (362, 398, 384, 385, 386, 387, 388, 466, 263))
    low = ((33, 7, 163, 144, 145, 153, 154, 155, 133), (362, 382, 381, 380, 374, 373, 390, 249, 263))
    tracks = np.empty((1, 2, 2, 9, 2))
    for side, mid in enumerate((210, 470)):
        image[203:238, mid - 45 : mid + 46] = [164, 160, 157]
        image[(x - mid) ** 2 + (y - 220) ** 2 < 14**2] = [31, 24, 21]
        xx = np.linspace(mid - 50, mid + 50, 9)
        hints[0, up[side]] = np.stack([xx, np.full(9, 203)], 1)
        hints[0, low[side]] = np.stack([xx, np.full(9, 237)], 1)
        hints[0, 468 + 5 * side] = [mid, 220]
        # Contour tracking missed eight rows of visible sclera.
        tracks[0, side, 0] = np.stack([xx, np.full(9, 211)], 1)
        tracks[0, side, 1] = np.stack([xx, np.full(9, 237)], 1)
    obs = dict(
        eye_closed=np.zeros((1, 2), bool),
        eye_span=np.full((1, 2), 100.0),
        eye_gap=np.full((1, 2), 26.0),
        eye_conf=np.ones((1, 2)),
        iris_conf=np.ones((1, 2)),
        eye_xy=tracks,
        iris_xy=np.array([[[210.0, 220.0], [470.0, 220.0]]]),
        glint_conf=np.ones((1, 2)),
        glint_xy=np.array([[[180.0, 218.0], [500.0, 218.0]]]),
    )
    return SimpleNamespace(
        size=1, check=[False], kind=[0], wpi=np.eye(4)[None], hints=hints, observed=obs, image=lambda i: image
    )


def support(seq):
    xy, channels = aperture(seq, 0)
    return visibility_gains(seq, 0, xy, channels[:, 0])


def test_sclera_adds_only_missing_evidence_away_from_glints_and_pigment():
    seq = exposure()
    measured, channels = aperture(seq, 0)
    saved = channels.copy()
    xy, gain = visibility_gains(seq, 0, measured, channels[:, 0])
    np.testing.assert_array_equal(channels, saved)
    assert len(gain) and np.all(gain > 0) and len(np.unique(xy, axis=0)) == len(xy)
    for side, mask in enumerate((xy[:, 0] < 340, xy[:, 0] > 340)):
        assert np.any(mask & (xy[:, 1] < 211))
        for key, radius in (("iris_xy", 20), ("glint_xy", 10.6)):
            distance = np.linalg.norm(xy[mask] - seq.observed[key][0, side], axis=1)
            assert np.min(distance) > radius
    original = np.zeros((720, 720))
    original[measured[:, 1], measured[:, 0]] = channels[:, 0]
    assert np.max(original[xy[:, 1], xy[:, 0]] + gain) <= 1
    all_xy = np.unique(np.vstack((xy, measured)), axis=0)
    assert not len(visibility_gains(seq, 0, all_xy, np.ones(len(all_xy)))[1])


def test_sclera_rejects_reserved_orbit_and_closure_before_any_read():
    seq = exposure()
    seq.image = lambda i: pytest.fail("a protected image was requested")
    empty = np.empty((0, 2), int), np.empty(0)
    for index in (-1, 1):
        with pytest.raises(ValueError):
            visibility_gains(seq, index, *empty)
    seq.check[0] = True
    with pytest.raises(ValueError):
        visibility_gains(seq, 0, *empty)
    seq.check[0] = False
    seq.kind[0] = 1
    assert not len(visibility_gains(seq, 0, *empty)[1])
    seq.kind[0] = 0
    seq.observed["eye_closed"][:] = True
    assert not len(visibility_gains(seq, 0, *empty)[1])


@pytest.mark.parametrize("side", [0, 1])
def test_one_eye_never_opens_the_other_even_in_a_turn(side):
    seq = exposure()
    angle = np.deg2rad((-1) ** side * 39)
    c, s = np.cos(angle), np.sin(angle)
    seq.wpi[0, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    seq.observed["eye_closed"][0, side] = True
    xy, _ = support(seq)
    assert len(xy) and np.all((xy[:, 0] > 340) == (side == 0))
    seq.observed["eye_closed"][0, side] = False
    seq.hints[0, 468 + side * 5] += 18
    np.testing.assert_array_equal(support(seq)[0], xy)
    seq.observed["glint_xy"][0, 1 - side] = np.nan
    assert not len(support(seq)[0])


@pytest.mark.parametrize("failure", ["profile", "invalid", "narrow", "no-pupil", "skin", "seam", "bad-contour"])
def test_unsupported_geometry_or_appearance_has_no_effect(failure):
    seq = exposure()
    if failure == "profile":
        seq.wpi[0, 2, 2] = 0.58
    if failure == "invalid":
        seq.wpi[0, 2, 2] = np.nan
    if failure == "narrow":
        seq.observed["eye_gap"][:] = 20
    if failure == "no-pupil":
        seq.image(0)[:] = [172, 171, 170]
    if failure == "skin":
        seq.image(0)[:] = [192, 140, 128]
    if failure == "seam":
        seq.image(0)[:] = [192, 140, 128]
        seq.image(0)[218:222] = [32, 21, 19]
        seq.image(0)[222:224] = [168, 162, 159]
    if failure == "bad-contour":
        seq.observed["eye_xy"][:, :, 0, 4, 0] -= 32
    assert not len(support(seq)[0])


def test_only_underexposed_nonreflective_coverage_has_a_gradient():
    error = torch.full((1, 6, 3), -0.12)
    error[0, 1:3] = torch.tensor([0.07, -0.012])[:, None]
    rays = torch.zeros(1, 6, 4)
    rays[..., 3] = 0.5
    rays[0, 3, :3] = 0.09
    rays[0, 4, 3] = 0.99
    coords = torch.tensor([[0, 1, 2, 3, 4], [0, 0, 0, 0, 0]])
    weights = torch.ones(5)
    loss = white_visibility_loss(error.requires_grad_(), rays.requires_grad_(), coords, weights)
    loss.backward()
    assert loss.item() > 0 and error.grad is None
    assert torch.count_nonzero(rays.grad) == 1 and rays.grad[0, 0, 3] < 0
    assert white_visibility_loss(error, rays, coords[:, :0], weights[:0]).item() == 0
    assert white_visibility_loss(error, rays, coords[:, 1:], weights[1:]).item() == 0

# SPDX-License-Identifier: MIT
"""Synthetic whole-sensor and articulated Gaussian tests, independent of the character."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.mandible.__main__ import radiance
from gaussian_head_actor.raw.mandible.observations import boundary, plan, training
from gaussian_head_actor.raw.mandible.surface import crossing, fit_motion, match, solve
from gaussian_head_actor.volumetric.context import file_sha256
from gaussian_head_actor.volumetric.mandible import (
    Mandible,
    basis,
    differential,
    radiance_basis,
)


def arrays():
    center = np.float32([[-7., 102., -70.], [0., 106., -75.], [8., 111., -66.]])
    placements = np.float32([[0, 0, 0], [0, -2, 2], [1, -1, 3], [0, 20, 12]])
    anchors = center + placements[:, None, :]
    goals = np.zeros((4, 5), np.float32)
    goals[:, 0] = [-3., 0., -1., -.5]
    return dict(ids=np.array([1, 2, 3]), probe=np.arange(3), neutral=center,
                coef=np.zeros((3, 13, 3), np.float32), **fit_motion(anchors, goals))


def test_under_chin_is_exterior_evidence():
    rgb = np.full((160, 160, 3), 215, np.uint8)
    rgb[20:101, 30:125] = [176, 118, 98]
    rgb[100, 30:125] = [195, 166, 156]
    rgb[40:48, 50:60] = 215
    alpha, valid = boundary(rgb)
    assert alpha[44, 52] == 1 and valid[100, 75]
    assert .48 < alpha[100, 75] < .54
    assert alpha[111, 75] == 0
    with pytest.raises(ValueError):
        boundary(np.zeros_like(rgb))
    with pytest.raises(ValueError):
        boundary(np.full_like(rgb, 220))


def test_screen_normal_recovers_signed_offset_without_accepting_unobserved_rays():
    h, w = 90, 104
    alpha = np.zeros((h, w), np.uint8)
    alpha[:70] = 255
    raw = np.zeros((h, w, 7), np.uint8)
    raw[:64, :, 5] = 255
    raw[:, 10:-10, 6] = 255
    uv = np.stack([np.arange(w), np.full(w, 69)], 1)
    xyz = np.tile([4., 111., -71.], (w, 1))
    W = np.eye(4)
    W[2, 3] = 1071.
    rows = match(alpha, uv, xyz, xyz, raw, W, np.diag([2000., 2000., 1.]))
    assert len(rows) == w-20
    np.testing.assert_allclose(rows[:, 3], 2.)
    np.testing.assert_allclose(rows[:, 4], -6.)
    rows[::14, 4] = 11.9
    u, receipt = solve(rows, np.zeros(5))
    assert abs(u[0]+3.) < .15 and receipt["after_linear_px"] < .3
    with pytest.raises(ValueError):
        solve(rows[:16], np.zeros(5))


def test_multiple_edge_crossings_prefer_nearest_falling_edge():
    lines = np.float32([[1., 0., 1., .8, .2, 0.], [0., 0., 0., 1., 1., 1.]])
    t = crossing(lines, np.arange(-3., 3.))
    assert abs(t[0] - .5) < 1e-5 and np.isnan(t[1])


def test_only_registered_training_frames(tmp_path):
    shot = SimpleNamespace(row=np.array([0, 1, -1, 2, 3, -1, 4]),
                           check=np.array([False, True, False, True, False, False, False]))
    np.testing.assert_array_equal(training(shot, 2), [0, 6])
    with pytest.raises(ValueError):
        training(shot, 0)
    (tmp_path / "fake").mkdir()
    for row, reserved in [(0, True), (-1, False)]:
        np.savez(tmp_path / "fake/plan.npz", row=[row], check=[reserved])
        with pytest.raises(ValueError):
            plan(tmp_path, "fake")


def test_opening_does_not_cancel_upward_smile_or_respond_to_unrelated_motion():
    m = Mandible(arrays(), "cpu")
    v = m.anchors[0].clone()
    opening = torch.stack([m.estimate(q) for q in m.anchors])
    torch.testing.assert_close(opening[:, 0], torch.tensor([-3., 0., -1., -.5]), atol=.09, rtol=0)
    before = m.estimate(v)
    # A smile that moves up and away from both local scan anchors.
    up = m.estimate(v + torch.tensor([0., -1.5, -2.]))
    assert (up[0]-before[0]-1.5).item() < -1.4
    torch.testing.assert_close(m.estimate(torch.cat([v, v + 17.])), before, atol=0., rtol=0.)
    with pytest.raises(ValueError):
        fit_motion(np.zeros((4, 10, 3)), np.zeros((4, 5)))


def test_first_order_displacement_has_matching_covariance_and_stable_layout():
    data = arrays()
    m = Mandible(data, "cpu")
    x = torch.cat([torch.zeros((1, 3)), m.neutral])
    cov = torch.diag(torch.tensor([.25, .10, 1.8])).repeat(4, 1, 1)
    c = torch.full_like(x, .45)
    o = torch.ones(len(x))
    original = x.clone()
    moved, U, opa, rgb = m.apply((x, cov, o, c), m.anchors[0], torch.eye(4))
    assert opa is o and torch.equal(rgb, c) and torch.equal(x, original)
    assert torch.equal(x[0], moved[0]) and torch.equal(cov[0], U[0])
    assert (moved[1:, 1] < x[1:, 1]).all() and torch.linalg.eigvalsh(U).min() > 0
    z = m.estimate(m.anchors[0]).numpy()
    p = data["neutral"].astype(float)

    def warp(q):
        return q + (basis(q) @ z)[:, None]*np.array([0., 1., 0.])

    J = np.stack([(warp(p+dv) - warp(p-dv))/.0002 for dv in .0001*np.eye(3)], 2)
    np.testing.assert_allclose(U[1:], J @ cov[1:].numpy() @ J.swapaxes(1, 2), atol=1.e-6)
    np.testing.assert_allclose(differential(p) @ z, J[:, 1] - [0., 1., 0.], atol=1.e-6)
    np.testing.assert_equal(basis(np.array([[0., 54., -71.], [4., 114., -10.]])), 0.)


def test_fitted_radiance_is_local_and_regularized():
    d = arrays()
    gram = torch.zeros((3, 13, 13))
    grad = torch.zeros((3, 13, 3))
    phi = radiance_basis(torch.eye(4), torch.zeros(5), torch.full((3, 3), .4))
    gram[:2] = (phi[:, :, None] * phi[:, None, :])[:2]
    grad[:2, :, 0] = .075 * phi[:2]
    d["coef"] = radiance(d["neutral"], gram, grad)
    m = Mandible(d, "cpu")
    x = torch.cat([torch.zeros((1, 3)), m.neutral])
    c = torch.full_like(x, .4)
    state = x, torch.eye(3).repeat(4, 1, 1), torch.ones(len(x)), c
    out = m.apply(state, m.anchors[-1], torch.eye(4))[-1]
    assert torch.equal(out[0], c[0]) and torch.equal(out[:, 1:], c[:, 1:])
    assert (.4 < out[1:3, 0]).all() and (out[1:3, 0] < .5).all()


def test_archive_rejects_swapped_actor_layout_and_bad_shapes(tmp_path):
    checkpoint = tmp_path / "response.test"
    checkpoint.write_bytes(b"synthetic")
    rest = tmp_path / "rest.test"
    rest.write_bytes(b"test")
    d = arrays()
    A = SimpleNamespace(x=torch.cat([torch.zeros((1, 3)), torch.from_numpy(d["neutral"])]),
                        part=torch.tensor([0, 0, 1, 0]), r=SimpleNamespace(V_rest=torch.zeros((3, 3))))
    target = tmp_path / "archive.npz"

    def load(**changes):
        data = dict(d, version=1, checkpoint=file_sha256(checkpoint), rest=file_sha256(rest))
        data.update(changes)
        np.savez(target, **data)
        return Mandible.load(A, target, checkpoint, rest)

    assert len(load().ids) == 3
    for bad in ({"checkpoint": "wrong"}, {"rest": "wrong"}, {"ids": np.array([1, 2, 2])},
                {"probe": np.array([0, 1, 3])}, {"neutral": d["neutral"][::-1]}, {"invvar": np.float32(1)},
                {"opening": d["opening"][:, :2]}, {"coef": d["coef"] + np.inf}):
        with pytest.raises(ValueError):
            load(**bad)
    A.part[2] = 9
    with pytest.raises(ValueError):
        load()

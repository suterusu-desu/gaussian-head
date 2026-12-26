# SPDX-License-Identifier: MIT
"""Analytical cameras and small synthetic Gaussian volumes only."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.interpolate import RectBivariateSpline

from gaussian_head_actor.raw.mandible.envelope import (
    compression,
    depth_constraint,
    intersection,
    layout,
    surface,
)
from gaussian_head_actor.raw.mandible.profile import neighbourhood, orbit, signal, solve
from gaussian_head_actor.volumetric.anterior import Anterior, elevation, features, incidence


def camera():
    W = np.float32([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 200], [0, 0, 0, 1]])
    K = np.float32([[400, 0, 50.5], [0, 400, 50.5], [0, 0, 1]])
    return W, K


def test_cones_reject_outliers_and_frontal_cameras():
    W, K = camera()
    X = np.float32([[0., 0., -3.], [0., 0., 3.], [0., 1., -.75]])
    mask = np.indices((100, 100))[1] < 52
    d = depth_constraint(X, mask, W, K)
    np.testing.assert_allclose(d, [2.25, -3.75, 0.], atol=.03)
    wrong = np.roll(mask, -4, axis=1)
    repeated = [(wrong, W, K)]*3 + [(mask, W, K)]*5
    np.testing.assert_allclose(intersection(X, repeated), d)
    assert np.isneginf(intersection(X, repeated[:3])).all()
    frontal = W.copy()
    frontal[:3, :3] = np.eye(3)
    assert np.isneginf(depth_constraint(X, mask, frontal, K)).all()
    with pytest.raises(ValueError):
        depth_constraint(X, ~np.zeros_like(mask), W, K)
    with pytest.raises(ValueError):
        depth_constraint(X-1000., mask, W, K)


def test_orbit_requires_static_controls_registered_views_and_two_sides(tmp_path):
    folder = tmp_path / "horizontal"
    folder.mkdir()
    W = np.repeat(camera()[0][None], 8, 0)
    W[4:, :, (0, 2)] *= -1
    rows = np.arange(8)
    flat = np.zeros((8, 3))
    args = {"row": rows, "check": rows < 0, "W": W, "e": flat, "g": flat, "torso": flat}
    np.savez(folder / "plan.npz", **args)
    np.testing.assert_array_equal(orbit(tmp_path)["row"], rows)
    for change in ({"e": rows[:, None]}, {"row": rows*0}, {"check": rows == 3}, {"W": np.abs(W)}):
        np.savez(folder / "plan.npz", **(args | change))
        with pytest.raises(ValueError):
            orbit(tmp_path)


def plane():
    y, x = np.arange(10., 105.), np.arange(-28., 38.)
    return RectBivariateSpline(y, x, np.full((len(y), len(x)), -98.))


def test_surface_and_contact_order_through_contraction():
    a, b = np.mgrid[-8:8, 65:80]
    X = np.stack((a, b, -100. + a / 20.), -1).reshape(-1, 3)
    surface_fit = surface(X, -98.-X[:, 2])
    assert abs(surface_fit.ev(70., 0.) + 98.) < 1e-5
    with pytest.raises(ValueError):
        surface(X, np.full(len(X), -np.inf))
    z = np.linspace(-104., -87., 110)
    points = np.stack((z*0.+4., z*0.+75., z), 1)
    moved = z + compression(plane(), points)
    assert (np.diff(moved) >= .219*np.diff(z)).all()
    assert moved[0]-z[0] > 4. and abs(moved[-1]-z[-1]) < .001


def actor():
    # Adjacent skin, lip and lining share a location. Site 31 is behind them.
    points = np.full((32, 3), [4., 75., -101.], dtype=np.float32)
    points[29] = [4., 30., -105.]
    points[30:, 2] = -60.
    part = np.arange(32)%3
    part = np.array([0, 5, 8])[part]
    part[29] = 0
    A = SimpleNamespace(x=torch.tensor(points), part=torch.tensor(part))
    return layout(points, points, part, plane()), A


def test_common_map_and_support_are_smooth_and_direction_independent():
    data, A = actor()
    data["coeff"][:, 1] = .11
    m = Anterior(data, A)
    state = A.x, torch.eye(3).repeat(32, 1, 1), torch.ones(32), torch.full((32, 3), .5)
    x, C, alpha, rgb = m.apply(state, torch.tensor(camera()[0]))
    torch.testing.assert_close(x[1:3], x[:1].expand(2, -1))
    torch.testing.assert_close(C[1:3], C[:1].expand(2, -1, -1))
    assert torch.linalg.det(C).min() > 0 and C[1, 2, 2] < .1
    assert torch.equal(alpha, state[2]) and torch.equal(x[30:], A.x[30:])
    front = m.apply(state, torch.eye(4))
    assert torch.equal(front[0], x) and torch.equal(front[1], C)
    assert not torch.equal(rgb, front[3])
    moving = A.x.clone()
    moving[m.lip, 1] += 4.
    release = m.apply((moving, *state[1:]), torch.tensor(camera()[0]))
    torch.testing.assert_close(release[0][:29], moving[:29])
    torch.testing.assert_close(release[0][29], x[29])
    assert torch.equal(release[1][:29], state[1][:29])
    # The deformation cannot be activated by camera or frame number.
    assert features(torch.eye(4), state[3]).shape == (32, 11)


@pytest.mark.parametrize("key", ["ids", "grad", "coeff", "rest", "origin"])
def test_fail_closed_for_inverted_unknown_or_nonfinite_layouts(key):
    data, A = actor()
    if key == "ids":
        data[key][0] = -1
    elif key == "grad":
        data[key][0, 2] = -1.
    elif key == "rest":
        data[key][0] += 2.
    else:
        data[key].flat[0] = np.nan
    with pytest.raises(ValueError):
        Anterior(data, A)


def test_no_photometric_support_in_empty_space_or_correct_images():
    raw = torch.full((10, 8, 7), .5)
    a = torch.ones((10, 8, 1))
    old = torch.full((10, 8, 3), .5)
    raw[:, :, 3] = 0
    assert signal(raw, a*0., old, old+.2).count_nonzero() == 0
    s = signal(raw, a, old, old)
    assert s[:, :, 1:].count_nonzero() == 0 and s[:, :, 0].min() > 0
    assert signal(raw, a, old, old+.2)[:, :, 1:].max() < 0
    nb, w = neighbourhood(np.arange(36).reshape(-1, 3)/16.)
    H = torch.zeros(12, 11, 11)
    rhs = torch.zeros(12, 11, 3)
    fit = solve(H, rhs, torch.as_tensor(nb), torch.as_tensor(w))
    assert fit.count_nonzero() == 0
    H[:, 0, 0] = 1.
    rhs[0, 0] = .25
    fit = solve(H, rhs, torch.as_tensor(nb), torch.as_tensor(w))
    assert .25 > fit[0, 0, 0] > fit[1, 0, 0] > 0 and fit[:, 1:].count_nonzero() == 0


def test_deep_tissue_cannot_snap_back_during_release():
    data, A = actor()
    n = len(data["ids"])
    data.update(neutral=data["rest"].copy(), cross=np.zeros((n, 14, 3), np.float32))
    m = Anterior(data, A)
    color = torch.full_like(A.x, .5)
    W = torch.eye(4)
    C = torch.eye(3).repeat(len(A.x), 1, 1)
    p = torch.ones(len(A.x))
    path = []
    for amount in torch.linspace(0., 14., 141):
        x = A.x.clone()
        x[:29, 1] += amount
        y, support, _, _ = m.apply((x, C, p, color), W)
        path.append(y[0, 2])
        assert torch.linalg.det(support).min() > 0.
        torch.testing.assert_close(y[1:3], y[:1].expand(2, -1))
    travel = torch.stack(path)
    assert travel[0]-travel[-1] > 2. and torch.diff(travel).abs().max() < .065
    assert torch.diff(travel).max() <= 0.
    weight, motion = m.confidence(A.x)
    assert not incidence(W, color[m.ids], weight, motion).any()
    W[2, 1] = .8
    assert elevation(W, color).abs().max() > .5
    with pytest.raises(ValueError):
        Anterior({**data, "cross": data["cross"][:, :8]}, A)

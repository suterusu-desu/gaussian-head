# SPDX-License-Identifier: MIT
"""Synthetic covariance, optical transport, camera and confidence fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.mandible.polar import (
    cast,
    grid,
    hull,
    layout,
    observations,
    signed_distance,
)
from gaussian_head_actor.raw.mandible.throat import composite, silhouette_loss, solve, tissue
from gaussian_head_actor.volumetric.throat import Throat, along_normal, features, transport


def test_normal_scaling_preserves_conditional_tangents_and_stays_positive():
    generator = torch.Generator().manual_seed(91)
    n = torch.nn.functional.normalize(torch.randn((48, 3), generator=generator), dim=1)
    L = torch.randn((48, 3, 3), generator=generator)
    old = L @ L.mT + .03*torch.eye(3)
    step = torch.linspace(-2., 1., len(n))
    new = along_normal(old, n, step)

    def split(q):
        m = q @ n[:, :, None]
        r = n[:, None] @ m
        return r[:, 0, 0], q - (m @ m.mT)/r

    a, x = split(old)
    b, y = split(new)
    torch.testing.assert_close(b, a*torch.exp(2.*step.clamp(-1.62, .55)), atol=1.e-5, rtol=1.e-5)
    torch.testing.assert_close(x, y, atol=2.e-5, rtol=2.e-5)
    torch.testing.assert_close(new, new.mT)
    assert torch.linalg.eigvalsh(new).min() > 0.


def test_neck_normals_from_several_independent_silhouettes():
    center, d = grid()
    shape = len(center), d.shape[1]
    radii = np.full((5, *shape), 41., np.float32)
    radii[2] = 22.
    radii[0] = np.inf
    r, weight = hull(radii)
    points = np.float32([[4., 126., -37.], [4., 117., -40.], [43., 141., 4.]])
    gap, normal, known = signed_distance(points, r, weight)
    np.testing.assert_allclose(gap, [0., 3., -2.], atol=.01)
    np.testing.assert_allclose(normal[:2], [[0., 0., -1.]]*2, atol=.001)
    assert normal[2, 0] > .99 and known.min() > .99
    with pytest.raises(ValueError):
        hull(radii[:3])
    with pytest.raises(ValueError):
        hull(np.full_like(radii, np.inf))


def test_skin_boundary_requires_a_witness_inside_the_sensor():
    W = np.float32([[0, 0, 1, 0], [0, 1, 0, -130], [-1, 0, 0, 204], [0, 0, 0, 1]])
    K = np.float32([[200., 0., 100.5], [0., 200., 70.5], [0., 0., 1.]])
    rgb = np.zeros((140, 200, 7), dtype=np.uint8)
    rgb[:, 63:, 5] = 255
    assert np.isinf(cast(rgb, W, K)).all()
    rgb[:, 60:70, 6] = 255
    r = cast(rgb, W, K)
    assert abs(r[40, 90]-41.5) < .05
    idx, goal, weights = observations(np.float32([[4., 130., -37.]]), np.ones(1), rgb, W, K)
    assert len(idx) and weights.min() > 0 and goal.min() == 0 and goal.max() == 1
    assert np.all((idx % 200 >= 60) & (idx % 200 < 70))
    W[2, 3] = 0.
    with pytest.raises(ValueError):
        cast(rgb, W, K)


def anchors():
    # A centered ray at the submental fold, a mobile throat and two non-skin controls.
    y = np.arange(108., 154., dtype=np.float32)
    x = np.column_stack((y*0.+4., y, y*0.-37.))
    part = np.arange(len(x)) % 2
    part[23:25] = 4
    C = np.repeat(np.eye(3)[None], len(x), axis=0).astype(np.float32)
    r = np.full((145, 181), 41., np.float32)
    data = layout(x, C, part, x, r, np.ones_like(r))
    n = len(data["ids"])
    assert n and min(data["ids"]) >= 4 and not set(data["ids"]).intersection([23, 24])
    data.update(delta=np.zeros((n, 9), np.float32), light=np.zeros((n, 11, 3), np.float32),
                cross=np.zeros((n, 8, 3), np.float32))
    A = SimpleNamespace(x=torch.as_tensor(x), part=torch.as_tensor(part))
    state = A.x, torch.tensor(C), torch.full((len(x),), .5), torch.full_like(A.x, .4)
    return data, A, state


def test_primary_surface_preserves_occlusion_order_and_has_no_camera_motion():
    data, A, state = anchors()
    W = torch.eye(4)
    W[2, 3] = 1500.
    m = Throat(data, A)
    for a, b in zip(m.apply(state, W), state):
        torch.testing.assert_close(a, b)
    m.delta[:, 0] = .8
    m.delta[:, 3] = 1.
    m.delta[:, 7] = .5
    m.light[:, 1] = .08
    m.cross[:, 1] = .2
    side = W.clone()
    side[:3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    a = m.apply(state, W)
    b = m.apply(state, side)
    assert torch.equal(a[0], b[0]) and not torch.equal(a[0], A.x)
    assert (b[2] > a[2]).any() and not torch.equal(a[3], b[3])
    for q, r in zip(state, b):
        assert torch.equal(q[:4], r[:4]) and torch.equal(q[23:25], r[23:25])
    assert features(W, a[3]).shape == (len(A.x), 11)


def test_optical_depth_loss_gradient_and_diagonal_solve():
    data, A, (x, C, o, _) = anchors()
    m = Throat(data, A)
    i = m.ids
    q = m.delta.requires_grad_()
    W = torch.eye(4)
    W[2, 3] = 1300.
    layer = transport(x[i], C[i], o[i], W, m.normal, m.weight, q)[2]
    fixed = torch.linspace(0., 1., len(i))
    a = composite(fixed, layer)
    torch.testing.assert_close(1.-a, (1.-fixed)*(1.-layer))
    cost = silhouette_loss(a, torch.zeros_like(a), a.detach(), torch.ones_like(a))
    grad, = torch.autograd.grad(cost, q)
    assert grad[1:-1, 2].min() > 0 and grad[-1].abs().sum() == 0
    raw = torch.full((3, 3, 7), .55)
    raw[:, :, 3] = 0.
    raw[:, :, 2] = .25
    img = raw[:, :, :3]
    assert not tissue(raw, raw[:, :, :1]*0., img, img-.2).any()
    value = tissue(raw, torch.ones(3, 3, 1), img, img-.2)
    assert value[:, :, 1:].min() > 0
    for n in (11, 8):
        out = solve(torch.zeros(6, n, n), torch.zeros(6, n, 3), torch.arange(6)[:, None],
                    torch.ones(6, 1), n == 8)
        assert out.count_nonzero() == 0


@pytest.mark.parametrize("key", ["normal", "rest", "ids", "delta", "weight", "light", "cross"])
def test_corrupt_throat_fit_is_rejected(key):
    data, A, _ = anchors()
    if key == "ids":
        data[key][0] = -1
    elif key == "normal":
        data[key][:] = 0.
    elif key == "weight":
        data[key][0] = -.01
    else:
        data[key].flat[0] = np.nan
    with pytest.raises(ValueError):
        Throat(data, A)

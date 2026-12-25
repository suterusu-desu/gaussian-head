# SPDX-License-Identifier: MIT
import numpy as np
import pytest
from scipy.sparse import eye

from gaussian_head.mesh import normal_field as nf
from gaussian_head.mesh.surface import unit


def sphere_patch(count=700, radius=20.0, seed=4):
    r = np.random.default_rng(seed)
    d = r.normal(size=(4 * count, 3))
    d = unit(d[d[:, 2] > 0.4 * np.linalg.norm(d, axis=1)])[:count]
    return radius * d, d


def test_simplex_and_tensor_projection():
    p = nf.project_simplex(
        np.array([[0.2, 0.3, 0.5], [3.0, 0, 0], [1.0, 1, 1], [-2.0, 0.4, 0.4]])
    )
    np.testing.assert_allclose(
        p, [[0.2, 0.3, 0.5], [1, 0, 0], [1 / 3] * 3, [0, 0.5, 0.5]]
    )
    r = np.random.default_rng(1).normal(size=(20, 3, 3))
    t = nf.project_tensor(r)
    np.testing.assert_allclose(np.trace(t, axis1=1, axis2=2), 1)
    assert np.linalg.eigvalsh(t).min() > -1e-12
    np.testing.assert_allclose(nf.project_tensor(t), t, atol=1e-12)


def test_field_ignores_the_sign_of_every_normal():
    p, n = sphere_patch()
    flip = np.where(np.random.default_rng(2).random(len(p)) < 0.5, -1.0, 1.0)[:, None]
    a, b = nf.solve(p, n), nf.solve(p, n * flip)
    np.testing.assert_allclose(a.tensor, b.tensor, atol=1e-12)
    assert a.iterations < 200 and a.residual <= 1e-4
    assert np.median(np.abs((a.axis * n).sum(1))) > 0.995


def test_field_repairs_outlier_normals_and_is_a_minimum():
    p, n = sphere_patch()
    r = np.random.default_rng(3)
    bad = r.random(len(p)) < 0.12
    noisy = n.copy()
    noisy[bad] = unit(r.normal(size=(bad.sum(), 3)))
    trust = np.where(bad, 0.2, 1.0)
    f = nf.solve(p, noisy, weight=trust)
    before = np.abs((noisy * n).sum(1))[bad]
    after = np.abs((f.axis * n).sum(1))[bad]
    assert np.median(after) > 0.98 > np.median(before)
    # Strongly convex: a tighter solve lands in the same place.
    g = nf.solve(p, noisy, weight=trust, tolerance=1e-8, iterations=3000)
    assert np.abs(f.tensor - g.tensor).max() < 1e-2


def test_confidence_drops_where_the_axis_is_undefined():
    r = np.random.default_rng(5)
    ball = r.normal(size=(500, 3))
    f = nf.solve(ball, unit(r.normal(size=(500, 3))))
    q, n = sphere_patch()
    assert np.median(f.confidence) < 0.35
    assert np.median(nf.solve(q, n).confidence) > 0.5
    assert nf.axis_loss(nf.solve(q, n), n) < 0.05
    t = unit(np.cross(n, [0.0, 0, 1]) + 1e-9)
    assert nf.axis_loss(nf.solve(q, n), t) > 0.8


def test_fixed_mesh_follows_the_field_on_its_own_side():
    from test_gnm_curve_fit import sheet

    from gaussian_head.mesh import curve_fit as cf

    p, quads, tri = sheet(15, 1.5)
    r = np.random.default_rng(6)
    x = r.uniform(-9, 9, (900, 2))
    height = -0.6 * np.exp(-(x**2).sum(1) / 20)
    front = np.column_stack((x, height))
    n = unit(np.column_stack((x * height[:, None] / 10, np.ones(len(x)))))
    # A second sheet seen from behind lies closer than the true one.
    back = np.column_stack((r.uniform(-9, 9, (900, 2)), np.full(900, 0.25)))
    points = np.vstack((front, back))
    normals = np.vstack(
        (
            n * np.where(r.random(900) < 0.5, -1, 1)[:, None],
            np.tile([0, 0, 1.0], (900, 1)),
        )
    )
    toward = np.vstack(
        (np.tile([0, 0, -1.0], (900, 1)), np.tile([0, 0, 1.0], (900, 1)))
    )
    f = nf.solve(points, normals)
    ids = np.flatnonzero(np.abs(p[:, :2]).max(1) < 8)
    pull = nf.Coupling(f, ids, tri[:, :2], toward=toward, reach=1.5, weight=5.0)
    q, _ = cf.fit(
        eye(len(p)),
        tri,
        p,
        p,
        np.ones(len(p), bool),
        cf.graph(quads, len(p)),
        {},
        [],
        observations=pull,
        stiffness=0.02,
        early=0,
        iterations=30,
    )
    inner = np.linalg.norm(p[:, :2], axis=1) < 5
    want = -0.6 * np.exp(-(q[inner, :2] ** 2).sum(1) / 20)
    assert np.abs(q[inner, 2] - want).max() < 0.15
    # Samples farther than the reach are another fold and pull nothing.
    far = nf.Coupling(f, ids, [], toward=toward, reach=0.4)
    assert not (
        far.read(p + [0, 0, 3.0], np.tile([0, 0, -1.0], (len(p), 1)))[2] > 1e-3
    ).any()


def test_bad_field_input_is_refused():
    p, n = sphere_patch(50)
    for bad in ({"rho": 0}, {"tau": 0}, {"beta_smooth": -1}, {"weight": -np.ones(50)}):
        with pytest.raises(ValueError):
            nf.solve(p, n, **bad)
    with pytest.raises(ValueError):
        nf.solve(np.zeros((10, 3)), np.tile([0, 0, 1.0], (10, 1)))

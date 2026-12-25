# SPDX-License-Identifier: MIT
import numpy as np
import pytest

from gaussian_head.mesh import lid_fit as lf

UP, FRONT = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


@pytest.fixture
def lid():
    x, y = np.meshgrid(np.arange(-20, 20.1, 0.5), np.arange(-14, 20.1, 0.5))
    p = np.column_stack((x.ravel(), y.ravel(), -0.004 * x.ravel() ** 2))

    def chain(f):
        s = np.arange(-14, 14.1, 0.5)
        d = np.abs(p[:, 0][None] - s[:, None]) + np.abs(p[:, 1][None] - f(s)[:, None])
        return d.argmin(1)

    arch = lambda s: 5 * (1 - (s / 14) ** 2)
    c = lf.coordinates(
        p,
        chain(arch),
        chain(lambda s: -0.6 * arch(s)),
        chain(lambda s: arch(s) + 3 * (1 - 0.5 * (s / 14) ** 2)),
        UP,
        FRONT,
    )
    return p, c


def at(p, x, y):
    return np.abs(p[:, :2] - [x, y]).sum(1).argmin()


def test_coordinates_measure_from_the_chains(lid):
    p, c = lid
    assert c.span == pytest.approx(28, abs=0.1)
    k = at(p, 0, 10)
    assert c.along[k] == pytest.approx(0.5, abs=0.02)
    assert c.upper[k] == pytest.approx(5, abs=0.3)
    assert c.crease[k] == pytest.approx(2, abs=0.3)
    assert c.lower[at(p, 0, -8)] == pytest.approx(5, abs=0.3)
    # No jump beside the corners, where the chains end.
    g = c.crease.reshape(69, 81)
    assert np.abs(np.diff(g[45], axis=0)).max() < 1.0


def test_fold_is_a_groove_on_the_crease_and_fades_out(lid):
    p, c = lid
    rest, mobile = lf.apply(c, lf.fields(c, fold_width=0.6), {"fold": 1.0}, UP, FRONT)
    assert not mobile.any()
    deep = rest @ FRONT
    assert deep.min() == pytest.approx(-0.85, abs=0.08)
    assert abs(c.crease[deep.argmin()]) < 0.3
    assert abs(deep[at(p, 0, 15)]) < 1e-3 and abs(deep[at(p, 19, 8)]) < 0.02
    assert abs(deep[at(p, 0, 5)]) < 0.05


def test_hood_overhangs_and_opening_is_returned_apart(lid):
    p, c = lid
    w = lf.fields(c)
    rest, _ = lf.apply(c, w, {"hood": 1.0}, UP, FRONT)
    k = np.linalg.norm(rest, axis=1).argmax()
    assert c.crease[k] > 0.5 and rest[k] @ FRONT > 0.7 and rest[k] @ UP < -0.6
    rest, mobile = lf.apply(c, w, {"upper": 0.5, "lower": -0.5}, UP, FRONT)
    assert not rest.any()
    assert mobile[at(p, 0, 5)] @ UP == pytest.approx(0.97, abs=0.15)
    assert mobile[at(p, 0, -3)] @ UP == pytest.approx(-0.71, abs=0.15)
    moved = p + mobile
    np.testing.assert_allclose(lf.closing(moved, mobile, 1.0), p)
    np.testing.assert_allclose(lf.closing(moved, mobile, 0.0), moved)


def test_bad_lid_input_is_refused(lid):
    p, c = lid
    w = lf.fields(c)
    for bad in ({"brow": 1.0}, {"fold": 1.5}, {"fold": np.nan}):
        with pytest.raises(ValueError):
            lf.apply(c, w, bad, UP, FRONT)
    with pytest.raises(ValueError):
        lf.coordinates(p, [0, 1], [0, 1], [0, 1], UP, FRONT)
    with pytest.raises(ValueError):
        lf.closing(p, np.zeros_like(p), 1.2)

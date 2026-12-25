# SPDX-License-Identifier: MIT
"""Synthetic checks of registered, stationary oral offsets and field coordinates."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh import oral_bind, refine
from gaussian_head.mesh.rig import Registration
from gaussian_head.mesh.tissue import oral_surface


@pytest.fixture
def mouth():
    points = np.array(
        [
            [0.0, -3.0, -40],
            [0.0, 6.0, -36],
            [0.0, 0.0, -22],
            [0.0, 12.0, -28],
            [12.0, 30.0, -20],
        ]
    )
    upper, lower, tongue = np.eye(5, dtype=bool)[:3]
    tongue[3] = True
    return points, upper, lower, tongue


def test_stationary_bind_preserves_articulation_in_another_frame(mouth):
    local, upper, lower, tongue = mouth
    frame = Registration(
        np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]]), np.array([51.0, -16.0, 73.0])
    )
    center = np.array([1.0, 13.0, -8.0])
    part = {
        "upper_teeth_and_gums": upper,
        "lower_teeth_and_gums": lower,
        "tongue": tongue,
    }
    expected = np.array(
        [[0.0, 2.25, -1.6], [0, 1.1, -0.3], [0, -0.5, -6.0], [0, 0, 0], [0, 0, 0]]
    )
    for unit in (0.87, 1.0, 1.24):
        rest = frame.from_upright(center + local * unit)
        base = SimpleNamespace(
            vertices=rest,
            group=part.__getitem__,
            tile=np.array([1006, 1006, 1007, 1007, 1001]),
        )
        bind = oral_bind.capture_delta(frame, center, unit, base, 1.0)
        np.testing.assert_allclose(
            bind @ frame.upright_axes, unit * expected, atol=1e-12
        )
        assert np.count_nonzero(bind[3:]) == 0
        pose = rest.copy()
        pose[tongue] += np.array([[0, 8, -20], [1, 11, 6]])
        pose[lower] += np.array([0, 15, -4])
        np.testing.assert_allclose(
            (pose + bind) - (rest + bind), pose - rest, rtol=0, atol=1e-12
        )
        base.tile[2] = 1001
        with pytest.raises(ValueError, match="oral tiles"):
            oral_bind.capture_delta(frame, center, unit, base, 1.0)


def test_bind_handles_invalid_evidence(mouth):
    local, upper, lower, tongue = mouth
    with pytest.raises(ValueError, match="part membership"):
        oral_bind.profile(local, upper | tongue, lower, tongue)
    assert oral_bind.choose([[2, 2, 10], [3, 2, 1]]) == 0
    assert oral_bind.choose([[2, 2, 10], [2, 1, 1], [1, 2, 1]]) == 1
    with pytest.raises(ValueError):
        oral_bind.choose([[0, 1], [0, 0]])
    with pytest.raises(ValueError):
        oral_bind.choose([[2, 2, 1], [2, 1, np.inf]])


def test_interior_texture_is_continuous_across_uv_charts():
    xyz = np.random.default_rng(931).normal(size=(120, 3)) * 14
    labels = np.ones(len(xyz))
    for tile in (1006, 1007):
        h, d, r = oral_surface(xyz, labels, tile)
        for full, chunk in zip(
            (h, d, r), oral_surface(xyz[35:60], labels[35:60], tile), strict=True
        ):
            np.testing.assert_allclose(full[35:60], chunk, atol=1e-7)
        assert 0 < abs(h).max() <= 0.034
        assert np.all(d > 0)
        assert np.max(abs(r)) < 0.08
    with pytest.raises(ValueError):
        oral_surface(xyz, labels, 1001)


def test_replayed_control_bind_cannot_drift(tmp_path):
    main, extra = tmp_path / "first", tmp_path / "second"
    for f in (main, extra):
        for loc in ("poses", "combined"):
            (f / loc).mkdir(parents=True)
            for sample in ("neutral", "blink"):
                np.savez(f / loc / (sample + ".npz"), a=np.array([2.0, 3.0]))
        np.savez(f / "neutral.npz", a=np.array([2.0, 3.0]))
    refine.aligned(main, extra)
    np.savez(extra / "combined/blink.npz", a=np.array([2.0, 3.1]))
    with pytest.raises(ValueError, match="Reference motion"):
        refine.aligned(main, extra)

# SPDX-License-Identifier: MIT
"""Synthetic geometry tests for local nasal fairing and transfer."""

import numpy as np
import pytest

from gaussian_head.mesh.alar import limit, orient, shear, support, volume


def test_compact_shear_preserves_midline_and_unrelated_geometry():
    class Mask:
        def group(self, name):
            assert name == "skin"
            return np.array([1, 1, 1, 1, 0], float)

    tip = np.array([12.0, 35.0, -120.0])
    p = tip + np.array([[4, 6, 11], [4, 6, 13], [0, 6, 12], [27, 6, 11], [4, 6, 13]])
    q = shear(Mask(), p, tip)
    assert q[0, 1] < p[0, 1] and q[1, 1] > p[1, 1]
    np.testing.assert_array_equal(q[2:], p[2:])
    np.testing.assert_array_equal(q[:, [0, 2]], p[:, [0, 2]])


def test_volume_filters_opposite_offsets_and_preserves_zero_mask():
    # Keep the voxel grid symmetric around x=0 for the opposing samples.
    v = np.array([[-0.25, 0, 0], [0.25, 0, 0], [0.0, 0, 0], [0, 1, 0]])
    ids = np.arange(len(v))
    local = (ids, None, np.array([1, 1, 1, 0]))
    shift = np.array([[0.0, 1, 0], [0.0, -1, 0], [0.0, 0, 0], [0.0, 0, 0]])
    q = volume(local, v, shift)
    assert 0 < q[0, 1] < 1 and -1 < q[1, 1] < 0
    np.testing.assert_allclose(q[2:], v[2:], atol=1e-12)


def test_adaptive_transfer_allows_unambiguous_positive_orientation_only():
    pts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    tri = np.arange(3)[None]
    shift = np.zeros_like(pts)
    shift[2, 1] = -1.25
    assert orient(pts, pts + shift, tri)[0] < 0
    strength, cosine, ratio = limit(pts, shift, tri)
    assert strength == 0.6 and cosine == 1.0 and ratio == 0.25
    with pytest.raises(ValueError):
        limit(pts, shift * 5, tri)


def test_unsupported_camera_hits_do_not_supply_relief():
    v = np.array([[0.0, 0, 0], [0, 1, 0], [1, 0, 0]])
    tri = np.arange(3)[None]
    view = {
        "rays": np.array([[0.0, 0, 1]]),
        "fi": np.array([0]),
        "skin": np.ones(1),
        "sigma": np.array([0.12]),
        "z": np.array([101.0]),
        "depth": np.array([100.5]),
    }
    local = (np.arange(3), np.eye(3), None, None, None, None)
    assert np.all(support(local, v, tri, {"front": view}) > 0)
    for key, value in [("sigma", 4.0), ("skin", 0.0), ("depth", 70.0)]:
        weak = {**view, key: np.array([value])}
        np.testing.assert_array_equal(support(local, v, tri, {"test": weak}), 0)

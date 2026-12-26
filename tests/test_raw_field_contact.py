"""Synthetic tests of the multiview neutral mouth and rest mesh contact."""

import numpy as np
import pytest

from gaussian_head_actor.raw.field_contact import seam_height, separate
from gaussian_head_actor.raw.geometry import project


def test_contact_only_moves_the_crossing_and_near_seam_vertices():
    vertices = np.zeros((7, 3))
    vertices[:, 1] = [8, 14, 10, 10, 7, 12, 10]
    groups = {"upper_lip": np.arange(7) < 3, "lower_lip": np.isin(np.arange(7), [3, 4, 5])}
    out = separate(vertices, groups, 10.0)
    np.testing.assert_allclose(out[:, 1], [8, 9.18, 9.78, 10.22, 10.67, 12, 10])
    np.testing.assert_array_equal(out[:, [0, 2]], vertices[:, [0, 2]])
    assert vertices[1, 1] == 14
    with pytest.raises(ValueError, match="outside"):
        separate(vertices, groups, 900.0)


def test_mouth_height_uses_only_qualified_closed_views():
    W = np.tile(np.eye(4), (10, 1, 1))
    W[:, 0, 3] = np.linspace(-150, 150, len(W))
    W[:, 2, 3] = 800.0
    K = np.array([[1000, 0, 360], [0, 1000, 360], [0, 0, 1]])
    pts = np.zeros((478, 3))
    pts[[61, 291], 0] = [-20, 20]
    pts[[81, 82, 13, 312, 311], 1] = 26.4
    pts[[178, 87, 14, 317, 402], 1] = 27.2
    xy = project(pts, W, K)
    xy[0] += 9
    xy[-1, 14, 1] += 16
    assert seam_height(xy, W, K, [0]) == pytest.approx(26.8)
    xy[:, 14, 1] += 16
    with pytest.raises(ValueError, match="closed"):
        seam_height(xy, W, K)

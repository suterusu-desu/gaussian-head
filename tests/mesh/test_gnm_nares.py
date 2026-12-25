# SPDX-License-Identifier: MIT
"""Synthetic checks for alar support, residual transfer and local contact."""

import numpy as np
import pytest

from gaussian_head.mesh.nares import decompose, guard, rim_field, stable


def test_rim_lift_preserves_sill_septum_and_underlying_anatomy():
    xyz = np.array(
        [[8, 4, 6], [8, 4, 14.5], [0, 4, 6], [8, 4, 6], [8, 11, 6], [8, 4, 10]], float
    )
    skin = np.ones(len(xyz), bool)
    skin[3] = False
    field = rim_field(xyz, skin, xyz[0], 6, 14, 1.3, 0.5)
    np.testing.assert_allclose(field[0], [0, -1.3, -0.65])
    np.testing.assert_array_equal(field[1:5], 0.0)
    assert -1.3 < field[-1, 1] < 0
    for near, far, lift in [(6, 7, 1), (6, 12, -1), (6, 13, 2)]:
        with pytest.raises(ValueError, match="Unsupported"):
            rim_field(xyz, skin, xyz[0], near, far, lift, 0.5)


def test_signed_normal_and_tangent_reconstruct_world_delta():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    tri = np.array([[0, 1, 2], [2, 3, 0]])
    delta = np.array([[0, -1, -0.8], [0, -1, 0.45], [0, -0.3, 0.25], [0, 0, 0]])
    c = decompose(xyz, delta, tri)
    np.testing.assert_allclose(c["signed"], delta[:, 2])
    np.testing.assert_allclose(c["tangent"][:, 2], 0)
    np.testing.assert_allclose(
        c["signed"][:, None] * c["normals"] + c["tangent"], delta
    )
    assert guard(xyz, xyz + delta, tri) == 2
    with pytest.raises(ValueError, match="Missing"):
        guard(xyz, xyz, tri)


def test_contact_considers_other_parts_and_rejects_new_crossing():
    tri = np.arange(6).reshape(2, 3)
    xyz = np.array(
        [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 2], [0, 2, 1]], float
    )
    changed = xyz.copy()
    changed[3:, 2] -= 1.5
    with pytest.raises(ValueError, match="intersection"):
        guard(xyz, changed, tri)


def test_depth_filter_keeps_reliable_nasal_skin_only():
    view = {
        "local": np.array([[8, 4, 2]] * 5 + [[-8, 4, 1]]),
        "depth": np.array([2, 2, 2, 2, 1, 2]),
        "z": np.array([2, 2, 2, 2, 4, 2]),
        "skin": np.array([0.95, 0.4, 0.8, 0.8, 0.9, 0.8]),
        "sigma": np.array([0.2, 0.1, 2, np.nan, 0.5, 0.2]),
    }
    np.testing.assert_array_equal(
        stable(view, 1), [True, False, False, False, False, False]
    )
    np.testing.assert_array_equal(
        stable(view, -1), [False, False, False, False, False, True]
    )

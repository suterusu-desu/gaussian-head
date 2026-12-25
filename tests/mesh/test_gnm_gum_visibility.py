# SPDX-License-Identifier: MIT
"""Synthetic oral geometry only."""

from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh.gum_visibility import capture_delta
from gaussian_head.mesh.rig import Registration


def actor(scale=1.0):
    # Rotate the dental frame relative to the capture, with nonzero translation.
    frame = Registration(
        np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        np.array([4.0, -2.0, 1.0]),
    )
    points = np.array(
        [
            [-5.0, 2.0, -31.0],
            [5.0, 2.0, -31.0],
            [0.0, 2.0, -31.0],
            [0.0, -3.0, -30.0],
            [0.0, 2.0, -12.0],
            [0.0, 11.0, -30.0],
            [2.0, 3.0, -31.0],
        ]
    )
    xyz = (scale * points) @ frame.upright_axes.T + frame.offset
    tile = np.array([1007] * 6 + [1006])

    def group(name):
        assert name == "tongue"
        return np.arange(len(tile)) < 6

    base = SimpleNamespace(vertices=xyz, tile=tile, group=group)
    return frame, np.array([0.0, 270.0, 0.0]), scale, base


def test_inferior_tip_rounds_symmetrically_preserving_floor_root_dorsum_and_arch():
    args = actor()
    frame, _, _, base = args
    original = base.vertices.copy()
    delta = capture_delta(*args, 1.0)
    movement = delta @ frame.upright_axes
    np.testing.assert_allclose(
        movement[:3], [[-0.8, 1.5, -1.5], [0.8, 1.5, -1.5], [0.0, 1.5, -1.5]]
    )
    np.testing.assert_array_equal(delta[3:], 0.0)
    np.testing.assert_array_equal(base.vertices, original)


def test_strength_and_registered_units_preserve_expression_deltas():
    args = actor()
    full = capture_delta(*args, 1.0)
    np.testing.assert_array_equal(capture_delta(*args, 0.0), 0.0)
    np.testing.assert_allclose(capture_delta(*actor(0.8), 0.5), 0.4 * full)
    neutral = args[-1].vertices
    posed = neutral + np.arange(len(full))[:, None] * [0.1, 0.2, -0.3]
    np.testing.assert_allclose(
        (posed + full) - (neutral + full), posed - neutral, atol=1e-14
    )


def test_reject_corrupt_coordinates_and_wrong_tile():
    args = actor()
    args[-1].vertices[1, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        capture_delta(*args, 1.0)
    args = actor()
    args[-1].tile[1] = 1001
    with pytest.raises(ValueError, match="tongue tile"):
        capture_delta(*args, 1.0)


@pytest.mark.parametrize(
    "strength,scale",
    [(-0.1, 1.0), (1.1, 1.0), (np.nan, 1.0), (0.5, 0.0), (0.5, np.nan)],
)
def test_invalid_bind_parameters(strength, scale):
    with pytest.raises(ValueError, match="scale or strength"):
        capture_delta(*actor(scale), strength)

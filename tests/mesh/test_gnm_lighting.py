# SPDX-License-Identifier: MIT
"""Analytic studio and mirrored-key controls with no private scene data."""

import numpy as np
import pytest

from gaussian_head.mesh.lighting import validate_lights


def _receipt(mode="studio", center=(0.02, -0.05, 0.03)):
    shot = {
        "lighting": mode,
        "projection": {"center": center},
        "lights": {},
        "illumination": [],
        "light_matrices": {},
        "bounces": [7, 12],
        "adaptive": False,
        "world": {
            "strength": 1,
            "environment": [0.26, 0.26, 0.26, 1],
            "background": [1.32, 1.30, 1.28, 1],
            "factor": "Is Camera Ray",
            "mode": "MIX",
        },
    }

    def area(name, location, power, size, aim=(0, 0, -0.028), **overrides):
        shot["lights"][name] = [location, power]
        values = {
            "shape": "DISK",
            "color": [1, 1, 1],
            "diffuse": True,
            "glossy": True,
            "transmission": overrides.get("diffuse", True),
            "size": size,
            "size_y": 0.25,
        }
        shot["illumination"].append({**values, **overrides})
        # Independent construction by azimuth and tilt from the vertical.
        dx, dy, dz = np.subtract(location, aim)
        az = np.arctan2(dx, -dy)
        tilt = np.arctan2(np.hypot(dx, dy), dz)
        c, s = np.cos(az), np.sin(az)
        a, b = np.cos(tilt), np.sin(tilt)
        matrix = np.eye(4, dtype="f4")
        matrix[:3, :3] = [[c, -s * a, s * b], [s, c * a, -c * b], [0, b, a]]
        matrix[:3, 3] = location
        shot["light_matrices"][name] = matrix.tolist()

    if mode == "studio":
        area("Key", [0.63, -0.46, 0.50], 26, 0.54)
        area("Fill", [0.48, 0.51, 0.27], 4.3, 0.65, glossy=False)
        area("Edge", [-0.48, 0.24, 0.48], 6, 0.46)
        area(
            "Studio window",
            [0.52, -0.24, 0.24],
            4.5,
            0.30,
            (0, 0, 0),
            color=[0.86, 0.93, 1.0],
            diffuse=False,
        )
        area(
            "Hair reflection",
            [-0.57, -0.36, 0.10],
            10,
            0.34,
            (center[2], center[0], center[1]),
            shape="RECTANGLE",
            size_y=0.65,
            diffuse=False,
        )
    else:
        y = -0.62 if mode == "left" else 0.62
        area("Reversed key", [0.46, y, 0.29], 38, 0.34)
    return shot


@pytest.mark.parametrize("mode", ("studio", "left", "right"))
def test_exact_rig_and_invalid_light_records(mode):
    meta = _receipt(mode)
    validate_lights(meta)
    for key in (
        "lighting",
        "lights",
        "light_matrices",
        "illumination",
        "world",
        "bounces",
        "adaptive",
    ):
        with pytest.raises(ValueError):
            validate_lights({k: v for k, v in meta.items() if k != key})
    for change in (
        {"shape": "SQUARE"},
        {"size": 0.7},
        {"color": [1, 1, 0.99]},
        {"diffuse": False},
        {"glossy": 1},
        {"transmission": False},
        {"size_y": float("nan")},
    ):
        other = _receipt(mode)
        other["illumination"][0].update(change)
        with pytest.raises(ValueError):
            validate_lights(other)
    for field, bad in ((0, [1, 1, 1]), (1, 37.9), (1, [38])):
        other = _receipt(mode)
        next(iter(other["lights"].values()))[field] = bad
        with pytest.raises(ValueError):
            validate_lights(other)


def test_distinguish_reversed_sides_and_reject_added_fill():
    left = _receipt("left")
    right = _receipt("right")
    with pytest.raises(ValueError):
        validate_lights({**left, "lighting": "right"})
    with pytest.raises(ValueError):
        validate_lights({**left, "light_matrices": right["light_matrices"]})
    left["lights"]["Fill"] = [[0, 1, 0], 0]
    with pytest.raises(ValueError):
        validate_lights(left)


def test_strip_aim_follows_projection_and_roll_is_fixed():
    a, b = _receipt(), _receipt(center=(0.02, -0.032, 0.03))
    validate_lights(a)
    validate_lights(b)
    with pytest.raises(ValueError, match="Hair reflection"):
        validate_lights({**a, "projection": b["projection"]})
    matrix = np.asarray(a["light_matrices"]["Hair reflection"])
    matrix[:, :2] = matrix[:, [1, 0]] * [-1, 1]
    a["light_matrices"]["Hair reflection"] = matrix.tolist()
    with pytest.raises(ValueError, match="Hair reflection"):
        validate_lights(a)


def test_unnamed_settings_cannot_be_reordered():
    a = _receipt()
    a["illumination"].reverse()
    with pytest.raises(ValueError):
        validate_lights(a)
    b = _receipt()
    b["lights"] = dict(reversed(b["lights"].items()))
    with pytest.raises(ValueError):
        validate_lights(b)

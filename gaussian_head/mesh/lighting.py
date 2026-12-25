# SPDX-License-Identifier: MIT
"""Audit native area lights against the fixed portrait and reversal rigs.

The older studio records camera settings only. These independent specifications
come from the calibrated studio and groom reference setup
and the mirrored intervention in gnm_head/native.py.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class _Lamp:
    name: str
    location: tuple[float, float, float]
    power: float
    size: float
    target: tuple[float, float, float] = (0, 0, -0.028)
    shape: str = "DISK"
    size_y: float = 0.25
    color: tuple[float, float, float] = (1, 1, 1)
    diffuse: bool = True
    glossy: bool = True


def _numbers(value, shape, label):
    array = np.asarray(value)
    if (
        array.shape != shape
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"Invalid {label}")
    return array.astype(float)


def _match(value, expected, label):
    actual = _numbers(value, np.shape(expected), label)
    # Blender stores single-precision transforms after an Euler round trip.
    if not np.allclose(actual, expected, atol=2e-6, rtol=0):
        raise ValueError(f"Unexpected {label}")


def _rig(meta):
    mode = meta.get("lighting")
    if mode in ("left", "right"):
        y = -0.62 if mode == "left" else 0.62
        return (_Lamp("Reversed key", (0.46, y, 0.29), 38, 0.34),)
    if mode != "studio":
        raise ValueError("Unknown lighting mode")
    projection = meta.get("projection")
    if not isinstance(projection, dict) or "center" not in projection:
        raise ValueError("Missing studio projection")
    x, y, z = _numbers(projection.get("center"), (3,), "studio center")
    return (
        _Lamp("Key", (0.63, -0.46, 0.50), 26, 0.54),
        _Lamp("Fill", (0.48, 0.51, 0.27), 4.3, 0.65, glossy=False),
        _Lamp("Edge", (-0.48, 0.24, 0.48), 6, 0.46),
        _Lamp(
            "Studio window",
            (0.52, -0.24, 0.24),
            4.5,
            0.30,
            target=(0, 0, 0),
            color=(0.86, 0.93, 1.0),
            diffuse=False,
        ),
        _Lamp(
            "Hair reflection",
            (-0.57, -0.36, 0.10),
            10,
            0.34,
            target=(z, x, y),
            shape="RECTANGLE",
            size_y=0.65,
            diffuse=False,
        ),
    )


def _matrix(lamp):
    # Blender tracks local -Z onto the target with local Y pointing up.
    # The strip's roll matters even if the light direction is unchanged.
    back = np.subtract(lamp.location, lamp.target)
    right = np.cross((0, 0, 1), back)
    if np.linalg.norm(right) < 1e-8:
        raise ValueError("Degenerate lamp aim")
    back = back / np.linalg.norm(back)
    right /= np.linalg.norm(right)
    result = np.eye(4)
    result[:3, :3] = np.column_stack((right, np.cross(back, right), back))
    result[:3, 3] = lamp.location
    return result


def validate_lights(meta):
    """Check the direct emitters, the ambient term and the camera background."""
    expected = _rig(meta)
    world = meta.get("world")
    if (
        not isinstance(world, dict)
        or world.get("mode") != "MIX"
        or world.get("factor") != "Is Camera Ray"
    ):
        raise ValueError("Invalid world rig")
    _match(world.get("strength"), 1, "world strength")
    _match(world.get("background"), (1.32, 1.30, 1.28, 1), "camera background")
    _match(world.get("environment"), (0.26, 0.26, 0.26, 1), "world irradiance")
    if meta.get("bounces") != [7, 12] or meta.get("adaptive") is not False:
        raise ValueError("Wrong path settings")
    lights = meta.get("lights")
    matrices = meta.get("light_matrices")
    illumination = meta.get("illumination")
    # The native worker iterates the same scene objects for both the ordered
    # lights dictionary and the unnamed illumination list. Require that order.
    names = [lamp.name for lamp in expected]
    if not isinstance(lights, dict) or list(lights) != names:
        raise ValueError("Missing, extra or reordered lights")
    if not isinstance(matrices, dict) or set(matrices) != set(names):
        raise ValueError("Missing or unexpected light_matrices")
    if not isinstance(illumination, list) or len(illumination) != len(expected):
        raise ValueError("Incorrect illumination count")
    for lamp, props in zip(expected, illumination, strict=True):
        entry = lights[lamp.name]
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"Invalid light entry for {lamp.name}")
        _match(entry[0], lamp.location, f"{lamp.name} location")
        _match(entry[1], lamp.power, f"{lamp.name} power")
        _match(matrices[lamp.name], _matrix(lamp), f"{lamp.name} transform")
        if (
            not isinstance(props, dict)
            or props.get("shape") != lamp.shape
            or props.get("diffuse") is not lamp.diffuse
            or props.get("glossy") is not lamp.glossy
            or props.get("transmission") is not lamp.diffuse
        ):
            raise ValueError(f"Unexpected {lamp.name} shape or visibility")
        for key in ("size", "size_y", "color"):
            _match(props.get(key), getattr(lamp, key), f"{lamp.name} {key}")

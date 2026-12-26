# SPDX-License-Identifier: MIT
"""Portable numeric payload. Never serialize recordings, frame keys or per-view images."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...context import file_sha256

# name: (shape, inclusive minimum, inclusive maximum)
_SCHEMA = {
    "source": ((None, 4), -1.0, 1.0),
    "support": ((None, 4), -1.0, 1.0),
    "directions": ((None, 3), -1.0, 1.0),
    "spread": ((4,), 0.001, 1.0),
    "source_width": ((), 0.01, 6.0),
    "source_ratio": ((), 0.5, 4.0),
    "support_radius": ((), 0.01, 10.0),
    "angular_radius": ((), 0.001, 1.0),
    "angular_width": ((), 0.001, 1.0),
    "response": ((2, 12), -6.0, 6.0),
    "anchor": ((2, 12), -6.0, 6.0),
    "scale": ((2,), -1.0, 1.0),
    "chart": ((2, 5), -16.0, 20.0),
    "pupil": ((2,), 0.1, 9.0),
    "pigment": ((3,), 0.0, 1.0),
    "bound": ((), 0.001, 1.0),
    "deviation": ((), 0.001, 1.0),
    "midpoint": ((), 0.4, 1.7),
    "softness": ((), 0.001, 0.5),
    "light": ((57, 3), -8.0, 8.0),
    "wet": ((36, 3), -8.0, 8.0),
}


def validate(values):
    if set(values) != set(_SCHEMA):
        raise ValueError("Unexpected measured gaze fields")
    for name, (shape, lo, hi) in _SCHEMA.items():
        x = values[name]
        if (
            x.dtype != np.float32
            or x.ndim != len(shape)
            or any(
                size != want if want is not None else not 1 <= size <= 8192 for size, want in zip(x.shape, shape)
            )
        ):
            raise ValueError(f"Invalid measured gaze shape or dtype for {name}")
        if not np.isfinite(x).all() or np.any(x < lo) or np.any(x > hi):
            raise ValueError(f"Invalid measured gaze range for {name}")
    if not np.allclose(np.linalg.norm(values["directions"], axis=1), 1.0, atol=1.0e-4):
        raise ValueError("Expected unit gaze directions")
    if values["scale"][0] < 0.1 or values["scale"][1] > -0.05:
        raise ValueError("Insufficient angular motion")
    chart = values["chart"]
    if np.any(chart[:, 2:5] <= 0.0) or np.any(values["pupil"] >= chart[:, 2:4].mean(1)):
        raise ValueError("Invalid anatomical iris or pupil")


def as_arrays(values):
    arrays = {key: np.asarray(value, dtype=np.float32) for key, value in values.items()}
    validate(arrays)
    return arrays


def _identity(ctx, chief_ray):
    return {
        "version": np.int32(3 if chief_ray else 2),
        "rest_sha256": np.asarray(file_sha256(ctx.rest_mesh)),
        "checkpoint_sha256": np.asarray(file_sha256(ctx.checkpoint)),
    }


def save(path, ctx, values, *, chief_ray=False):
    data = as_arrays(values)
    identity = _identity(ctx, chief_ray)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **identity, **data)


def load(path, ctx, *, chief_ray=False):
    identity = _identity(ctx, chief_ray)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(identity) | set(_SCHEMA) or len(z.files) != len(set(z.files)):
            raise ValueError("Invalid measured gaze archive")
        if z["version"].dtype != np.int32 or any(
            not np.array_equal(z[key], value) for key, value in identity.items()
        ):
            raise ValueError("Mismatched measured gaze version or actor")
        data = {key: z[key] for key in _SCHEMA}
    validate(data)
    return data

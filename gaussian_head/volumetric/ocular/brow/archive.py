# SPDX-License-Identifier: MIT
"""Bounded actor-specific parameters, with no images or frame IDs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ...context import file_sha256

_SCHEMA = {
    "tx": ((2,), -65.0, 65.0),
    "coord": ((5,), 1.0, 70.0),
    "target": ((2, 5), -8.0, 8.0),
    "main": ((2,), -35.0, 35.0),
    "band": ((), 0.0, 35.0),
    "coeff": ((242, 3), -6.0, 6.0),
    "cap": ((), 0.05, 1.0),
    "width": ((), 0.001, 0.75),
    "limit": ((), 0.01, 0.2),
}


def validate(data):
    if set(data) != set(_SCHEMA):
        raise ValueError("Unexpected measured brow fields")
    for name, (shape, lo, hi) in _SCHEMA.items():
        x = data[name]
        if (
            x.shape != shape
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or np.any(x < lo)
            or np.any(x > hi)
        ):
            raise ValueError(f"Invalid measured brow parameter {name}")
    if np.any(np.diff(data["coord"]) < 0.5):
        raise ValueError("Brow landmarks do not form an ordered arch")
    if abs(data["tx"][0]) - data["band"] < 5.0 or data["tx"][1] > -4.0:
        raise ValueError("Insufficient lateral or vertical gaze excursion")


def _identity(ctx):
    return {"version": np.int32(1), "ocular_sha256": np.asarray(file_sha256(ctx.calibration["ocular"]))}


def save(path, ctx, values):
    data = {key: np.asarray(value, dtype=np.float32) for key, value in values.items()}
    validate(data)
    with Path(path).open("xb") as stream:
        np.savez_compressed(stream, **_identity(ctx), **data)


def load(path, ctx):
    identity = _identity(ctx)
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(identity) | set(_SCHEMA) or len(z.files) != len(set(z.files)):
            raise ValueError("Invalid measured brow archive")
        if z["version"].dtype != np.int32 or any(not np.array_equal(z[k], value) for k, value in identity.items()):
            raise ValueError("Measured brow belongs to a different ocular calibration or version")
        data = {key: z[key] for key in _SCHEMA}
    validate(data)
    return data

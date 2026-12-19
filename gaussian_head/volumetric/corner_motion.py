"""Optional captured response for the negative side of a signed smile.

This module uses NumPy only. Gaze, mouth steering, tongue and positive
smiles retain their independent paths. The correction has no frame history.
"""

from __future__ import annotations

import numpy as np

from .context import file_sha256

FIELDS = {"corner_depression": (2, 150), "corner_companion": (200,)}


def validate_corners(actions):
    if FIELDS.keys().isdisjoint(actions):
        return
    for name, shape in FIELDS.items():
        a = np.asarray(actions.get(name))
        if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all() or np.max(np.abs(a)) > 3.5:
            raise ValueError(f"Invalid {name}, expected finite {shape} coefficients in [-3.5, 3.5]")


def actor_hashes(ctx):
    """Both the scale and local coordinates must agree with the calibrated subject."""
    if ctx.rest_mesh is None:
        raise ValueError("Corner calibration requires the actor's registered rest mesh")
    return {"rest_sha256": file_sha256(ctx.rest_mesh), "subject_sha256": file_sha256(ctx.resolve_subject())}


def configure(stage):
    """Mount a separate capture calibration without replacing existing actor actions."""
    path = stage.ctx.calibration.get("corner_motion")
    if path is None:
        return
    if not FIELDS.keys().isdisjoint(stage.control.d):
        raise ValueError("Duplicate corner calibration")
    with np.load(path, allow_pickle=False) as data:
        if not FIELDS.keys() <= set(data.files):
            raise ValueError("Incomplete corner calibration")
        for key, digest in actor_hashes(stage.ctx).items():
            if key not in data or data[key].shape != () or str(data[key]) != digest:
                raise ValueError(f"Corner calibration mismatch for {key}")
        fields = {key: data[key] for key in FIELDS}
    validate_corners(fields)
    stage.control.d.update(fields)


def _ease(t):
    v = min(max(t, 0.0), 1.0)
    return v * v * (3.0 - 2.0 * v)


def support(q):
    """Use the old axes at the far edges of the independent lateral and press commands."""
    side = max(abs(q.get("mouth_x", 0.0)), abs(q.get("jaw_x", 0.0)))
    contraction = max(q.get("nose", 0.0), q.get("press", 0.0), q.get("funnel", 0.0))
    return (1.0 - _ease(side / 0.66)) * (1.0 - _ease(contraction / 0.67))


def corner_command(actions, axis, q, jaw, *, closed_only=True):
    """Call on bounded channels, before smoothing signed smile effort.

    The second row constrains interpolation through partially open jaws.
    A closed capture supplies no new evidence at full jaw extension.
    """
    signed = q.get("smile", 0.0)
    if signed >= 0.0 or "corner_depression" not in actions:
        return axis, None
    if max(q.get(k, 0.0) for k in ("pucker", "grit", "snarl")) >= 1.0:
        return axis, None
    mix = _ease(jaw)
    blend = support(q) * (1.0 - mix if closed_only else 1.0)
    if blend <= 0.0:
        return axis, None
    closed, opened = actions["corner_depression"]
    delta = closed + (opened - closed) * mix
    lower = axis.copy()
    # The controller applies jaw attenuation to this complete channel afterwards.
    lower[200:350] = (1.0 - blend) * axis[200:350] + blend * delta / (1.0 - 0.45 * jaw)

    effort = (-signed) ** 3 * (1.0 - 0.65 * jaw)
    for channel in ("pucker", "grit", "snarl", "nose"):
        effort *= 1.0 - q.get(channel, 0.0)
    upper = actions["corner_companion"].copy()
    for i, side in enumerate(("_l", "_r")):
        amount = effort * blend
        for name in ("brow", "wide", "squint"):
            amount *= 1.0 - abs(q.get(name + side, q.get(name, 0.0)))
        upper[100 * i : 100 * (i + 1)] *= amount
    return lower, upper


def add_companion(shape, upper):
    """Apply before the optional muscle channels. Closure does not fade a held brow."""
    if upper is not None:
        shape[:200] = np.clip(shape[:200] + upper, -3.5, 3.5)
    return shape

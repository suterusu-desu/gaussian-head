# SPDX-License-Identifier: MIT
"""Neutral lip volume from calibrated depth in the upright dental frame.

Estimate a smooth static axial offset on the exposed banks. Use one identical
capture-space displacement for all upright poses. The authoring ranges are in
adult dental units; material detail, lip closure and contact QA are separate.
"""

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .deform import digest
from .projection import Rays, project, ramp, sample
from .rig_contact import oral_frame
from .surface import Refinement
from .vermilion import profile, tracks

# Frontal and bilateral near-frontal cameras in the neutral probe sequence.
VIEWS = (0, 5, 6, 22, 23)
STEP = 0.125
X, Y = np.meshgrid(np.arange(-30, 30 + STEP, STEP), np.arange(-19, 21 + STEP, STEP))


def _front(points, triangles):
    """First hit in the dental frame, including occluders."""
    origins = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, -90.0)))
    scene = Rays(points, triangles)
    hit, _, distance = scene.cast(origins, np.broadcast_to([0, 0, 1], origins.shape))
    if np.any(hit < 0) or not np.isfinite(distance).all():
        raise ValueError("Incomplete neutral lip surface")
    return distance.reshape(X.shape).astype(float) - 90.0


def _observe(probe, frame, center, unit, front):
    """Intersect dental Z lines with a pinhole depth map near the mesh.

    Updating Z changes the projected pixel for oblique views. Reject samples
    that fail to converge, mix several depths or leave the skin.
    """
    w, k = probe["W"].astype(float), probe["K"].astype(float)
    project(np.zeros((1, 3)), w, k)
    axis = w[2, :3] @ frame.upright_axes
    if axis[2] < 0.7:
        raise ValueError("Expected near-frontal lip camera")
    depth = probe["depth"].astype("f4", copy=False)
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("Invalid lip depth")
    z = front.copy()
    for _ in range(6):
        local = np.column_stack((X.ravel(), Y.ravel(), z.ravel()))
        uv, camera_z, _ = project(frame.from_upright(center + local * unit), w, k)
        observed = sample(depth, uv)
        residual = ((observed - camera_z) / unit).reshape(front.shape)
        z += np.clip(residual / axis[2], -1, 1)
    valid = (observed > 0) & (camera_z > 0) & (abs(residual.ravel()) < 0.1)
    for key in ("alpha", "skin", "sigma"):
        image = probe[key].astype("f4", copy=False)
        if image.shape != depth.shape or not np.isfinite(image).all():
            raise ValueError("Invalid lip confidence map")
        if key == "sigma":
            valid &= sample(image, uv) < 1.1 * unit
            if image.min() < 0:
                raise ValueError("Negative depth spread")
        else:
            valid &= sample(image, uv) > (0.9 if key == "alpha" else 0.8)
    return np.where(valid.reshape(front.shape), z - front, np.nan), axis


def _field(views):
    """Filter the consensus displacement without bleeding unsupported pixels."""
    samples = np.ma.masked_invalid(np.stack(views))
    support = samples.count(axis=0) >= 3
    if support.mean() < 0.5:
        raise ValueError("Insufficient multiview lip coverage")
    median = np.ma.median(samples, axis=0).filled(0.0)
    if np.median(abs(median[support])) > 1.0:
        raise ValueError("Lip observations disagree with the neutral surface")
    # Bound outlying edge residuals before smoothing, not afterwards.
    source = np.where(support, np.clip(median, -0.65, 0.65), 0.0)
    sigma = (0.85 / STEP, 1.1 / STEP)
    weight = gaussian_filter(support.astype(float), sigma)
    low = gaussian_filter(source, sigma) / np.maximum(weight, 0.5)
    return low * ramp((weight - 0.25) / 0.45), float(support.mean())


def _offsets(points, exterior, pair, front, field):
    """Preserve both seam tracks, their immediate neighbors and inner banks."""
    x, y, z = points.T
    mid, _ = profile(points, pair, x)
    height = y - mid[:, 1]
    weight = exterior * ramp((20 - abs(x)) / 6) * ramp((-z - 32) / 8)
    weight *= ramp((abs(height) - 1.35) / 2.1)
    weight *= ramp((17.5 - y) / 3.5) * ramp((y + 14.5) / 3.0)
    weight[np.concatenate(pair)] = 0
    coords = np.stack((y - Y[0, 0], x - X[0, 0])) / STEP
    exposed = map_coordinates(front, coords, order=1, mode="nearest")
    weight *= ramp((2.0 - z + exposed) / 1.5)
    return weight * map_coordinates(field, coords, order=1, mode="nearest")


def solve(surface, cage, frame, oracle):
    """Return a capture-mm displacement and JSON-safe calibration evidence."""
    if not np.array_equal(Refinement(cage, 2).quads, surface.quads):
        raise ValueError("Lip tracks require matching level-two topology")
    center, unit = oral_frame(
        frame.upright(cage.vertices), cage.group("upper_teeth_and_gums") > 0.5
    )
    points = (frame.upright(surface.vertices) - center) / unit
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite neutral geometry")
    pair = tracks(cage, frame)
    front = _front(points, surface.tri)
    views, samples, axes = [], [], []
    for index in VIEWS:
        path = Path(oracle) / f"{index:03d}.npz"
        with np.load(path, allow_pickle=False) as probe:
            delta, axis = _observe(probe, frame, center, unit, front)
        if any(np.linalg.norm(axis - old) < 0.01 for old in axes):
            raise ValueError("Duplicated lip camera")
        valid = np.isfinite(delta)
        if valid.mean() < 0.25:
            raise ValueError("Insufficient lip camera support")
        views.append(
            {"view": index, "sha256": digest(path), "samples": int(valid.sum())}
        )
        samples.append(delta)
        axes.append(axis)
    field, fraction = _field(samples)
    exterior = (surface.group("skin_exterior") > 0.5) & (surface.group("skin") > 0.5)
    shift = _offsets(points, exterior, pair, front, field)
    result = shift[:, None] * frame.upright_axes[:, 2] * unit
    return result, {
        "views": views,
        "support_fraction": fraction,
        "unit_mm": float(unit),
        "peak_mm": float(abs(shift).max() * unit),
        "changed": int(np.count_nonzero(shift)),
    }

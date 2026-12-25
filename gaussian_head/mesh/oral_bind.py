# SPDX-License-Identifier: MIT
"""Calibrate a static interior adjustment on registered, posed depth rays.

The anatomical shape direction is an adult v4 prior. Its strength is fit from
the subject's open jaw. The same rest-space change is added to every sample,
including independent tongue and jaw motion. Strict geometry tests follow.
"""

import numpy as np

from .deform import digest
from .projection import Rays, ramp


def profile(local, upper, lower, tongue):
    """Taper the crowns into the arches and the tongue dorsum into its floor."""
    parts = np.asarray([upper, lower, tongue])
    if (
        parts.shape != (3, len(local))
        or parts.dtype != bool
        or np.any(parts.sum(0) > 1)
        or not np.all(parts.any(1))
        or local.shape != (len(local), 3)
        or not np.isfinite(local).all()
    ):
        raise ValueError("Invalid oral frame or part membership")
    shift = np.zeros_like(local, dtype=float)
    x, y, z = local[tongue].T
    gate = ramp((10.5 - y) / 9.5) * ramp((12 - z) / 26)
    shift[tongue] = np.column_stack((x * 0.12 * gate, -0.5 * gate, -6 * gate))
    x, y, z = local[upper].T
    gate = ramp((-z - 17) / 18) * ramp((y + 18) / 12) * ramp((23 - abs(x)) / 17)
    shift[upper, 1] = 2.25 * gate
    shift[upper, 2] = -1.6 * gate
    _, y, z = local[lower].T
    gate = ramp((-z - 16) / 17) * ramp((18 - y) / 12)
    shift[lower, 1] = 1.1 * gate
    shift[lower, 2] = -0.3 * gate
    return shift


def capture_delta(frame, center, unit, base, strength):
    if not (0 <= strength <= 1 and unit > 0):
        raise ValueError("Invalid oral calibration")
    local = (frame.upright(base.vertices) - center) / unit
    masks = [
        base.group(name) > 0.5
        for name in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue")
    ]
    delta = profile(local, *masks) @ frame.upright_axes.T * (unit * strength)
    if np.any(delta[~np.isin(base.tile, (1006, 1007))]):
        raise ValueError("Bind motion escaped the oral tiles")
    return delta


def scale_tongue(bind, active, scale):
    """Reduce or retract a fitted rest advance without changing any pose delta.

    An open-jaw depth fit alone can overfill the lateral corridor. Retraction
    is opt-in, limited to half the fitted proposal, and affects only the bind.
    The caller must repeat the full contact suite and report the depth cost.
    """
    if (
        bind.shape != (len(active), 3)
        or active.ndim != 1
        or active.dtype != bool
        or not np.any(active)
        or not np.isfinite(bind).all()
        or type(scale) not in (float, int)
        or not -0.5 <= scale <= 1.0
    ):
        raise ValueError("Invalid tongue bind adjustment")
    adjusted = bind.copy()
    adjusted[active] *= scale
    return adjusted


def observations(path):
    # Discard wide mixtures. Dark edges often have apparent depths far
    # behind any visible lip surface and cannot constrain the mouth lining.
    with np.load(path, allow_pickle=False) as f:
        k, w = f["K"].astype(float), f["W"].astype(float)
        mask = (f["oral"] > 0.5) & (f["sigma"] < 1.5) & (f["alpha"] > 0.9)
        depth = f["depth"][mask].astype(float)
    if len(depth) < 128 or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("Insufficient reliable oral depths")
    y, x = np.where(mask)
    sensor = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))])
    origin = -w[:3, :3].T @ w[:3, 3]
    directions = sensor @ np.linalg.inv(k).T @ w[:3, :3]
    return origin, directions, depth


def choose(scores):
    """Give every camera equal influence and prefer the smaller edit at a tie."""
    a = np.asarray(scores, dtype=float)
    if (
        a.ndim != 2
        or a.shape[0] < 2
        or a.shape[1] < 3
        or not np.isfinite(a).all()
        or (a < 0).any()
    ):
        raise ValueError("Missing multiview oral support")
    improved = (a < a[0]).sum(1) > a.shape[1] / 2
    loss = np.where(improved, a.mean(1), np.inf)
    loss[0] = a[0].mean()
    return int(np.argmin(loss))


def calibrate(oracle, jaw, tri, delta):
    """Score an identical set of rays, including misses, at each proposal."""
    views = [0, 1, 2, 9, 12]
    paths = [oracle / "jaw" / f"{i:03}.npz" for i in views]
    samples = [observations(path) for path in paths]
    levels = np.linspace(0, 1, 5)
    scores = []
    for strength in levels:
        rays = Rays(jaw + strength * delta, tri)
        row = []
        for origin, directions, target in samples:
            hit, _, depth = rays.cast(
                np.broadcast_to(origin, directions.shape), directions
            )
            residual = np.where(hit >= 0, abs(depth - target), 25.0)
            row.append(float(np.minimum(residual, 25.0).mean()))
        scores.append(row)
    selected = choose(scores)
    return {
        "views": views,
        "input_sha256": [digest(p) for p in paths],
        "rays": [len(s[2]) for s in samples],
        "depth_loss_cap_mm": 25.0,
        "strengths": levels.tolist(),
        "mae_mm": scores,
        "strength": float(levels[selected]),
    }

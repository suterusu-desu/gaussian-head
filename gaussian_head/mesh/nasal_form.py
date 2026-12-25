# SPDX-License-Identifier: MIT
"""Fit compact nose relief from neutral GNM probes, in capture millimetres.

Apply the returned bind vector once to each corresponding L2 pose. Recheck
orientation, intersections and strand supports on the resulting assembly.
"""

import numpy as np
from scipy.spatial import cKDTree

from .alar import volume
from .deform import digest
from .projection import Rays, interpolate, project, ramp
from .rig_contact import oral_frame
from .rig_scalp import orientation_check
from .surface import normals, unit


def _domain(surface, frame, scale):
    # Anatomical frame and normalized dimensions follow the registered cage.
    skin = (surface.tile == 1001) & (surface.group("skin_exterior") > 0.98)
    nose = surface.group("nose_region")
    for key in (
        "mouth_sock",
        "upper_lip",
        "lower_lip",
        "eye_sockets",
        "eyelid_thickness",
    ):
        skin &= surface.group(key) == 0
    candidates = np.flatnonzero(skin & (nose > 0.5))
    if not len(candidates):
        raise ValueError("Missing nasal exterior")
    upright = frame.upright(surface.vertices)
    apex = candidates[upright[candidates, 2].argmin()]
    local = (upright - upright[apex]) / scale
    x, y, z = local.T
    # Leave the apex, lateral wing width, cavity floor and sill anchored.
    weight = (
        skin
        * ramp(nose)
        * ramp((11 - abs(x)) / 4)
        * ramp((y + 19) / 6)
        * ramp((8 - y) / 4)
        * ramp((11 - z) / 4)
        * ramp((np.linalg.norm(local, axis=1) - 1.25) / 2)
    )
    # A hard cut at the skin mask can invert short edges when the jaw opens.
    # Fade in 3D so that nearby protected folds on either bank stay fixed.
    if (~skin).any():
        ids = np.flatnonzero(weight > 0)
        separation, _ = cKDTree(local[~skin]).query(local[ids])
        weight[ids] *= ramp(separation / 2.25)
    if not weight.any():
        raise ValueError("Empty nasal relief domain")
    return weight, int(apex)


def _observe(file, patch, scale, rays, tri, vertices, normal):
    """Cast a common pixel-centre lattice through the whole head for visibility."""
    with np.load(file, allow_pickle=False) as data:
        W, K = data["W"].astype(float), data["K"].astype(float)
        xy, depth, _ = project(patch, W, K)
        density = scale * K[0, 0] / np.median(depth)
        if depth.min() <= 0 or not 1 <= density <= 40:
            raise ValueError("Unsupported nasal camera")
        # Roughly 0.6 mm sample spacing. Keep the grid tied to sensor pixels.
        stride = max(1, round(0.6 * density))
        pad = 4 * density
        lo = np.floor(xy.min(0) - pad)
        hi = np.ceil(xy.max(0) + pad)
        image = data["depth"]
        if image.ndim != 2 or np.any(lo < 0) or np.any(hi > image.shape[::-1]):
            raise ValueError("Nasal patch outside probe")
        grid = [np.arange(stride // 2, n, stride) for n in image.shape]
        y, x = np.meshgrid(
            grid[0][(grid[0] >= lo[1]) & (grid[0] < hi[1])],
            grid[1][(grid[1] >= lo[0]) & (grid[1] < hi[0])],
            indexing="ij",
        )
        x, y = x.ravel(), y.ravel()

        def select(key):
            channel = image if key == "depth" else data[key]
            if channel.shape != image.shape:
                raise ValueError("Inconsistent probe extent")
            values = channel[y, x].astype(float)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite probe samples")
            return values

        target, sigma = select("depth"), select("sigma")
        keep = (
            (target > 0)
            & (sigma >= 0)
            & (sigma < scale)
            & (select("alpha") > 0.8)
            & (select("skin") > 0.60)
            & (select("hair") < 0.23)
        )
    origin = -W[:3, :3].T @ W[:3, 3]
    pixels = np.c_[x[keep] + 0.5, y[keep] + 0.5, np.ones(keep.sum())]
    if not len(pixels):
        raise ValueError("Missing reliable skin samples")
    directions = pixels @ np.linalg.inv(K).T @ W[:3, :3]
    face, bary, _ = rays.cast(np.broadcast_to(origin, directions.shape), directions)
    hit = face >= 0
    idx = tri[face[hit]]
    p = interpolate(vertices, idx, bary[hit])
    n = unit(interpolate(normal, idx, bary[hit]))
    # Rays have unit camera-Z, so this converts axial error to normal relief.
    incidence = -(directions[hit] * n).sum(1)
    r = (p @ W[2, :3] + W[2, 3] - target[keep][hit]) * incidence / scale
    support = incidence**2 / (1 + (sigma[keep][hit] / scale) ** 2)
    return origin, np.column_stack((p / scale, n, r, support))[incidence > 0.35]


def _estimate(points, normal, samples, camera):
    """Bound the same-sheet robust displacement before the anatomical taper."""
    tree = cKDTree(samples[:, :3])
    output = np.zeros(len(points))
    supported = 0
    for i, point in enumerate(points):
        ids = np.asarray(tree.query_ball_point(point, 3.3), dtype=int)
        if not len(ids):
            continue
        values = samples[ids]
        distance2 = np.sum((values[:, :3] - point) ** 2, axis=1)
        aligned = ramp((values[:, 3:6] @ normal[i] - 0.55) / 0.45)
        weight = values[:, 7] * aligned * np.exp(-0.5 * distance2 / 1.2**2)
        if len(np.unique(camera[ids][weight > 0])) < 2:
            continue
        supported += 1
        estimate = 0.0
        for _ in range(4):
            w = weight / (1 + ((values[:, 6] - estimate) / 0.40) ** 2)
            estimate = np.dot(values[:, 6], w) / max(0.01, w.sum())
        output[i] = 0.78 * np.clip(estimate, -0.46, 0.46) * ramp(w.sum() / 4)
    if not supported:
        raise ValueError("No multiview nasal support")
    return output, supported


def solve(surface, cage, frame, oracle):
    """Return a capture-space bind offset and JSON-safe provenance for the fit."""
    _, scale = oral_frame(
        frame.upright(cage.vertices), cage.group("upper_teeth_and_gums") > 0.5
    )
    weight, apex = _domain(surface, frame, scale)
    active = np.flatnonzero(weight > 0)
    v, tri = surface.vertices, surface.tri
    normal = normals(v, tri)
    rays = Rays(v, tri)
    inputs, counts, origins, samples = {}, {}, [], []
    # Frontal, paired three-quarter and paired vertical probes of the orbit.
    for i in (0, 1, 2, 9, 12):
        file = oracle / f"{i:03}.npz"
        origin, data = _observe(file, v[active], scale, rays, tri, v, normal)
        if any(np.allclose(origin, other) for other in origins):
            raise ValueError("Repeated probe centre")
        origins.append(origin)
        samples.append(data)
        inputs[str(file.resolve())] = digest(file)
        counts[file.name] = len(data)
    camera = np.repeat(np.arange(len(samples)), [len(x) for x in samples])
    amount, supported = _estimate(
        v[active] / scale, normal[active], np.vstack(samples), camera
    )
    delta = np.zeros_like(v, dtype=float)
    delta[active] = amount[:, None] * normal[active]
    # Even a smooth height field can fold a sharply curved rim. Blur the
    # displacement vectors before tapering to the fixed anatomical boundary.
    points = (v - v[apex]) / scale
    delta = scale * (volume((active, None, weight[active]), points, delta) - points)
    if not np.isfinite(delta).all():
        raise ValueError("Invalid nasal relief")
    if delta.any():
        orientation_check(v, v + delta, tri)
    return delta, {
        "inputs": inputs,
        "samples": counts,
        "unit_mm": float(scale),
        "apex": apex,
        "supported": supported,
        "changed": int(np.any(delta, axis=1).sum()),
        "peak_mm": float(np.linalg.norm(delta, axis=1).max()),
    }

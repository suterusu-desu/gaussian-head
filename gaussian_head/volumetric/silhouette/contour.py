# SPDX-License-Identifier: MIT
"""Fit directional support from paired photographs and calibrated ellipses.

A center-only visual hull is insufficient for a tilted ellipse. Estimate
the standard deviation along the nearest image contour using the local
projection derivative. The residual has pixel units. Solve for a smooth,
bounded transition between witnessed foreground and observed free space.
"""

from __future__ import annotations

import numpy as np

from ..train.backing import plate_color
from . import cubic


def signed_distance(photo, composite, background):
    import cv2

    delta = photo.astype(np.float32) - composite.astype(np.float32)
    gap = (plate_color(photo) - background) * 255.0
    transmission = np.einsum("ijk,k->ij", delta, gap) / np.square(gap).sum()
    mask = cv2.morphologyEx(
        np.uint8(transmission > 0.85), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    if not mask.any() or mask.all():
        raise ValueError("Expected a visible foreground and background in each orbit")
    outside = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    return cv2.GaussianBlur(outside - inside, (5, 5), 0.75)


def distance_and_radius(x, axes, projection, dist):
    """First-order ellipse extent in the direction of increasing distance."""
    h, w = dist.shape
    homogeneous = x @ projection[:, :3].T + projection[:, 3]
    depth = homogeneous[:, 2:]
    if (depth < 1.0).any() or not np.isfinite(homogeneous).all():
        raise ValueError("Unexpected observation behind the orbit camera")
    uv = homogeneous[:, :2] / depth
    xx, yy = np.floor(uv).astype(np.int32).T
    u, v = xx.clip(1, w - 2), yy.clip(1, h - 2)
    gx = (dist[v, u + 1] - dist[v, u - 1]) * 0.5
    gy = (dist[v + 1, u] - dist[v - 1, u]) * 0.5
    dz = -gx * uv[:, 0] - gy * uv[:, 1]
    world = np.stack((gx, gy, dz), 1) @ projection[:, :3] / depth
    sigma = np.linalg.norm((world[:, None] @ axes).squeeze(1), axis=1)
    distance = dist[v, u] + gx * (uv[:, 0] - u - 0.5) + gy * (uv[:, 1] - v - 0.5)
    valid = (u == xx) & (v == yy)
    # The unphotographed part of a sensor supplies no negative evidence.
    return np.where(valid, distance, np.nan), sigma


def lobe(x, camera_centers, distance, radius):
    """Robust ridge estimate with one-sided bounds beyond the narrow transition."""
    ray = camera_centers[None] - x[:, None]
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    D = np.stack((np.ones_like(ray[..., 0]), *cubic(*ray.transpose(2, 0, 1))), -1)
    free = distance + np.minimum(0.90 * radius, 8.0) - 0.93
    observed = np.isfinite(free)
    free = np.where(observed, free, 0.0)
    y = np.clip(free / 1.45, -1.0, 1.0)
    w = observed * (0.24 + 0.76 * np.abs(y)) * (1.0 + 1.8 * np.clip(free / 6.0, 0.0, 1.0))
    penalty = np.diag(np.float32([0.5] + [1.0] * 3 + [4.0] * 7 + [6.0] * 5)) * 0.009
    base = np.float32([-1.3] + [0.0] * 15)
    lhs = D.transpose(0, 2, 1) * w[:, None]
    fit = np.broadcast_to(base, (len(x), 16)).copy()
    for iteration in range(9):
        score = (D @ fit[:, :, None]).squeeze(-1)
        active = (np.abs(y) < 0.999) | (score * y < 1.0)
        R = lhs * (0.003 + 0.997 * active.astype(np.float32))[:, None]
        A = R @ D + penalty
        goal = R @ y[:, :, None] + (penalty @ base)[None, :, None]
        optimum = np.linalg.solve(A, goal).squeeze(-1)
        fit += (0.82 if iteration < 4 else 0.53) * (optimum - fit)
    if not np.isfinite(fit).all():
        raise ValueError("Nonfinite contour lobe")
    return fit


def fit(field, attachment, W, K, photos, composites, ids, background):
    from scipy.spatial.transform import Rotation

    # GNM root influence locates the transition into the body, including
    # the hair hanging over the nape. No screen rectangle is used.
    idx = np.flatnonzero((field["part"] == 1) & (attachment > 0.019))
    if not len(idx):
        return dict(terminal=idx, coefficients=np.zeros((0, 16), "f"), peak=np.zeros(0, "f"))
    x, q, s = (field[key][idx] for key in ("x", "q", "s"))
    axes = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix().astype("f") * s[:, None, :]
    observations = np.empty((2, len(idx), len(ids)), dtype=np.float32)
    for j, i in enumerate(ids):
        d = signed_distance(photos[i], composites[i], background)
        observations[:, :, j] = distance_and_radius(x, axes, K[i] @ W[i, :3], d)
    margin = observations[0] + np.minimum(1.1 * observations[1], 9.0)
    peak = np.max(np.where(np.isfinite(margin), margin, -np.inf), 1)
    eligible = np.flatnonzero(
        (np.sum(margin > 1.5, 1) >= 2) & (peak > 2.0)
        & ((attachment[idx] > 0.23) | (peak > 8.0))
    )
    cam = -np.einsum("bji,bj->bi", W[ids, :3, :3], W[ids, :3, 3])
    weights = np.zeros((len(eligible), 16), "f")
    for i in range(0, len(eligible), 512):
        batch = eligible[i:i + 512]
        weights[i:i + len(batch)] = lobe(x[batch], cam, observations[0, batch], observations[1, batch])
    return dict(terminal=idx[eligible], coefficients=weights, peak=peak[eligible])

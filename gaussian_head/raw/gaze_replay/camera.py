# SPDX-License-Identifier: MIT
"""Anchor-preserving rigid head motion between measured gaze fixations."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.spatial.transform import Rotation

from ..tracking import samples


def gaps(row, check):
    """Only span skipped fixations. A normal gap between 8 Hz samples stays untouched."""
    frame = np.flatnonzero(row >= 0)
    if (row.shape != (240,) or row.dtype.kind != "i" or check.shape != row.shape or check.dtype != bool
            or len(frame) < 5 or frame[0] != 0 or frame[-1] != 239 or not np.isin(frame, samples(240)).all()
            or (row < -1).any() or np.any(np.diff(row[frame]) != 1) or np.any(check & (row < 0))):
        raise ValueError("Expected a complete clock of measured gaze fixations")
    step = int(np.median(np.diff(samples(240))))
    result = [(int(a), int(b)) for a, b in pairwise(frame) if b - a > step]
    if not result:
        raise ValueError("No missing gaze transitions")
    return result


def project(vertices, w, k):
    p = vertices @ w[:3, :3].T + w[:3, 3]
    if (p[:, 2] <= 0).any():
        raise ValueError("Landmark behind camera")
    return p[:, :2] * k.diagonal()[:2] / p[:, 2:] + k[:2, 2] - 0.5


def _warp(vertices, w, delta):
    rotation = Rotation.from_rotvec(delta[:3]).as_matrix()
    center = w[:3, :3] @ vertices.mean(0) + w[:3, 3]
    updated = w.copy()
    updated[:3, :3] = rotation @ w[:3, :3]
    updated[:3, 3] = rotation @ (w[:3, 3] - center) + center + delta[3:]
    return updated


def _align(w, k, vertices, xy, sigma):
    """Joint robust perspective fit. Interpolate the endpoint registration bias."""
    length = len(w)
    n = length - 2
    residual = xy - np.stack([project(x, t, q) for x, t, q in zip(vertices, w, k)])
    target = xy - np.linspace(residual[0], residual[-1], length)
    # Rotation in radians around the landmark centroid, translation in millimetres.
    units = np.array([0.043, 0.044, 0.020, 3.4, 3.4, 14.0])
    motion = np.zeros((n, 6))
    acc = np.diff(np.eye(length), 2, axis=0)[:, 1:-1]
    penalty = np.kron(np.eye(n) + 6.0 * acc.T @ acc, np.eye(6))
    for _ in range(4):
        h = penalty.copy()
        rhs = np.zeros(6 * n)
        for j, i in enumerate(range(1, length - 1)):
            delta = motion[j] * units
            v = vertices[i]
            y = project(v, _warp(v, w[i], delta), k[i])
            jac = np.stack([
                project(v, _warp(v, w[i], delta + step), k[i]) - y for step in np.diag(units * 0.001)
            ], -1) * 1000.0
            error = target[i] - y
            weight = 1.0 / (1.0 + (sigma[i] / 1.7)**2) / np.sqrt(1.0 + (error * error).sum(1) / 2.5)
            weight *= 20.0 / max(weight.sum(), 6.0)
            mat = jac.reshape(-1, 6)
            adjoint = mat.T * np.repeat(weight, 2)
            block = slice(6 * j, 6 * (j + 1))
            h[block, block] += adjoint @ mat
            rhs[block] = adjoint @ (error.ravel() + mat @ motion[j])
        motion = np.linalg.solve(h, rhs).reshape(n, 6)
    for j, i in enumerate(range(1, length - 1)):
        w[i] = _warp(vertices[i], w[i], motion[j] * units)


def _join(w, center, xy, a, b):
    """Match the neighboring tangents most strongly on a stationary head.

    Penalize acceleration in a chart centered on the first fixation. The two
    anchors and both exterior samples supply boundary conditions, never unknowns.
    """
    if a == 0 or b == len(w) - 1:
        return
    window = np.arange(a - 1, b + 2)
    rotation = w[window, :3, :3]
    origin = rotation @ center + w[window, :3, 3]
    vec = Rotation.from_matrix(rotation @ w[a, :3, :3].T).as_rotvec()
    curve = np.column_stack([origin, vec])
    speed = np.linalg.norm(np.median(np.diff(xy[window], axis=0), axis=1), axis=-1)
    ends = np.array([speed[1:3].mean(), speed[-3:-1].mean()])
    acc = np.diff(np.eye(len(curve)), 2, axis=0)
    weight = np.full(len(acc), 4.0)
    weight[[0, -1]] = 0.25 + 15.0 / (1.0 + (ends / 0.3)**2)
    interior = acc[:, 2:-2]
    adjoint = interior.T * weight
    change = np.linalg.solve(np.eye(b - a - 1) + adjoint @ interior, -adjoint @ acc @ curve)
    pose = curve[2:-2] + change
    w[a+1:b, :3, :3] = Rotation.from_rotvec(pose[:, 3:]).as_matrix() @ w[a, :3, :3]
    w[a+1:b, :3, 3] = pose[:, :3] - w[a+1:b, :3, :3] @ center


def camera(rest, basis, groups, shot, observations, intervals):
    regions = ("nose_region", "forehead_region", "left_temple_region", "right_temple_region",
               "left_zygomatic_region", "right_zygomatic_region")
    lm = observations["lm"]
    stable = (groups["skin_exterior"] & np.logical_or.reduce([groups[k] for k in regions]))[lm]
    if stable.sum() < 40:
        raise ValueError("Insufficient rigid skin support")
    xy = observations["xy"][:, stable]
    sigma = observations["sigma"][:, stable]
    if np.any((sigma < 8.5).sum(1) < 40):
        raise ValueError("Unreliable rigid skin observations")
    anchors = rest[lm[stable]]
    offsets = shot.e @ basis[:, lm[stable]].reshape(383, -1)
    points = anchors.astype(float) + offsets.reshape(len(xy), -1, 3)
    w = shot.W.astype(float)
    for a, b in intervals:
        s = slice(a, b + 1)
        _align(w[s], shot.K[s], points[s], xy[s], sigma[s])
    result = w.astype(shot.W.dtype)
    for a, b in intervals:
        _join(result, anchors.mean(0), xy, a, b)
    return result

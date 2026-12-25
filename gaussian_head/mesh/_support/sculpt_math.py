"""Triangle UV metric and tangent basis helpers."""

import numpy as np


def uv_metric(xyz, tri, uv, size):
    """Return |dP/du| and components of dP/dv in the per-face T,B basis."""
    duv = np.diff(uv.astype(float), axis=1) * size
    edges = np.diff(xyz[tri].astype(float), axis=1)
    valid = abs(np.linalg.det(duv)) > 1e-8
    frame = np.zeros((len(tri), 2, 3))
    frame[valid] = np.linalg.solve(duv[valid], edges[valid])
    u, v = frame.transpose(1, 0, 2)
    length = np.linalg.norm(u, axis=1)
    along = np.sum(u * v, axis=1) / np.maximum(length, 1e-8)
    across = np.sqrt(np.maximum(0, np.sum(v * v, axis=1) - along**2))
    return np.column_stack((length, along, across)).astype("f4")


def tangent(gx, gy, metric):
    """Image rows run down. The normal map uses increasing V and UV handedness."""
    u, s, v = metric.T
    x = -gx / np.maximum(u, 1e-6)
    y = (gy - s * x) / np.maximum(v, 1e-6)
    xy = np.column_stack([x, y])
    xy *= np.minimum(1.0, 0.38 / np.maximum(np.linalg.norm(xy, axis=1), 1e-8))[:, None]
    xyz = np.column_stack([xy, np.ones(len(xy), dtype=xy.dtype)])
    return xyz / np.linalg.norm(xyz, axis=1)[:, None]


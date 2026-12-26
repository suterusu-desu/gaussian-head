# SPDX-License-Identifier: MIT
"""Lift the measured lid curves onto a bound Gaussian carrier at load time."""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.nn import functional as F


def dot(a, b):
    return (a * b).sum(-1)


def mul(a, b):
    return (a @ b[..., None]).squeeze(-1)


def axis(p):
    return F.normalize(p[:, 20] - p[:, 18:20].mean(1), dim=1)


def view_planes(v, W):
    center = v[:, 18:20].mean(1)
    camera = -W[:3, :3].T @ W[:3, 3]
    z = F.normalize(center - camera, dim=1)
    x = F.normalize(torch.stack([z[:, 2], z[:, 0] * 0.0, -z[:, 0]], 1), dim=1)
    y = torch.cross(z, x, dim=1)
    return center, torch.stack([x, y, z], 1)


def opened(d, R, r):
    # Area fraction of a translated pigmented core outside the neutral limbus.
    # Saturate the analytic overlap only after comparing with its limb crossing.
    d = d.clamp_min(1.0e-5)
    a = (d.square() + r.square() - R.square()) / (2.0 * d * r)
    b = (d.square() + R.square() - r.square()) / (2.0 * d * R)

    def segment(z):
        z = z.clamp(-1.0, 1.0)
        return torch.acos(z) - z * torch.sqrt((1.0 - z.square()).clamp_min(0.0))

    overlap = segment(a) + (R / r).square() * segment(b)
    novelty = 1.0 - overlap / torch.pi
    novelty = torch.where(d <= R - r, 0.0, novelty)
    return torch.where(d >= R + r, 1.0, novelty).clamp(0.0, 1.0)


def nodes(q, row):
    r = q[:18].reshape(2, 9, 3)
    center = q[18:20].mean(0)
    span = r[0, -1, 0] - r[0, 0, 0]
    if abs(span) < 1.0e-5:
        raise ValueError("Degenerate eye rim")
    u = (r[:, :, 0] - r[0, 0, 0]) / span
    shift = np.zeros_like(r)
    shift[:, :, 0] = row[0] + u * (row[1] - row[0])
    for j in [0, 1]:
        shift[j, :, 1] = np.interp(u[j], np.linspace(0.10, 0.90, 5), row[2 + 5 * j : 7 + 5 * j])
    # The margins have a common attachment at either end.
    shift[:, [0, 8], 1] = shift[:, [0, 8], 1].mean(0)
    axis = r - center
    tangent = -(axis[:, :, :2] * shift[:, :, :2]).sum(2) / np.minimum(-5.0, axis[:, :, 2])
    shift[:, :, 2] = np.tanh(tangent / 1.2) * 1.2
    return shift.reshape(18, 3)


def spatial(x, rim, side, offset):
    # A 3D radial basis produces a smooth field on the original GNM support.
    # Its exact gradient supplies a single incremental congruence of the
    # existing covariance. The two directions share all fitted parameters.
    result = []
    for direction in [0, 1]:
        delta = np.empty((len(x), 3))
        grad = np.empty((len(x), 3, 3))
        for k in [0, 1]:
            j = side == k
            t = rim[k, :18]
            target = offset[direction + 1, k]
            h = 4.5
            mat = np.exp(-0.5 * cdist(t, t, "sqeuclidean") / h**2)
            coeff = np.linalg.solve(mat + 0.10 * np.eye(len(t)), target)
            w = np.exp(-0.5 * cdist(x[j], t, "sqeuclidean") / h**2)
            ds = w @ coeff
            dg = -(w[:, :, None] * (x[j, None, :] - t[None])) / (h * h)
            grad[j] = np.einsum("nkm,ka->nam", dg, coeff)
            delta[j] = ds
        # A single scalar limit retains consistency of D and its Jacobian.
        norm = np.linalg.svd(grad, compute_uv=False)[:, 0].max()
        cap = min(1.0, 0.5 / max(0.001, norm))
        result.append(np.c_[delta, grad.reshape(len(x), 9)] * cap)
    return np.stack(result).astype("f")


def curve_offsets(rest, baseline, response):
    offsets = []
    for mode in ["rest", "negative", "positive"]:
        pair = []
        for k in [0, 1]:
            if mode == "rest":
                row = baseline[k].copy()
            elif mode == "positive":
                row = response[k].copy()
            else:
                item = response[1 - k]
                row = np.r_[-item[1], -item[0], item[2:7][::-1], item[7:][::-1]]
            pair.append(nodes(rest[k], row))
        offsets.append(np.stack(pair))
    return np.stack(offsets).astype("f")

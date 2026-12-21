# SPDX-License-Identifier: MIT
"""CPU solve of the native field's transmittance-weighted diffuse Jacobian."""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix

from ...optics import material_radiance
from ...oral_field.optical import Optical, project
from .anatomy import controls
from .archive import as_arrays
from .runtime import Gaze


def witnesses(valid, n, scale, count=9):
    """Farthest sampling over measured excursion and time within the admitted interval."""
    ids = np.flatnonzero(valid)
    if n.shape != (len(ids), 3):
        raise ValueError("Invalid aligned gaze track")
    p = n[:, :2] / scale
    use = (np.abs(p[:, 0]) > 0.4) & (p[:, 1] > 0.4)
    ids, p = ids[use], p[use]
    if len(ids) < 6:
        raise ValueError("Insufficient off-axis color witnesses")
    q = np.c_[p, (ids - ids.min()) / max(1, np.ptp(ids))]
    selected = [int(np.argmax(np.linalg.norm(p, axis=1)))]
    distance = np.full(len(q), np.inf)
    while len(selected) < min(count, len(q)):
        distance = np.minimum(distance, np.sum((q - q[selected[-1]]) ** 2, axis=1))
        selected.append(int(np.argmax(distance)))
    return np.sort(ids[selected])


def tiles(G, roles, shape, step=144):
    """Conservative 3.36-sigma cull matching oral_field/rays.cpp.

    Skip only tiles with identically zero derivative. Every foreground
    occluder still contributes to the transmittance of an active ray.
    """
    h, w = shape
    radius = np.sqrt(G[:, [2, 4]].clip(0.0)) * 3.36 + 1.0
    lo, hi = G[:, :2] - radius, G[:, :2] + radius
    for y in range(0, h, step):
        rows = (hi[:, 1] >= y) & (lo[:, 1] < y + step) & (G[:, 6] >= 1 / 255.0)
        for x in range(0, w, step):
            ids = np.flatnonzero(rows & (hi[:, 0] >= x) & (lo[:, 0] < x + step))
            if not np.any(roles[ids] >= 0):
                continue
            values = G[ids].copy()
            values[:, :2] -= (x, y)
            yield x, y, (min(step, h - y), min(step, w - x)), values, roles[ids]


def extract(optical, stage, model, study, i, roles):
    if not study.valid[i]:
        raise ValueError("Invalid training exposure")
    buffers = []
    model.design = lambda a, b: buffers.append((a.numpy(), b.numpy()))
    W, K = study.W[i], study.K[i]
    stage.load(*controls(stage, study.gaze[i]), W)
    try:
        field = stage.net.field(stage.e, stage.g, stage.W, fade=stage.fade)[0]
    finally:
        model.design = None
    ((G, S),) = buffers
    globe = len(G)
    params, spectrum, weights = stage.net.reflection.packet
    rgb = study.rgb[i]
    splats = project(*(v.numpy() for v in field), W, K, (0, 0), float(stage.A.eps))
    values = []
    for x, y, shape, tile, indices in tiles(splats, roles, rgb.shape[:2]):
        h, w = shape
        diffuse, _, hits = optical.integrate(tile, stage.A.bg.numpy(), shape, gradient=True)
        site, pixel = hits[:, :2].view(np.int32).T
        mass = hits[:, 3]
        col = indices[site]
        valid = col >= 0
        if not valid.any():
            continue
        H = csr_matrix((mass[valid], (pixel[valid], col[valid])), shape=(w * h, len(G) + len(S)))
        eye = H[:, :globe]
        transport = (eye @ weights.numpy()).reshape(h, w, 2)
        intrinsic = torch.from_numpy(K.copy())
        intrinsic[:2, 2] -= intrinsic.new_tensor([x, y])
        glint = material_radiance(torch.from_numpy(transport), stage.W, intrinsic, params, spectrum).numpy()
        source = rgb[y : y + h, x : x + w].reshape(-1, 3).astype(float) / 255.0
        teacher = np.clip(diffuse + glint, 0.0, 1.0).reshape(-1, 3)
        J = np.c_[eye @ G, H[:, globe:] @ S]
        keep = np.linalg.norm(J, axis=1) > 0.025
        keep &= np.bincount(pixel, weights=mass, minlength=h * w) > 0.92
        keep &= (source @ [0.299, 0.587, 0.114] < 0.96) & (glint.reshape(-1, 3).mean(1) <= 0.035)
        if keep.any():
            values.append((J[keep], (source - teacher)[keep]))
    if not values:
        return None
    return tuple(np.concatenate(items) for items in zip(*values))


def solve(A, d, penalty):
    # Keep the 93 modes shared across eyes and exposures. Limit outliers due
    # to moving lashes or a small camera residual with a smooth robust weight.
    w = np.ones(len(A))
    for _ in range(12):
        M = w[:, None] * A
        B = np.linalg.solve(A.T @ M + penalty * np.eye(A.shape[1]), M.T @ d)
        e = A @ B - d
        w = 1.0 / np.sqrt(1.0 + (e**2).sum(1) / 0.085**2)
    return B


def regularized(data):
    if len(data) < 5:
        raise ValueError("At least five independent, visible exposures required")
    A, d = (np.concatenate(v).astype(float) for v in zip(*data))
    scale = np.sum(A * A) / A.shape[1]
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Unresolved optical Jacobian")
    scores = []
    for ridge in (0.015, 0.05, 0.15, 0.45, 1.35):
        residual = []
        for held in np.array_split(np.arange(len(data)), 3):
            train = [v for i, v in enumerate(data) if i not in held]
            a, b = (np.concatenate(v).astype(float) for v in zip(*train))
            B = solve(a, b, ridge * scale)
            residual.extend(data[i][0] @ B - data[i][1] for i in held)
        scores.append((float(np.abs(np.concatenate(residual)).mean()), ridge))
    error, ridge = min(scores)
    if error >= np.abs(d).mean():
        raise ValueError("Held training windows do not support a diffuse adjustment")
    return solve(A, d, ridge * scale), {
        "ridge": ridge,
        "fit_rays": len(d),
        "prefix_error": error,
        "prefix_before": float(np.abs(d).mean()),
    }


@torch.no_grad()
def calibrate(stage, study, n, values, cache, *, chief_ray=False):
    data = as_arrays(dict(**values, light=np.zeros((57, 3)), wet=np.zeros((36, 3))))
    model = Gaze(stage.net, data, chief_ray=chief_ray)
    ids = witnesses(study.valid, n, values["scale"])
    roles = np.full(len(stage.A.x), -1, np.int32)
    roles[model.all_idx.numpy()] = np.arange(len(model.all_idx))
    optical = Optical(cache)
    records = []
    retained = []
    handles = model.bind(stage)
    stage.net.ocular = model
    try:
        for i in ids:
            record = extract(optical, stage, model, study, i, roles)
            if record is not None and len(record[0]) >= 64:
                records.append(record)
                retained.append(int(i))
    finally:
        del stage.net.ocular
        for handle in handles:
            handle.remove()
    coeffs, log = regularized(records)
    return {"light": coeffs[:57], "wet": coeffs[57:]}, dict(color_samples=retained, **log)

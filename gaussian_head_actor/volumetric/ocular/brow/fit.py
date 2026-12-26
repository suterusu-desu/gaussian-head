# SPDX-License-Identifier: MIT
"""Robust CPU fit of bounded diffuse coefficients on the transported brow tissue."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ...oral_field.optical import Optical, project
from ..gaze.anatomy import controls
from ..gaze.fit import tiles
from .runtime import Response, material_basis

Y = np.array([0.299, 0.587, 0.114], "f")
LIMIT = 0.18


def _pixels(stage, raster, field, W, K, rgb, ids):
    """Integrate the full field along all affected rays, including foreground hair and folds."""
    roles = np.full(len(stage.A.x), -1, np.int32)
    roles[ids] = np.arange(len(ids))
    splats = project(*(v.numpy() for v in field), W, K, (0, 0), float(stage.A.eps))
    source = []
    prediction = []
    terms = []
    for x, y, shape, tile, index in tiles(splats, roles, rgb.shape[:2]):
        h, w = shape
        diffuse, _, hits = raster.integrate(tile, stage.A.bg.numpy(), shape, gradient=True)
        site, pixel = hits[:, :2].view(np.int32).T
        col = index[site]
        active = col >= 0
        if not active.any():
            continue
        M = sparse.csr_matrix((hits[active, 3], (pixel[active], col[active])), shape=(h * w, len(ids)))
        keep = np.asarray(M.sum(1)).reshape(-1) > 0.04
        if keep.any():
            source.append(rgb[y : y + h, x : x + w].reshape(-1, 3)[keep].astype("f") / 255.0)
            prediction.append(diffuse.reshape(-1, 3)[keep])
            terms.append(M[keep])
    if not terms:
        raise ValueError("No visible brow support")
    return sparse.vstack(terms, format="csr"), np.concatenate(source), np.concatenate(prediction)


def _extract(stage, raster, study, i, carrier):
    if not study.valid[i]:
        raise ValueError("Invalid training exposure")
    W, K = study.W[i], study.K[i]
    stage.load(*controls(stage, study.gaze[i]), W)
    field = stage.net.field(stage.e, stage.g, stage.W, fade=stage.fade)[0]
    ids = carrier.f.ids.numpy()
    M, rgb, initial = _pixels(stage, raster, field, W, K, study.rgb[i], ids)
    return M, rgb, initial, field[3][ids].numpy(), carrier.weight.numpy(), float(carrier.amount)


def _shoulder(color, high, width):
    y = color @ Y
    d = np.maximum(y - high, 0.0)
    shoulder = d / np.sqrt(1.0 + (d / width) ** 2)
    return color * ((shoulder - d) / np.maximum(y, 0.01))[:, None]


def _solve(groups, ridge):
    K = np.zeros((groups[0][0].shape[1], 3), "f")
    for _ in range(4):
        H = np.eye(len(K)) * ridge
        b = np.zeros_like(K)
        for A, goal, weight in groups:
            err = np.sqrt(((A @ K - goal) ** 2).mean(1, keepdims=True))
            robust = weight / np.sqrt(1.0 + (err / 0.08) ** 2)
            H += (A.T @ A.multiply(robust)).toarray()
            b += A.T @ (goal * robust)
        K = np.linalg.solve(H, b).astype("f")
    return K


def _estimate(groups):
    if len(groups) < 6:
        raise ValueError("Insufficient independent brow exposures")
    mid = len(groups) // 2
    checks = []
    for lam in (1.0, 8.0, 64.0):
        residuals = []
        for train, held in [(groups[:mid], groups[mid:]), (groups[mid:], groups[:mid])]:
            K = _solve(train, lam)
            residuals.extend(float(np.abs(goal - LIMIT * np.tanh((A @ K) / LIMIT)).mean()) for A, goal, _ in held)
        checks.append((float(np.mean(residuals)), lam))
    error, ridge = min(checks)
    return _solve(groups, ridge), ridge, error


def fit(stage, study, geometry, neutral, ids, cache):
    carrier = Response(stage, geometry)
    raster = Optical(cache)
    rows = {}
    stage.net.quiet_brow = carrier
    try:
        for i in sorted(set(map(int, ids)) | set(neutral[::8])):
            rows[i] = _extract(stage, raster, study, i, carrier)
    finally:
        stage.net.quiet_brow = carrier.base
    levels = []
    for M, rgb, *_ in rows.values():
        valid = (M @ carrier.f.w.numpy()) > 0.65
        levels.append(rgb[valid] @ Y)
    values = np.concatenate(levels)
    if len(values) < 100:
        raise ValueError("Insufficient unobstructed brow samples")
    high, peak = np.quantile(values, [0.95, 0.9995])
    width = peak - high
    if width < 0.001:
        raise ValueError("Insufficient contrast for diffuse shoulder")
    basis = material_basis(carrier.f.X.numpy())
    groups = []
    samples = []
    for i, (M, rgb, base, color, w, gain) in rows.items():
        if gain < 0.05:
            continue
        mass = M @ w
        keep = mass > 0.15
        if keep.sum() < 64:
            continue
        diffuse = base + M @ (_shoulder(color, high, width) * w[:, None])
        H = M[keep].multiply(w[None]).tocsr() @ basis
        confidence = np.minimum(mass[keep] / 0.60, 1.0)[:, None]
        groups.append((H, (rgb - diffuse)[keep], confidence))
        samples.append(i)
    coeff, ridge, error = _estimate(groups)
    return {"coeff": coeff, "cap": high, "width": width, "limit": LIMIT}, {
        "color_samples": samples,
        "ridge": ridge,
        "brow_prefix_error": error,
        "brow_fit_rays": sum(len(goal) for _, goal, _ in groups),
        "brow_light_rays": len(values),
    }

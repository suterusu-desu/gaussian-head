# SPDX-License-Identifier: MIT
"""Offline CPU exposure and per-carrier optical mass in row strips.
No extensions, compiler, image sequences, GPU rasterizer or runtime dependencies.
"""

from __future__ import annotations

import numpy as np


def expose(field, W, K, eps, size, *, budget=360000):
    """Return radiance channels, accumulated opacity, and carrier coverage.

    Positions, covariance, opacity and radiance channels must be in the same order.
    """
    X, C, o, c = [np.asarray(v, dtype="f") for v in field]
    o = o.reshape(-1)
    W, K = np.asarray(W, "f"), np.asarray(K, "f")
    if X.shape != (len(o), 3) or C.shape != (len(o), 3, 3) or c.ndim != 2 or len(c) != len(o):
        raise ValueError("Exposure field dimensions disagree")
    if not all(np.isfinite(q).all() for q in (X, C, o, c, W, K)):
        raise ValueError("Nonfinite exposure input")
    position = X @ W[:3, :3].T + W[:3, 3]
    depth = position[:, 2]
    active = (o > 1.0 / 255.0) & (depth > 1.0) & (depth < 5000.0)
    key = np.flatnonzero(active)
    key = key[np.argsort(depth[key], kind="stable")]
    xy = position[key] @ K.T
    uv = xy[:, :2] / xy[:, 2:3]
    deriv = (K[:2] - uv[:, :, None] * K[2:]) @ W[:3, :3] / xy[:, 2:, None]
    spread = deriv @ C[key] @ deriv.transpose(0, 2, 1) + np.eye(2, dtype="f") * float(eps)
    det = spread[:, 0, 0] * spread[:, 1, 1] - spread[:, 1, 0] * spread[:, 0, 1]
    if np.any(det <= 0.0):
        raise ValueError("Nonpositive projected covariance")
    inverse = spread[:, [1, 0, 0], [1, 0, 1]] * np.array([1.0, 1.0, -2.0], "f") / det[:, None]
    op = o[key]
    limit = 2.0 * np.log(255.0 * op)
    radius = np.sqrt(spread[:, [0, 1], [0, 1]] * limit[:, None])
    lx, ly = np.floor(uv - radius).clip(0, size).astype("i").T
    hx, hy = np.ceil(uv + radius).clip(0, size).astype("i").T
    im = np.zeros((size, size, c.shape[1] + 1), "f")
    visibility = np.zeros(len(o), "d")
    # Sorting carrier indices by depth before expanding pixels reduces the
    # compositing order to one stable integer sort per strip.
    start = 0
    while start < size:
        stop = min(size, start + 24)
        while True:
            mask = (ly < stop) & (hy > start) & (hx > lx)
            ids = np.flatnonzero(mask)
            low = np.maximum(ly[ids], start)
            count = (hx[ids] - lx[ids]) * (np.minimum(hy[ids], stop) - low)
            if count.sum() <= budget or stop == start + 1:
                break
            stop = start + (stop - start) // 2
        if ids.size:
            m = np.repeat(np.arange(len(ids), dtype="i"), count)
            i = ids[m]
            t = np.arange(len(i), dtype="i") - (np.cumsum(count, dtype="i") - count)[m]
            y, x = np.divmod(t, hx[i] - lx[i])
            x += lx[i]
            y += low[m]
            a = x.astype("f") + 0.5 - uv[i, 0]
            b = y.astype("f") + 0.5 - uv[i, 1]
            fall = a * (a * inverse[i, 0] + b * inverse[i, 2]) + b * b * inverse[i, 1]
            yes = (fall >= 0.0) & (fall <= limit[i])
            pixels = (y[yes] - start) * size + x[yes]
            order = np.argsort(pixels, kind="stable")
            pixels = pixels[order]
            i = i[yes][order]
            if i.size:
                alpha = np.minimum(0.999, op[i] * np.exp(-0.5 * fall[yes][order])).astype("d")
                begins = np.r_[True, pixels[1:] != pixels[:-1]]
                # Prefix log-transmittance, reset at the first contributor per pixel.
                absorb = -np.log1p(-alpha)
                running = np.cumsum(absorb)
                totals = running - np.repeat(
                    (running - absorb)[begins], np.diff(np.r_[np.flatnonzero(begins), len(i)])
                )
                after = np.exp(-totals)
                w = alpha * np.exp(absorb - totals)
                w[after < 1.0e-4] = 0.0
                carrier = key[i]
                np.add.at(visibility, carrier, w)
                target = im[start:stop].reshape(-1, im.shape[-1])
                for channel in range(c.shape[1]):
                    target[:, channel] = np.bincount(
                        pixels, weights=w * c[carrier, channel], minlength=len(target)
                    )
                ends = np.r_[begins[1:], True]
                remain = after[ends]
                target[pixels[ends], -1] = np.where(remain < 1.0e-4, 1.0, 1.0 - remain)
        start = stop
    return im, visibility.astype("f")

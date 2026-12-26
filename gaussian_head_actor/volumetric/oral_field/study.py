# SPDX-License-Identifier: MIT
"""Metric arch triangulation and held-aperture geometry. No exposure identifiers or colours in the output."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

INNER = np.array([78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95])


def ramp(x):
    q = np.clip(x, 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def score(image, points):
    import cv2

    z = points[INNER]
    a, b = np.rint(z.min(0) - [26, 18]).astype(int)
    x1, y1 = np.rint(z.max(0) + [26, 18]).astype(int)
    a, b = max(0, a), max(0, b)
    x1, y1 = min(image.shape[1], x1), min(image.shape[0], y1)
    if (x1 - a) < 24 or (y1 - b) < 15 or points[14, 1] - points[13, 1] < 8.0:
        raise ValueError("Held mouth is closed or outside the sensor")
    origin = np.array([a, b], "i")
    patch = image[b:y1, a:x1]
    r, g, blue = np.moveaxis(patch.astype("f"), -1, 0)
    opening = np.zeros(g.shape, "u1")
    cv2.fillPoly(opening, [np.rint(z - origin).astype("i")], 1)
    allowed = cv2.dilate(opening, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 13)))
    val = (
        ramp((g - 65.0) / 63.0)
        * ramp((r - 90.0) / 52.0)
        * ramp((61.0 - r + g) / 26.0)
        * ramp((g - blue + 4.0) / 15.0)
    )
    q = val * allowed
    yy, _xx = np.indices(g.shape, dtype="f")
    h = points[14, 1] - points[13, 1]
    t = (yy + b - points[13, 1]) / h
    upper = q * ramp((0.59 - t) / 0.09)
    lower = q * ramp((t - 0.53) / 0.11)
    masks = []
    for k, s in enumerate((upper, lower)):
        region = cv2.morphologyEx((s > 0.28).astype("u1"), cv2.MORPH_CLOSE, np.ones((2, 3), "u1"))
        _count, component, stats, _centre = cv2.connectedComponentsWithStats(region)
        keep = (stats[:, 4] >= 12) & (stats[:, 2] >= 4) & (stats[:, 3] >= 3)
        keep[0] = False
        valid = cv2.dilate(keep[component].astype("u1"), np.ones((3, 3), "u1"))
        masks.append(s * valid)
    return patch, origin, np.stack(masks)


def contours(p):
    k, h, w = p.shape
    scores = np.zeros((k, w, 2), "f") * np.nan
    for i, u in enumerate(p):
        # Locate subpixel .44 probability crossings, preserving dark inter-tooth seams.
        q = u > 0.44
        y0 = np.argmax(q, axis=0)
        y1 = h - 1 - np.argmax(q[::-1], axis=0)
        x = np.arange(w)
        keep = (y0 > 0) & (y1 < h - 1) & (y1 >= y0 + 1)
        for side, y, d in ((0, y0, -1), (1, y1, 1)):
            a = u[y[keep], x[keep]]
            b = u[y[keep] + d, x[keep]]
            scores[i, keep, side] = y[keep] + d * (a - 0.44) / np.maximum(a - b, 0.001)
    return scores


def centre(rows, lower, origin):
    # Use only near-normal view axes. Projected x, y are measured from raw bright surfaces.
    values = []
    for row in rows:
        if abs(row["yaw"]) > 10.0:
            continue
        edge = row["edges"][int(lower)]
        ok = np.isfinite(edge[:, 0]) & (np.diff(edge, axis=1)[:, 0] > 3.0)
        xx = np.flatnonzero(ok)
        if len(xx) < 8:
            continue
        x = np.median(xx)
        y = np.median(edge[xx[abs(xx - x) < 18.0], int(not lower)])
        u = np.array([x, y]) + row["box"] + 0.5
        K, W = row["K"], row["W"]
        z = float(origin[2]) + (4.0 if lower else -4.0)
        ray = np.r_[(u - K[:2, 2]) / np.diag(K)[:2], 1.0] @ W[:3, :3]
        o = -W[:3, 3] @ W[:3, :3]
        values.append(o + ((z - o[2]) / ray[2]) * ray)
    if len(values) < 3:
        raise ValueError("Three near-normal observations of both arches are required")
    return np.median(values, axis=0).astype("f")


def stencil(loc, lower, step):
    dx = np.arange(-26.0, 26.01, step, dtype="f")
    dy = np.arange(-8.0, 10.01, step, dtype="f") if lower else np.arange(-14.0, 6.01, step, dtype="f")
    dz = np.arange(-9.0, 9.01, 0.32, dtype="f")
    # Broad convex search region. Solved in world depth along the camera-independent z axis,
    # retaining fixed x coordinates even when curves are steep.
    scale = 0.025 if lower else 0.022
    z = dz[:, None] + loc[2] + scale * dx[None] ** 2
    slopes = 2.0 * scale * dx
    normals = np.stack([-slopes, np.zeros_like(dx), np.ones_like(dx)], 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    X, Y, Z = np.broadcast_arrays(dx[None, None] + loc[0], dy[None, :, None] + loc[1], z[:, None])
    return (dx + loc[0], dy + loc[1], z), np.stack([X, Y, Z], 3), normals


def sample(row, points, lower):
    import cv2

    W, K = row["W"], row["K"]
    p = points.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]
    q = p[:, :2] * (np.diag(K)[:2] / p[:, 2:]) + K[:2, 2]
    q -= row["box"] + 0.5
    uv = np.ascontiguousarray(q.astype("f").reshape(-1, points.shape[-2], 2))
    f = np.stack([row["mask"][int(lower)], row["image"][:, :, 1] / 255.0, row["detail"]], 2).astype("f")
    return np.moveaxis(cv2.remap(f, uv, None, cv2.INTER_LINEAR).reshape(points.shape), -1, 0)


def smoothpath(values, y, prior, sx=1.0):
    # Viterbi contour search. y can be a metric vector or a curved depth chart.
    if y.ndim == 1:
        y = np.broadcast_to(y[:, None], values.shape)
    H, W = values.shape
    score = values[:, 0]
    paths = []
    for i in range(1, W):
        change = y[:, i, None] - y[:, i - 1][None, :] - prior[i - 1]
        step = score[None, :] - sx * (0.24 * abs(change) + 0.55 * change**2)
        prev = np.argmax(step, axis=1)
        score = step[np.arange(H), prev] + values[:, i]
        paths.append(prev)
    ids = [np.argmax(score)]
    for prev in paths[::-1]:
        ids.append(prev[ids[-1]])
    return np.array(ids[::-1])


def energy(rows, lower, chart, pts, normals, step, loc):
    x, y, z = chart
    count, mask, detail, d2, s2, gs, gs2 = [np.zeros(pts.shape[:-1], "f") for i in range(7)]
    angles = np.array([r["yaw"] for r in rows])
    mass = 1.0 / np.sum(np.exp(-0.5 * ((angles[:, None] - angles) / 6.0) ** 2), axis=1)
    mass /= mass.mean()
    for row, base in zip(rows, mass):
        p, _g, d = sample(row, pts, lower)
        cos = normals @ row["W"][2, :3]
        a = (base * ramp((cos - 0.06) / 0.54))[None, None, :]
        count += a
        mask += a * p
        # Restrict texture agreement to observed enamel and its edge. Incisal margin can be
        # consistent even when apparent brightness varies strongly between directions.
        s = a * np.sqrt(p)
        detail += s * d
        d2 += (s * d) ** 2
        s2 += s * s
        grad = nd.gaussian_filter1d(p, 0.28 / step, order=1, axis=1)
        gs += a * grad
        gs2 += a * grad * grad
    prob = mask / np.maximum(count, 0.01)
    active = ramp((count - 2.0) / 4.0) * ramp((prob - 0.14) / 0.5)
    excess = np.maximum(detail**2 - d2, 0.0) / np.maximum(count**2 - s2, 0.001)
    scatter = np.maximum(0.0, prob * (1.0 - prob))
    edge = gs / np.maximum(0.01, count)
    var = np.maximum(gs2 / np.maximum(0.01, count) - edge * edge, 0.0)
    gate = ramp((count - 1.0) / 4.0)
    side = 1.0 if lower else -1.0
    focus = np.exp(-0.5 * ((y - loc[1]) / 4.6) ** 2)[None, :, None]
    # Distinctive traits are repeated narrow dark valleys, the termination line and gum
    # boundary, and shallow high-frequency tone. Reward cross-view agreement per unit area.
    sharp = gate * (np.maximum(side * edge, 0.0) ** 2 * focus + 0.46 * edge**2)
    energy = 4.5 * sharp + 0.8 * excess * active - 0.095 * scatter * gate - 0.07 * var * gate
    grouped = nd.gaussian_filter1d(np.sum(energy, axis=1), 0.62 / step, axis=1)
    prior = 0.012 * ((z - z[len(z) // 2]) ** 2)
    ridges = smoothpath(grouped - prior, z, np.diff(z[len(z) // 2]), 1.5)
    path = z[ridges, np.arange(len(x))]
    return {
        "depth": nd.gaussian_filter1d(path, 0.38 / step),
        "score": grouped,
        "prob": prob,
        "active": active,
        "confidence": gate,
        "energy": energy,
        "edge": edge,
    }


def chart_measure(rows, lower, origin, step=0.28):
    loc = centre(rows, lower, origin)
    print("seed", int(lower), loc.round(2), flush=True)
    chart, points, normals = stencil(loc, lower, step)
    x, y, _z = chart
    result = energy(rows, lower, chart, points, normals, step, loc)
    depth = result["depth"]
    xx, yy, zz = np.broadcast_arrays(x[None, :], y[:, None], depth[None, :])
    pts = np.stack([xx, yy, zz], 2)
    slope = np.gradient(depth, step)
    n = np.stack([-slope, np.zeros_like(slope), np.ones_like(slope)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    masks, values, weights = [], [], []
    for row in rows:
        p, g, _d = sample(row, pts, lower)
        a = ramp((n @ row["W"][2, :3] - 0.08) / 0.62)
        masks.append(p)
        values.append(g)
        weights.append(a)
    w = np.stack(weights)[:, None, :]
    p = np.stack(masks)
    v = np.stack(values)
    m = np.sum(w * p, 0) / np.maximum(0.01, np.sum(w, 0))
    mean = np.sum(w * v, 0) / np.maximum(0.01, np.sum(w, 0))
    confidence = np.sum(w * (p > 0.4), 0)
    score = nd.gaussian_filter(0.72 * m + 0.28 * mean, (0.26 / step, 0.17 / step), order=(1, 0))
    inc = 1 if lower else -1
    penalty = 0.012 * ((y[:, None] - loc[1]) ** 2)
    # A shared physical edge, independent of the queried camera.
    index = smoothpath(score * inc * 6.0 - penalty, y, np.zeros(len(x) - 1), 0.6)
    edge = nd.gaussian_filter1d(y[index], 0.16 / step)
    if not np.isfinite(edge).all() or not np.isfinite(depth).all():
        raise ValueError("Nonfinite measured contour")
    return {
        "x": x,
        "y": y,
        "normal": n,
        "edge": edge,
        "uniform": m,
        "visibility": confidence,
        "depth": depth,
        "prior": loc,
    }


def arch(table, lower):
    x, y, z = table["x"], table["y"], table["depth"]
    u = table["uniform"]
    step = float(y[1] - y[0])
    height = np.sum(u, 0) * step
    mid = float(table["prior"][0])
    candidates = find_peaks(-height, distance=round(2.5 / step), prominence=0.08)[0]
    near = candidates[abs(x[candidates] - mid) < 4.0]
    if not len(near):
        raise ValueError("Missing central incisor seam")
    j = near[np.argmin(abs(x[near] - mid))]
    shift = float(x[j])
    if not lower:
        high = height > 3.0
        near = candidates[high[candidates] & (abs(x[candidates] - mid) < 4.0)]
        if len(near):
            shift = float(x[near[np.argmin(height[near])]])
    near = abs(x - shift) < 6.0
    edge = table["edge"]
    support = ramp((height - 0.8) / 2.4) * ramp((22.0 - abs(x - shift)) / 4.0)
    if lower:
        support *= ramp((15.0 - abs(x - shift)) / 4.0)
    # Robust geometric support, without a colour or camera channel.
    span = np.sum(u > 0.44, 0) * step
    width = nd.gaussian_filter1d(span, 0.25 / step)
    dz = z - np.median(z[near])
    dy = edge - np.median(edge[near])
    print(
        "arch",
        lower,
        "seam",
        round(shift, 3),
        "central edge, depth, visible height",
        np.round([np.median(edge[near]), np.median(z[near]), np.median(width[near])], 3),
    )
    return np.column_stack([x - shift, dy, dz, width, support]).astype("f")


def point(P, observation):
    A = (P[:, :2] - observation[:, :, None] * P[:, 2:]).reshape(-1, 4)
    pos = np.linalg.lstsq(A[:, :3], -A[:, 3], rcond=None)[0]

    def residual(pt):
        projected = P[:, :, :3] @ pt + P[:, :, 3]
        return (projected[:, :2] / projected[:, 2:] - observation).ravel()

    solution = least_squares(residual, pos, loss="soft_l1", f_scale=1.8)
    return solution.x, np.linalg.norm(solution.fun.reshape(-1, 2), axis=1)

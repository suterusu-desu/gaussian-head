# SPDX-License-Identifier: MIT
"""Correlate recorded multiview crown features directly in a rigid metric arch frame."""

import cv2
import numpy as np
from scipy import ndimage as nd

from .sources import smooth


class InsufficientExposure(ValueError):
    """The selected rays do not resolve an arch. Malformed inputs must still propagate."""


def groups(data, arch=None):
    data.train_only()
    metrics = data.receipt["metric"]
    # A held aperture has a repeated metric expression. No shot names or camera ordinals
    # are needed. Require both angular diversity and visible support in the raw views.
    poses, index, count = np.unique(np.round(metrics, 2), axis=0, return_inverse=True, return_counts=True)
    candidates = []
    for i in np.flatnonzero((count >= 6) & (poses[:, 21] > 7.0)):
        ids = np.flatnonzero(index == i)
        angles = []
        dose = []
        for j in ids:
            row = data.row(j)
            angles.append(np.arctan2(row["W"][2, 0], row["W"][2, 2]))
            visible = probability(row["goal"]) * row["mask"]
            if arch is not None:
                # A registered carrier may be hidden by the opposite row. The score
                # is the area of visible useful detail in this arch's metric frame.
                support = row["lower_target"]
                if arch:
                    visible = support
                else:
                    visible = np.maximum(0.0, visible - support)
            dose.append(np.sum(visible) / float(row["scale"]) ** 2)
        span = np.ptp(angles)
        grade = np.median(dose) * min(1.0, span / 0.78) * min(1.0, len(ids) / 11)
        if span > 0.28:
            candidates.append((grade, ids))
    if not candidates:
        raise ValueError(
            "At least six angularly dispersed observations with a repeated GNM aperture are required"
        )
    return sorted(candidates, key=lambda q: q[0], reverse=True)


def matches(data, arch=None):
    grade, selected = groups(data, arch)[0]
    print(
        "stereo observations",
        len(selected),
        "aperture",
        round(float(data.receipt["metric"][selected[0], 21]), 2),
        "score",
        round(float(grade), 2),
        flush=True,
    )
    return selected


def probability(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    return (
        smooth((g - 0.29) / 0.27)
        * smooth((r - 0.35) / 0.2)
        * smooth((0.24 - (r - g)) / 0.14)
        * smooth((0.225 - (g - b)) / 0.12)
        * smooth((g - b + 0.125) / 0.10)
    )


def stencil(layout, lower=False, spacing=0.2):
    xx = np.arange(-20.0, 22.05, spacing, dtype="f")
    yy = np.arange(-3.0, 8.2, spacing, dtype="f") if lower else np.arange(-11.0, 3.1, spacing, dtype="f")
    zz = np.arange(-3.5, 4.1, 0.40, dtype="f")
    x, y = np.meshgrid(xx, yy)
    g = layout["chart"]
    z = np.interp(xx, g[0], g[3 if lower else 1]).astype("f")
    slope = np.gradient(z, spacing)
    length = np.sqrt(1.0 + slope * slope)
    base = np.stack([x, y, np.broadcast_to(z, x.shape)], 2)
    normal = np.stack([-slope / length, slope * 0.0, 1.0 / length], 1)
    points = base[None] + zz[:, None, None, None] * normal[None, None]
    return xx, yy, zz, points.astype("f"), normal


def sample(row, points, origin, lower=False):
    rotation = row["R"] if lower else np.eye(3, dtype="f")
    centre = row["metric"][12:15] if lower else origin
    W, K, box = row["W"], row["K"], row["box"]
    A = rotation @ W[:3, :3].T
    v = points.reshape(-1, 3) @ A + centre @ W[:3, :3].T + W[:3, 3]
    uv = v[:, :2] / v[:, 2:] * np.diag(K)[:2] + K[:2, 2] - 0.5 - box.astype("f")
    h, w = points.shape[-3:-1]
    uv = np.ascontiguousarray(uv.reshape(-1, w, 2), dtype="f")
    image = cv2.remap(row["goal"], uv, None, cv2.INTER_LINEAR)
    confidence = cv2.remap(row["mask"], uv, None, cv2.INTER_LINEAR)
    weight = smooth((confidence - 0.12) / 0.4)
    return image.reshape(-1, h, w, 3), weight.reshape(-1, h, w), A[:, 2]


def depth(data, slots, lower, spacing=0.2, pigment=probability):
    xx, yy, zz, points, normal = stencil(data.layout, lower, spacing)
    N = np.zeros(points.shape[:3], "f")
    X, Q, WX, S = (N.copy() for _ in range(4))
    box = np.array([1.2, 5.65]) if lower else np.array([-8.0, 0.75])
    interior = (smooth((yy - box[0]) / 0.6) * smooth((box[1] - yy) / 0.6))[None, :, None]
    for i in slots:
        row = data.row(int(i))
        rgb, w, look = sample(row, points, data.layout["inc0"], lower)
        p = pigment(rgb) * w
        q = rgb[:, :, :, 1]
        profile = nd.gaussian_filter1d(q, 0.78 / spacing, axis=2)
        dx = nd.gaussian_filter1d((q + 0.15) / (profile + 0.15), 0.21 / spacing, order=1, axis=2)
        valid = nd.minimum_filter1d(p, size=5, axis=2) * p
        valid *= smooth(((normal @ look) - 0.06) / 0.52)[None, None]
        N += valid
        X += valid * dx
        Q += valid * dx**2
        WX += (valid * dx) ** 2
        S += valid**2
    match = (X * X - WX) / np.maximum(1.0, N * N - S)
    energy = (N * Q - WX) / np.maximum(1.0, N * N - S)
    gate = smooth((N - 2.0) / max(3.0, len(slots) * 0.15)) * interior

    def pool(t):
        return nd.gaussian_filter1d(np.sum(gate * t, axis=1), 1.45 / spacing, axis=1)

    score = pool(match) / (pool(energy + 0.000024) + 0.00012)
    # Regularise the parallax estimate where low contrast, end-on views, or competing
    # foreground motion make a local maximum unreliable.
    peak = score.max(0)
    likelihood = np.exp(12.0 * (score - peak[None]) - 0.09 * zz[:, None] ** 2)
    z = np.sum(zz[:, None] * likelihood, 0) / np.sum(likelihood, 0)
    confidence = smooth((peak - 0.08) / 0.25) * smooth((pool(1.0).max(0) - 0.55) / 2.0)
    central = (xx > -8.0) & (xx < 12.0)
    if np.sum(confidence[central]) < 2.0:
        raise InsufficientExposure("Insufficient enamel parallax")
    offset = np.average(z[central], weights=confidence[central])
    confidence = np.minimum(1.0, confidence)
    average = lambda a: nd.gaussian_filter1d(a, 0.95 / spacing)
    z = (average(confidence * z) + 0.24 * offset) / (average(confidence) + 0.24)
    z *= smooth((22.0 - abs(xx - 1.0)) / 4.0)
    # A strong change of depth across an already curved arch can fold local coordinates.
    # Bound the apparent displacement in the tangent direction.
    base = points[0] - zz[0] * normal[None]
    path = z[:, None] * normal
    path[:, 0] *= 0.60
    px = xx + path[:, 0]
    px = np.maximum.accumulate(px - 0.4 * xx) + 0.4 * xx
    path[:, 0] = px - xx
    xyz = base + path[None]
    print(
        "stereo",
        int(lower),
        "central offset",
        round(float(offset), 3),
        "peak agreement",
        round(float(np.median(peak[central])), 3),
        flush=True,
    )
    return {
        "x": xx,
        "y": yy,
        "offset": z,
        "agreement": peak,
        "confidence": confidence,
        "xyz": xyz,
        "normal": normal,
        "score": score,
        "depths": zz,
    }


def weighted_quantile(v, w, q):
    idx = np.argsort(v, axis=0)
    ww = np.take_along_axis(w, idx, axis=0)
    accum = np.cumsum(ww, axis=0)
    sel = np.argmax(accum >= q * accum[-1], axis=0)
    order = np.take_along_axis(idx, sel[None], axis=0)
    return np.take_along_axis(v, order, axis=0)[0]


def boundary(chart, lower, prob, green, prior):
    # A common coronal margin is shared across all observations. Fit a continuous line
    # to upper-to-lower or lower-to-upper light drops at the edge of a bright surface.
    y = chart["y"]
    spacing = float(y[1] - y[0])
    high = nd.gaussian_filter(0.62 * green + 0.38 * prob, (0.26 / spacing, 0.18 / spacing))
    g = nd.gaussian_filter1d(high, 0.22 / spacing, order=1, axis=0) * (1.0 if lower else -1.0)
    signed = y[:, None] - prior[None]
    # The occlusal shadow has small irregularities between adjacent teeth.
    score = 7.0 * g - 0.035 * signed**2
    n = len(y)
    jump = abs(y[None] - y[:, None])
    cost = jump * 0.16 + 0.16 * jump**2
    value = score[:, 0]
    path = []
    for column in score.T[1:]:
        m = value[:, None] - cost
        best = np.argmax(m, 0)
        value = m[best, np.arange(n)] + column
        path.append(best)
    ids = [np.argmax(value)]
    for col in path[::-1]:
        ids.append(col[ids[-1]])
    return nd.gaussian_filter1d(y[ids[::-1]], 0.23 / spacing)


def measure(data, slots, lower=False, spacing=0.2, pigment=probability):
    chart = depth(data, slots, lower, spacing, pigment)
    colors, supports = [], []
    for i in slots:
        row = data.row(int(i))
        rgb, w, look = sample(row, chart["xyz"], data.layout["inc0"], lower)
        angle = smooth(((chart["normal"] @ look) - 0.04) / 0.69)
        colors.append(rgb[0])
        supports.append(w[0] * angle)
    colors = np.stack(colors)
    support = np.stack(supports)
    prob = pigment(colors)
    count = support.sum(0)
    denom = np.maximum(count, 0.01)
    uniform = np.sum(support * prob, 0) / denom
    green = weighted_quantile(colors[:, :, :, 1], support, 0.56)
    # Colour transfer into each Gaussian uses a moderately bright, widely observed ray.
    # Robust to a single bright specular and to edge occlusion in grazing directions.
    weight = support * (0.16 + 0.84 * prob)
    albedo = np.stack([weighted_quantile(c, weight, 0.62) for c in np.moveaxis(colors, -1, 0)], 2)
    x, y = chart["x"], chart["y"]
    g = data.layout["chart"]
    prior = np.interp(x, g[0], g[4 if lower else 2]) - (1.65 if lower else 0.48)
    edge = boundary(chart, lower, uniform, green, prior)
    direction = 1.0 if lower else -1.0
    clearance = direction * (y[:, None] - edge)
    strength = smooth((uniform - 0.12) / 0.46) * smooth(count / 6.0) * smooth((clearance + 0.33) / 0.56)
    strength *= smooth((20.5 - abs(x - 1.0)) / 2.5)
    chart.update(
        median=green, uniform=uniform, dose=count, albedo=albedo, margin=edge, confidence_map=strength
    )
    return chart


def exposure(m, origin):
    """Soft contact and projected opening in metric units, independent of the camera."""
    inc = m[..., 13] - origin[1]
    return smooth((inc - 3.8) / 6.0) * smooth((m[..., 21] - 13.0) / 10.0) * smooth((m[..., 3] - 31.0) / 12.5)


def parallax(data, lower, layer):
    """In physical coordinates, compare the open and near-contact incisal margins."""
    strength = exposure(data.receipt["metric"], data.layout["inc0"])
    shift = np.arange(-3.50, 4.501, 0.10, dtype="f")
    xyz = np.broadcast_to(layer["xyz"][0], (len(shift), len(layer["x"]), 3)).copy()
    xyz[:, :, 1] = layer["margin"] + shift[:, None]
    medians, weights = [], []
    for j in np.flatnonzero(strength > 0.25):
        row = data.row(int(j))
        # All observations of the same repeated jaw shape share the fitted displacement.
        # The registration is only a measurement frame and never a runtime override.
        if (
            lower
            and "registration_shift" in layer
            and np.array_equal(np.round(row["metric"], 2), np.round(layer["registration_pose"], 2))
        ):
            adjusted = row["metric"].copy()
            adjusted[12:15] += layer["registration_shift"] @ row["R"]
            row = {**row, "metric": adjusted}
        rgb, w, look = sample(row, xyz, data.layout["inc0"], lower)
        p = probability(rgb[0]) * w[0]
        side = (shift > 0.20) & (shift < 2.80) if lower else (shift < -0.20) & (shift > -2.8)
        g = nd.gaussian_filter(rgb[0, :, :, 1], (2.1, 0.9), order=(1, 0)) * (1.0 if lower else -1.0)
        valid = (
            (p[side].mean(0) > 0.38)
            & (g.max(0) > 0.030)
            & (abs(layer["x"] - 1.0) < 13.0)
            & (layer["normal"] @ look > 0.35)
        )
        if valid.sum() < 10:
            continue
        location = shift[np.argmax(g * np.exp(-0.5 * (shift[:, None] / 2.7) ** 2), axis=0)]
        medians.append(np.median(location[valid]))
        weights.append(strength[j] * np.sqrt(valid.sum()))
    if len(medians) < 3:
        raise ValueError("Not enough optical support for the open coronal edge")
    ids = np.argsort(medians)
    weight = np.cumsum(np.asarray(weights)[ids])
    estimates = np.interp([0.20, 0.50, 0.80], weight / weight[-1], np.asarray(medians)[ids])
    print(
        "open contour",
        int(lower),
        "rows",
        len(medians),
        "20/50/80 percentiles",
        estimates.round(3),
        flush=True,
    )
    return estimates

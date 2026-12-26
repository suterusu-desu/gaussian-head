# SPDX-License-Identifier: MIT
"""Identify a static jaw response from registered opposing enamel profiles."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from gaussian_head_actor.volumetric.oral_field.opposed import LOWER, PRIOR, UPPER
from gaussian_head_actor.volumetric.oral_field.sources import smooth


def select(table, layout, sequence, hold, offsets):
    """Separate weak stereo priors from the exposures used for optical probes."""
    use = ((table["kind"] == 0) | (table["kind"] == hold)) & (table["top"] < -2.0) & (table["lip"] > 1.5)
    for name in ("up", "lo"):
        use &= (table[name + "_count"] >= 20) & (table[name + "_spread"] < 1.65)
    selected = table[use & (table["width"] > 34.0) & (table["inc"] < 6.5)]
    rows = selected["row"].astype("i8")
    train = layout["train"]
    if (
        len(rows) < 41
        or not np.array_equal(rows, np.unique(rows))
        or not np.isin(rows, train).all()
        or not np.array_equal(train, np.flatnonzero(~sequence.check))
        or not np.array_equal(sequence.group[rows], selected["group"])
    ):
        raise ValueError("Insufficient unique training views of both arches")
    target = offsets[1] - offsets[0] - (selected["lo_delta"] - selected["up_delta"])
    m = layout["metric"][rows]
    groups = sequence.group[rows]
    if not np.isfinite(target).all() or not np.isfinite(m).all() or len(np.unique(groups)) < 3:
        raise ValueError("Need independent registered aperture changes")
    probes = []
    for group in np.unique(groups):
        ids = rows[(groups == group) & (m[:, 13] - layout["inc0"][1] < 2.7)]
        if len(ids) >= 7:
            probes.extend(np.unique(np.r_[ids[::5], ids[-1]]))
    if len(probes) < 12 or len(np.unique(sequence.group[probes])) < 3:
        raise ValueError("Insufficient resolved near-contact coverage")
    return {"rows": rows, "target": target, "probes": np.array(probes, dtype="i8")}


def lines(profile, origin, frame):
    """Sample the same physical intervals for all force levels in this camera."""
    m = frame["metric"]
    R = m[22:].reshape(3, 3)
    W, K = frame["W"], frame["K"]

    def project(X):
        p = X @ W[:3, :3].T + W[:3, 3]
        if np.min(p[:, 2]) <= 1.0:
            raise ValueError("Invalid incisor projection")
        return (p[:, :2] / p[:, 2:] * np.diag(K)[:2] + K[:2, 2] - 0.5).astype("f")

    grid = np.arange(-32.0, 32.1, 0.5)
    mask = (abs(grid) <= 8) & (abs(grid) > 0.5)
    top, low = profile[:, mask]
    if np.min(profile[:, mask, 3]) < 0.85:
        raise ValueError("Unresolved central enamel support")
    upper = np.column_stack([grid[mask], top[:, 1], top[:, 2]]) + origin
    lower = np.column_stack([grid[mask], low[:, 0], low[:, 2]]) @ R + m[12:15]
    a, b = project(upper), project(lower)
    axis = project(upper + R[1]) - a
    length = np.linalg.norm(b - a, axis=1) / np.maximum(1.0e-5, np.linalg.norm(axis, axis=1))
    y = np.arange(-4.0, 3.51, 0.125, dtype="f")
    steps = np.linspace(0.0, 1.0, 48)
    rays = np.concatenate(
        (
            a[:, None] + y[None, :32, None] * axis[:, None],
            a[:, None] + (b - a)[:, None] * steps[None, :, None],
            b[:, None] + y[None, 33:, None] * axis[:, None],
        ),
        axis=1,
    )
    distance = np.concatenate(
        (
            y[None, :32] + np.zeros_like(length[:, None]),
            length[:, None] * steps[None],
            length[:, None] + y[None, 33:],
        ),
        axis=1,
    )
    if (
        not np.isfinite(rays).all()
        or rays.min() < 0.0
        or np.any(rays.max((0, 1)) >= np.array(frame["raw"].shape[:2][::-1]) - 1)
    ):
        raise ValueError("Opposed profiles exceed the original sensor")
    return rays.astype("f"), distance, length


def score(rgb, distance, length):
    # Interpolate the same material coordinates. A common pose offset may
    # move the whole pair of arches, never their relative separation.
    steps = np.linspace(-2.4, 3.45 + float(np.median(length)), 96)
    green = rgb[:, :, :, 1]
    color = np.array(
        [[np.interp(steps, q, v) for q, v in zip(distance, r, strict=True)] for r in green], "f"
    )
    lip = rgb[:, :, :, 0] - green
    stage = distance[None]
    end = length[None, :, None]
    mid = (stage > -0.86) & (stage < end + 0.47)
    above = (stage < -1.25) & (stage >= -3.55)
    below = (stage >= end - 0.72) & (stage < end + 2.05)
    upper = (green * above).max(2)
    lower = (green * below).max(2)
    index = (green * below).argmax(-1)
    hue = np.take_along_axis(lip, index[:, :, None], axis=-1)[:, :, 0]
    good = (upper[0] > 118) & (lower[0] > 81) & (hue[0] < 72) & (upper[1] > 120) & (lower[1] > 80)
    if good.sum() < 7:
        good = (upper[0] > 115) & (lower[0] > 78)
    if good.sum() < 5:
        good = upper[0] > 110
    if good.sum() < 5:
        raise ValueError("Insufficient incisal response on the original sensor")

    # Integrate intensity at several thresholds. Penalize closing an actual
    # opening more heavily than a small error in aperture width.
    threshold = np.array([70.0, 96.0, 119.0])[:, None, None, None]
    brightness = 0.5 * (green[:, :, 1:] + green[:, :, :-1])
    dose = np.clip(0.5 + (threshold - brightness[None]) / 41.0, 0.0, 1.0)
    zone = mid[:, :, 1:] & mid[:, :, :-1]
    integral = (dose * np.diff(stage, axis=-1) * zone).sum(-1)
    dark = np.median(integral[:, :, good], axis=-1).T
    local = np.abs(integral[:, 1:, good] - integral[:, :1, good])
    over = np.maximum(0.0, integral[:, :1, good] - integral[:, 1:, good] - 0.18)
    width = np.median(0.80 * local + 0.52 * over, axis=-1).mean(0)
    width = 0.6 * width + 0.4 * np.mean(np.abs(dark[1:] - dark[0]), axis=-1)
    use = (steps > -0.96) & (steps < np.median(length) + 1.03)
    raw = color[0, good][:, use]
    shift = np.arange(-1.8, 1.81, 0.12)
    model = color[1:, good]
    axis = (steps[use][None, :] + shift[:, None] - steps[0]) / (steps[1] - steps[0])
    i = axis.astype("i").clip(0, len(steps) - 2)
    f = axis - i
    sampled = model[:, :, i] * (1.0 - f) + model[:, :, i + 1] * f
    error = abs(sampled - raw[None, :, None, :])
    residual = 31.0 * np.arcsinh(error / 31.0).mean((1, 3)) + 3.0 * shift[None, :] ** 2
    cost = residual.min(-1) / 25.0 + width * 0.72 + residual[:, len(shift) // 2] / 92.0
    return cost, good.sum()


def evaluate(p, m, origin):
    mag, stop, span, end, width, guard, depth, floor, high, size, share, drop, rear = p
    height = m[:, 13] - origin[1]
    advance = m[:, 14] - origin[2]
    rim = m[:, 10] - origin[1]
    lift = origin[1] - m[:, 19]
    priority = smooth((stop - height) / span)
    safe = smooth((advance + guard) / depth)
    lower = floor + (1.0 - floor) * smooth((end - rim) / width)
    release = share + (1.0 - share) * smooth((lift - high) / size)
    reach = 1.0 - drop * smooth((advance + rear) / 1.78)
    return mag * priority * safe * lower * release * reach


def fit(layout, sequence, selected, cost, count, force):
    train = layout["train"]
    m = layout["metric"][train]
    origin = layout["inc0"]
    if not np.array_equal(train, np.flatnonzero(~sequence.check)) or not np.isfinite(m).all():
        raise ValueError("Unverified training trajectory")
    rows = selected["probes"]
    if not np.isin(rows, selected["rows"]).all() or not np.isin(selected["rows"], train).all():
        raise ValueError("Unverified optical training rows")
    if (
        cost.shape != (len(rows), len(force))
        or not np.isfinite(cost).all()
        or count.shape != (len(rows),)
        or np.min(count) < 5
        or np.max(count) > 30
        or not np.isfinite(count).all()
    ):
        raise ValueError("Invalid optical observations")
    # Calibrate a smooth per-frame response. Temporal terms operate only on
    # consecutive training poses in one moving take, never across held rows.
    group = sequence.group[train]
    pair = (np.diff(train) == 1) & (np.diff(group) == 0) & (sequence.kind[train[:-1]] == 0)
    triple = pair[1:] & pair[:-1]
    seen = np.searchsorted(train, rows)
    stereo = np.searchsorted(train, selected["rows"])
    probability = np.exp(-(cost - cost.min(1, keepdims=True)) / 0.25)
    probability /= probability.sum(1, keepdims=True)
    target = (force * probability).sum(1)
    sigma = ((force - target[:, None]) ** 2 * probability).sum(1) ** 0.5
    confidence = np.minimum(1.0, np.ptp(cost, axis=1) / 0.98) * np.sqrt(np.clip(count / 20.0, 0.05, 1.0))
    weight = np.sqrt(8.0 / np.maximum(3.0, np.bincount(group[seen])[group[seen]]))
    precision = (confidence + 0.09) ** 0.5 * weight / np.sqrt(0.24**2 + sigma**2)
    prior = np.asarray(PRIOR)
    reg = np.array([1.8, 2.0, 2.0, 1.1, 1.1, 4.0, 3.0, 12.0, 1.5, 1.1, 4.1, 3.65, 2.2])

    def robust(r, scale):
        return r * np.sqrt(2.0 / (np.sqrt(1.0 + (r / scale) ** 2) + 1.0))

    def residual(p):
        v = evaluate(p, m, origin)
        dv = np.diff(v)[pair]
        acc = np.diff(v, n=2)[triple]
        local = robust((v[seen] - target) * precision, 1.33)
        weak = robust(v[stereo] - selected["target"], 0.32)
        return np.r_[
            local,
            reg * (p - prior),
            0.12 * weak,
            0.86 * dv,
            0.58 * acc,
            3.1 * np.maximum(0.0, abs(dv) - 0.38),
            2.8 * np.maximum(0.0, abs(acc) - 0.4),
        ]

    result = least_squares(residual, prior, bounds=(LOWER, UPPER), xtol=1.0e-8, ftol=1.0e-9)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Opposed estimates did not converge")
    return result.x.astype("f"), target


def minimum_distance(layout, package):
    """Check material centers under all training poses, independent of camera."""
    m = layout["metric"][layout["train"]]
    origin, crown = package["origin"], package["crown"]
    shift = evaluate(package["opposed"], m, origin)
    visible = crown[:, 12] > 0.036
    upper = crown[visible & (layout["tag"] == 9), :3]
    lower = crown[visible & (layout["tag"] == 10), :3]
    if not len(upper) or not len(lower):
        raise ValueError("Missing opposing arch")
    target = cKDTree(upper)
    distance = np.inf
    for r, delta in zip(m, shift, strict=True):
        R = r[22:].reshape(3, 3)
        xyz = (lower - origin) @ R + r[12:15] - delta * R[1]
        distance = min(distance, target.query(xyz)[0].min())
    if not np.isfinite(distance) or distance <= 0.4:
        raise ValueError("Insufficient measured opposing clearance")
    return float(distance)

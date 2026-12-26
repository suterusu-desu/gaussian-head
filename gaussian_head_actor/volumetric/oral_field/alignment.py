# SPDX-License-Identifier: MIT
"""Align complementary jaw poses in a local rigid frame using only nonreserved raw measurements."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.signal import find_peaks

from . import stereo
from .sources import smooth


def warm(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    p = (
        smooth((g - 0.215) / 0.235)
        * smooth((r - 0.275) / 0.21)
        * smooth((0.252 - r + g) / 0.114)
        * smooth((0.26 - g + b) / 0.135)
        * smooth((g - b + 0.10) / 0.08)
    )
    return np.maximum(stereo.probability(rgb), p)


def lower(row):
    """Area within the photographed lower half, before 3D re-registration."""
    mask = row["mask"]
    valid = mask > 0.52
    top = valid.argmax(0)
    bottom = len(mask) - 1 - valid[::-1].argmax(0)
    span = bottom - top
    mm = span / float(row["scale"])
    pos = (np.arange(len(mask))[:, None] - top) / np.maximum(span, 1.0)
    support = (
        smooth((pos - 0.515) / 0.18) * smooth((1.05 - pos) / 0.13) * smooth((mm - 2.4) / 2.5) * valid.any(0)
    )
    return (support * mask).astype("f")


def local(data, slots):
    """Find the jointly measured depth and edge of the exposed lower incisors."""
    x = np.arange(-11.0, 11.01, 0.80, dtype="f")
    y = np.arange(-10.0, 23.51, 0.45, dtype="f")
    dz = np.arange(-12.0, 14.01, 0.60, dtype="f")
    chart = data.layout["chart"]
    z = np.interp(x, chart[0], chart[3]).astype("f")
    slope = np.gradient(z, 0.80)
    normal = np.column_stack([-slope, slope * 0.0, np.ones_like(x)])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    X, Y, Z = np.broadcast_arrays(x[None, None, :], y[None, :, None], z[None, None, :] + dz[:, None, None])
    points = np.stack([X, Y, Z], -1)
    mass = np.zeros(X.shape, "f")
    dose = np.zeros_like(mass)
    squared = np.zeros_like(mass)
    support = np.zeros((len(x),), "f")
    selected = {}
    for i in slots:
        r = data.row(int(i))
        a = lower(r)
        keep = warm(r["goal"]) * a
        focus = {
            "W": r["W"],
            "K": r["K"],
            "R": r["R"],
            "box": r["box"],
            "metric": r["metric"],
            "scale": r["scale"],
            "goal": r["goal"],
            "mask": a,
        }
        selected[int(i)] = focus
        origin = r["metric"][12:15]
        target = r["R"] @ r["W"][:3, :3].T
        camera = points.reshape(-1, 3) @ target + origin @ r["W"][:3, :3].T + r["W"][:3, 3]
        uv = camera[:, :2] / camera[:, 2:] * np.diag(r["K"])[:2] + r["K"][:2, 2] - 0.5 - r["box"].astype("f")
        grid = np.ascontiguousarray(uv.reshape(-1, len(x), 2).astype("f"))
        p = cv2.remap(keep, grid, None, cv2.INTER_LINEAR).reshape(mass.shape)
        weight = smooth((normal @ target[:, 2] - 0.14) / 0.52)
        mass += p * weight
        squared += p * p * weight
        dose += np.asarray(p > 0.36, "f") * weight
        support += weight
    mean = mass / np.maximum(0.01, support)
    variance = np.maximum(0.0, squared / np.maximum(0.01, support) - mean**2)
    certainty = smooth((dose - 1.9) / 4.5)
    common = mean * certainty
    line = nd.gaussian_filter1d(mean, 0.42 / 0.45, order=1, axis=1)
    values = nd.uniform_filter1d(common, 5, axis=1)
    score = 0.8 * np.roll(values, -3, 1) + 1.1 * line - 0.25 * np.roll(values, 3, 1) - 0.14 * variance
    weight = np.exp(-0.5 * ((x - 0.4) / 7.0) ** 2)
    score = (score @ weight) / weight.sum()
    score[:, :4] = score[:, -6:] = -10.0
    penalty = 0.011 * ((dz[:, None] / 3.0) ** 2 + ((y - 1.0) / 5.0) ** 2)
    best = score - penalty
    iz, iy = np.unravel_index(int(best.argmax()), best.shape)
    good = np.sum(common[iz, iy + 3] > 0.32)
    q = float(score[iz, iy])
    if not np.isfinite(q) or q < 0.17 or good < 6:
        raise stereo.InsufficientExposure("Exposed lower edge insufficient for rigid re-registration")
    # A single translation for the repeated aperture, never a camera-specific correction.
    translation = np.array([0.0, y[iy] - 0.75, dz[iz]], "f")
    for row in selected.values():
        m = row["metric"].copy()
        m[12:15] += translation @ row["R"]
        row["metric"] = m
    print(
        "registered",
        len(slots),
        "jaw shift",
        translation.round(2),
        "coverage",
        round(q, 3),
        "columns",
        good,
        flush=True,
    )
    target = SimpleNamespace(layout=data.layout, row=selected.__getitem__)
    return target, translation, q


def landmark(table, lower=True):
    """Locate the central interproximal valley while accounting for angular occlusion."""
    x, y = table["x"], table["y"]
    step = float(x[1] - x[0])
    distance = (y[:, None] - table["margin"][None]) * (1.0 if lower else -1.0)
    band = (distance > 0.05) & (distance < (3.45 if lower else 8.1))
    weight = table["uniform"] * band * smooth((table["dose"] - 1.3) / 3.2)
    height = np.sum(weight, 0) * step
    well = height > 1.10
    if np.sum(well & (abs(x) < 6.0)) < 12:
        raise stereo.InsufficientExposure("Insufficient central crown support")
    green = np.sum(table["albedo"][:, :, 1] * weight, 0) / np.maximum(0.01, weight.sum(0))
    green = np.interp(x, x[well], green[well])
    light = nd.gaussian_filter1d(green, 0.17 / step) - nd.gaussian_filter1d(green, 0.95 / step)
    variation = nd.gaussian_filter1d(height, 0.17 / step) - nd.gaussian_filter1d(height, 0.95 / step)
    darkness = -light - 0.042 * variation
    candidates = find_peaks(darkness, distance=round(2.1 / step), prominence=0.005)[0]
    later = max(1, round(1.2 / step))
    adjacent = (np.roll(height, later) > 1.10) & (np.roll(height, -later) > 1.10)
    eligible = candidates[(abs(x[candidates]) < 3.65) & ((height[candidates] > 0.55) | adjacent[candidates])]
    if not len(eligible):
        raise stereo.InsufficientExposure("Insufficient central incisor evidence")
    evidence = darkness[eligible] - 0.004 * x[eligible] ** 2
    return float(x[eligible[np.argmax(evidence)]])


def quality(chart):
    x, y = chart["x"], chart["y"]
    band = (y[:, None] > chart["margin"][None] + 0.20) & (y[:, None] < chart["margin"][None] + 2.65)
    central = band & (abs(x) < 12.0)
    if central.sum() < 10:
        raise stereo.InsufficientExposure("Empty incisal profile")
    reward = float(np.mean(chart["uniform"][central]))
    agreement = float(np.median(chart["agreement"][abs(x) < 11.0]))
    weighted = float(np.mean(smooth((chart["dose"][central] - 1.3) / 4.0) * chart["uniform"][central]))
    return np.array([reward, agreement, weighted, weighted * (0.25 + 0.75 * agreement)])


def witness(data, slots, spacing=0.295):
    stage, shift, quality = local(data, slots)
    chart = stereo.measure(stage, slots, True, spacing, pigment=warm)
    strength = grade(chart)
    rating = strength * np.sqrt(quality)
    return chart, shift, float(rating)


def disjoint(chart):
    """Depth ambiguity from a second, physically distinct row left in the same columns."""
    x = chart["x"]
    step = float(x[1] - x[0])
    active = chart["confidence_map"] > 0.42
    labels, _ = nd.label(active)
    sizes = np.bincount(labels.ravel())
    usable = active & (sizes[labels] * step**2 >= 2.0)
    highest = np.min(np.where(usable, labels, labels.max() + 1), axis=0)
    lowest = np.max(np.where(usable, labels, -1), axis=0)
    return float(np.sum((lowest > highest) & (abs(x) < 15.0)) * step)


def grade(chart):
    x = landmark(chart)
    if disjoint(chart) > 2.0:
        raise stereo.InsufficientExposure("Two oral rows visible in the same lower crown support")
    coverage, agreement, support, score = quality(chart)
    print(
        "central exposure",
        round(coverage, 3),
        "agreement",
        round(agreement, 3),
        "support",
        round(support, 3),
        "incisor",
        round(x, 3),
        flush=True,
    )
    if agreement < 0.21 or support < 0.32 or score < 0.175:
        raise stereo.InsufficientExposure("Ambiguous lower parallax")
    return float(score)


def recover(data, spacing=0.295):
    data.train_only()
    candidates = []
    for _, slots in stereo.groups(data):
        try:
            chart, shift, confidence = witness(data, slots, spacing)
        except stereo.InsufficientExposure as err:
            print("rejected jaw exposure", str(err), flush=True)
            continue
        candidates.append((confidence, chart, shift, slots))
    if not candidates:
        raise stereo.InsufficientExposure("No held pose resolves the lower oral surface")
    confidence, chart, shift, slots = max(candidates, key=lambda a: a[0])
    print("chosen lower exposure", round(confidence, 3), "single rigid alignment", shift.round(3), flush=True)
    return dict(
        chart,
        registration_shift=shift,
        registration_pose=data.receipt["metric"][slots[0]].copy(),
        central_x=np.array(landmark(chart), "f"),
    )

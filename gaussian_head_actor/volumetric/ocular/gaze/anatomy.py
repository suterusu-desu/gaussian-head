# SPDX-License-Identifier: MIT
"""Estimate lid support, effective pupil and diffuse limbus profile on measured rays."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import least_squares

from ...optics import chamber_basis, chamber_chart


def axes(p):
    q = p[:, 20] - p[:, 18:20].mean(1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def sensor(p, W, K):
    q = p @ W[:3, :3].T + W[:3, 3]
    return q[..., :2] / q[..., 2:] * K.diagonal()[:2] + K[:2, 2]


def bands(panel):
    q = np.sort(panel[:, :, 0], axis=1)
    l, r = q[:, 0].mean(), q[:, -1].mean()
    x = l + (r - l) * np.linspace(0.1, 0.90, 5)
    profiles = []
    for line in panel:
        j = np.argsort(line[:, 0])
        profiles.append(np.interp(x, *line[j].T))
    return np.r_[l, r, profiles[0], profiles[1]]


def residual(rim, contours, W, K):
    uv = sensor(rim, W, K)
    depth = (rim.reshape(-1, 3) @ W[2, :3]).mean() + W[2, 3]
    scale = depth / K[0, 0]
    return np.stack([(bands(a) - bands(b[:18].reshape(2, 9, 2))) * scale for a, b in zip(contours, uv)])


def fit_profiles(p, obs, W, K, rest):
    n = np.stack([axes(a) for a in p]).mean(1) - axes(rest).mean(0)
    e = np.stack([residual(*u) for u in zip(p, obs, W, K)])
    if not np.isfinite(n).all() or not np.isfinite(e).all():
        raise ValueError("Invalid gaze or margin")
    neutral = np.abs(n[:, 0]) < 0.14
    right = (n[:, 0] > 0.30) & (n[:, 1] < -0.12)
    left = (n[:, 0] < -0.30) & (n[:, 1] < -0.12)
    moving = right | left
    if min(neutral.sum(), moving.sum()) < 6:
        raise ValueError("Need six frontal anchors and six elevated lateral exposures")
    anchor = np.median(e[neutral], axis=0)
    delta = e - anchor
    # Canonicalize both sides to one response. Reverse the two eyes, endpoint
    # offsets with sign, and each lid's samples in lateral order.
    if left.any():
        reflected = delta[left, ::-1].copy()
        delta[left] = np.concatenate(
            (-reflected[:, :, 1::-1], reflected[:, :, 6:1:-1], reflected[:, :, 11:6:-1]), axis=2
        )
    scale = np.median(np.c_[np.abs(n[moving, 0]), n[moving, 1]], axis=0)
    return {"anchor": anchor, "response": np.median(delta[moving], axis=0), "scale": scale}, n, neutral, moving


def controls(stage, gaze):
    return stage.control({"gaze_x": float(gaze[0]), "gaze_y": float(gaze[1])})


def _pose(stage, gaze, W):
    stage.load(*controls(stage, gaze), W)
    V = stage.A.geometry(stage.e, stage.g, None)
    return stage.net.correct(V, stage.e)[0][stage.net.opening.ids]


def pupil_rays(v, W, K, chart, rgb, contours):
    # Trace observed interior pixels to the same finite-distance optical plane
    # used at playback. Exclude the moving eyelid margin and canthus endpoints.
    center, B = chamber_basis(v)
    apex = center + chart[:, 4:5] * B[:, :, 2] + (B[:, :, :2] @ chart[:, :2, None]).squeeze(-1)
    depth = apex @ W[2, :3] + W[2, 3]
    h, w = rgb.shape[:2]
    for eye in range(2):
        a, b = [points[np.argsort(points[:, 0])] for points in contours[eye]]
        xmin, xmax = max(0, int(a[0, 0]) + 2), min(w, int(a[-1, 0]) - 2)
        ymin, ymax = max(0, int(a[:, 1].min()) + 2), min(h, int(b[:, 1].max()) - 2)
        if xmin >= xmax or ymin >= ymax:
            continue
        y, x = np.mgrid[ymin:ymax, xmin:xmax]
        valid = (y + 0.5 > np.interp(x + 0.5, *a.T) + 1.5) & (y + 0.5 < np.interp(x + 0.5, *b.T) - 1.5)
        if not valid.any():
            continue
        y, x = y[valid], x[valid]
        cam = torch.from_numpy(np.c_[x + 0.5, y + 0.5, np.ones(len(x))].astype("f"))
        xyz = (cam @ torch.linalg.inv(K).T * depth[eye] - W[:3, 3]) @ W[:3, :3]
        side = torch.full((len(x),), eye, dtype=torch.long)
        r = chamber_chart(v, xyz, side, W, xyz[:, :1] * 0.0, chart)[:, 5].numpy()
        margin = 2 * (x + 0.5 - a[0, 0]) / (a[-1, 0] - a[0, 0]) - 1.0
        yield np.c_[r, margin, rgb[y, x]]


def pigment(rows, chart):
    radius, margin = rows[:, :2].T
    rgb = rows[:, 2:]
    y = rgb @ np.array([0.299, 0.587, 0.114])
    iris = (radius >= 0.42) & (radius < 0.80)
    limbus = (np.abs(margin) < 0.60) & (radius > 0.66) & (radius < 1.50)
    if min(iris.sum(), limbus.sum()) < 128:
        raise ValueError("Insufficient visible iris and sclera")
    lo, hi = np.quantile(y[iris], [0.25, 0.75])
    if hi - lo < 1.0:
        raise ValueError("Insufficient iris contrast")
    color = np.median(rgb[iris & (y >= lo) & (y < hi)], axis=0)

    def logistic(x, p):
        floor, span, mid, scale = p
        return floor + span / (1.0 + np.exp(-(x - mid) / scale))

    fit = least_squares(
        lambda p: logistic(radius[limbus], p) - y[limbus],
        [30.0, 155.0, 1.0, 0.05],
        loss="soft_l1",
        f_scale=12.0,
        bounds=([10.0, 100.0, 0.8, 0.01], [60.0, 220.0, 1.2, 0.20]),
    )
    step = 0.05
    bins = np.arange(0.5 * step, 0.90, step)
    inside = [y[np.abs(radius - c) < 0.5 * step] for c in bins]
    keep = np.array([len(v) >= 8 for v in inside])
    if keep.sum() < 12:
        raise ValueError("Insufficient pupil coverage")
    guide = np.array([np.quantile(v, 0.25) for v in inside if len(v) >= 8])
    core = least_squares(
        lambda p: logistic(bins[keep], p) - guide,
        [10.0, 20.0, 0.45, 0.06],
        bounds=([1.0, 1.0, 0.2, 0.02], [40.0, 60.0, 0.8, 0.3]),
        loss="soft_l1",
    )
    if not fit.success or not core.success:
        raise ValueError("Unresolved pupil or iris transition")
    return {
        "pigment": color / 255.0,
        "bound": hi / 255.0,
        "deviation": (hi - lo) / (1.349 * 255.0),
        "midpoint": fit.x[2],
        "softness": fit.x[3],
        "chart": chart,
        "pupil": chart[:, 2:4].mean(1) * core.x[2],
    }


@torch.no_grad()
def measure(stage, study):
    ids = np.flatnonzero(study.valid)
    if len(ids) < 12:
        raise ValueError("Insufficient qualified gaze exposures")
    chart = stage.net.reflection.stroma.chart
    rest = stage.A.r.V_rest[stage.net.opening.ids].numpy()
    p = []
    rows = []
    for i in ids:
        v = _pose(stage, study.gaze[i], study.W[i])
        p.append(v.numpy())
        rays = pupil_rays(
            v, torch.from_numpy(study.W[i]), torch.from_numpy(study.K[i]), chart, study.rgb[i], study.contour[i]
        )
        rows.extend(rays)
    shape, n, neutral, moving = fit_profiles(np.stack(p), study.contour[ids], study.W[ids], study.K[ids], rest)
    if not rows:
        raise ValueError("No visible iris rays")
    sample = np.concatenate(rows)
    data = dict(**shape, **pigment(sample, chart.detach().numpy()))
    detail = {"neutral": ids[neutral].tolist(), "moving": ids[moving].tolist(), "pigment_rays": len(sample)}
    return data, detail, n

# SPDX-License-Identifier: MIT
"""Estimate brow displacement in head coordinates from a complete, registered training prefix."""

from __future__ import annotations

import numpy as np
import torch

from ..gaze.emitter import anchor


def stations(c, q, landmarks, ids):
    # Head-attached horizontal axis in the original image.
    u = c[:, 1] - c[:, 0]
    ex = u / np.linalg.norm(u, axis=1, keepdims=True)
    ey = np.stack([-ex[:, 1], ex[:, 0]], 1)
    R = np.stack([ex, ey], 1)
    # Use both rows of raw landmarks for each of five stations per brow.
    upper = [[107, 66, 105, 63, 70], [336, 296, 334, 293, 300]]
    lower = [[55, 65, 52, 53, 46], [285, 295, 282, 283, 276]]
    brow = (landmarks[:, upper] + landmarks[:, lower]) * 0.5
    mm = (brow - c[:, :, None]) / q[:, :, None, None]
    local = np.einsum("tesi,tji->tesj", mm, R)
    base = np.median(local[ids], 0)
    # Include the glabella and bridge for a control.
    knots = np.zeros((2, 6, 2), "f")
    knots[:, :5] = base
    knots[:, 5] = np.r_[[[23.0, -1.0], [-23.0, -1.0]]]
    points = np.einsum("esk,tki->tesi", knots, R) * q[:, :, None, None] + c[:, :, None]
    dy, dx = np.mgrid[-6:7:2, -6:7:2]
    dj = np.column_stack([dx.ravel(), dy.ravel()])
    sample = points[:, :, :, None] + np.einsum("nk,tki->tni", dj, R)[:, None, None] * (
        q[:, :, None, None, None] / np.median(q[ids])
    )

    return R, sample, local, points


def lk(prev, curr, start, expected, mat):
    import cv2 as cv

    config = {
        "winSize": (15, 15),
        "maxLevel": 2,
        "criteria": (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 25, 0.01),
    }
    x = start.reshape(-1, 2).astype("f")
    z = expected.reshape(-1, 2).astype("f")
    y, ok, err = cv.calcOpticalFlowPyrLK(prev, curr, x, z.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW, **config)
    back, val, _ = cv.calcOpticalFlowPyrLK(curr, prev, y, x.copy(), flags=cv.OPTFLOW_USE_INITIAL_FLOW, **config)
    valid = (ok[:, 0] > 0) & (val[:, 0] > 0) & (np.linalg.norm(x - back, axis=1) < 0.85) & (err[:, 0] < 28.0)
    d = (y - z) @ mat.T
    d[~valid] = np.nan
    d = d.reshape(start.shape)
    count = valid.reshape(start.shape[:-1]).sum(-1)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(d, 2)
        spread = np.nanmedian(np.abs(d - med[:, :, None]), 2)
    med[count < 12] = np.nan
    return np.concatenate([med, spread, count[:, :, None]], -1)


def measure(stage, study, neutral, raised):
    import cv2 as cv

    if not neutral or not raised or not study.valid[neutral + raised].all():
        raise ValueError("Expected qualified neutral and elevated gaze groups")
    if min(neutral) >= min(raised):
        raise ValueError("The recording must start with a neutral hold")
    chart = torch.stack(
        [anchor(stage.net.reflection, stage.A.r.V_rest, torch.from_numpy(w)) for w in study.W]
    ).numpy()
    p = chart[:, :, :3] @ study.W[:, :3, :3].transpose(0, 2, 1)
    h = p @ study.K.transpose(0, 2, 1)
    if not np.all(p[:, :, 2] > 0.0):
        raise ValueError("Invalid optical reference depth")
    c = h[:, :, :2] / h[:, :, 2:]
    q = study.K[:, 0, 0:1] / p[:, :, 2]
    R, sample, local, points = stations(c, q, study.landmarks, np.asarray(neutral))
    first = min(neutral)
    origin = cv.cvtColor(study.rgb[first], cv.COLOR_RGB2GRAY)
    flow = np.full((*sample.shape[:3], 5), np.nan)
    for i in sorted(neutral + raised):
        current = cv.cvtColor(study.rgb[i], cv.COLOR_RGB2GRAY)
        flow[i] = lk(origin, current, sample[first], sample[i], R[i])

    def relative(x):
        return np.median(x[raised], 0) - np.median(x[neutral], 0)

    # Glabella-compensated flow and independent landmarks on the same sensor.
    # Low texture is evidence to trust the latter more, not a zero-motion sample.
    y = (flow[:, :, :5, 1] - flow[:, :, 5:, 1]) / q[:, :, None]
    vertical = local[..., 1]
    face = relative(vertical)
    available = np.isfinite(y)
    with_values = np.where(available, y, vertical - vertical[first])
    diff = relative(with_values)
    modelX = np.median((points[neutral, :, :5, 0] - c[neutral, :, 0, None]) / q[neutral, :, None], 0)
    coord = np.mean(abs(modelX + np.array([[-30.0], [30.0]])), 0)
    good = np.median(flow[raised, :, :5, 4] * available[raised], 0) / 49.0
    target = face + (diff - face) * (good / (1.0 + good))
    tx = np.median(study.gaze[raised], 0)
    if (study.gaze[raised, 0] * tx[0] <= 0.0).any():
        raise ValueError("Separate the two gaze directions before calibration")
    if tx[0] < 0.0:
        target = target[::-1].copy()
    main = np.median(study.gaze[neutral], 0)
    band = np.quantile(abs(study.gaze[neutral, 0]), 0.99)
    return {"tx": tx, "coord": coord, "target": target, "main": main, "band": band}, {
        "brow_flow_mm": diff.tolist(),
        "brow_landmark_mm": face.tolist(),
        "brow_flow_confidence": good.tolist(),
        "brow_response_mm": target.tolist(),
        "brow_stations_mm": coord.tolist(),
    }

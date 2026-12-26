# SPDX-License-Identifier: MIT
"""Fit a compact deformation of the visible lower jaw from full-sensor contours."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from ...volumetric.mandible import basis
from .observations import plan

SCANS = ("horizontal", "held-1", "held-2", "held-3")


def crossing(lines, axis):
    """Nearest inside-to-outside crossing, interpolated at half coverage."""
    down = (lines[:, 1:] < .5) & (lines[:, :-1] >= .5)
    step = axis[1] - axis[0]
    j = np.argmin(np.where(down, np.abs(axis[:-1] + .5*step), np.inf), axis=1)
    r = np.arange(len(lines))
    start = lines[r, j]
    t = axis[j] + step*(start-.5) / (start-lines[r, j+1]).clip(.0001)
    t[~down.any(1)] = np.nan
    return t


def match(alpha, uv, xyz, position, raw, W, K):
    """Normal residuals and signed screen sensitivity to a millimetre of jaw motion."""
    alpha = alpha.astype(np.float32)/255.
    u, v = uv.T
    blurred = cv.GaussianBlur(alpha, (19, 19), 3.)
    normal = -np.stack([cv.Sobel(blurred, cv.CV_32F, j, 1-j)[v, u] for j in (1, 0)], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(.001)
    axis = np.arange(-15., 15.01, .25, dtype=np.float32)
    path = (uv[:, None] + normal[:, None]*axis[None, :, None]).astype(np.float32)

    def sample(image):
        return cv.remap(image, path, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)

    old = crossing(sample(alpha), axis)
    new = crossing(sample(raw[:, :, 5].astype(np.float32)/255.), axis)
    proximity = np.where(np.abs(axis[None] - new[:, None]) < 1., sample(raw[:, :, 6]), 0)
    cam = position @ W[:3, :3].T + W[:3, 3]
    dv = (W[:2, 1] - cam[:, :2] / cam[:, 2:] * W[2, 1]) * K.diagonal()[:2] / cam[:, 2:]
    slope = (normal * dv).sum(1)
    usable = ((np.abs(old) < 1.65) & (np.abs(new-old) < 13.) & (proximity.max(1) > 100)
              & (normal[:, 1] > .37) & (slope > .4))
    return np.column_stack([xyz, slope, new-old])[usable]


def solve(rows, prior):
    """Robust normal fit with a stronger prior on poorly observed curvature."""
    if len(rows) < 30 or not np.isfinite(rows).all():
        raise ValueError("Too few usable chin observations")
    f = basis(rows[:, :3]).astype(np.float64)
    a = f * rows[:, 3:4]
    b = rows[:, 4]
    reliability = f[:, 0] * np.sqrt((rows[:, 3] / 2.25).clip(0., 1.))
    if reliability.sum() < 12:
        raise ValueError("No reliable profile of the chin")
    reg = np.diag([.012, .044, .092, .16, .34]) * reliability.sum()
    u = prior
    for _ in range(14):
        w = reliability / np.sqrt(1. + ((a @ u - b) / 1.5)**2)
        u = np.linalg.solve((a.T * w) @ a + reg, a.T @ (w*b) + reg @ prior)
    info = {"rays": len(rows), "before_px": float(np.median(np.abs(b))),
            "after_linear_px": float(np.median(np.abs(a @ u - b)))}
    return u, info


def fit_motion(anchors, targets):
    """Use a global opening axis and compact corrections near observed shapes.

    An unconstrained radial interpolant between all four shapes can extrapolate
    a depression during an upward smile. The projection has flat endpoints.
    """
    delta = anchors[3] - anchors[0]
    energy = float(np.square(delta).sum())
    if energy < len(delta):
        raise ValueError("The opening scan has no jaw separation")
    width = .31 * np.sqrt(np.square(anchors[1]-anchors[0]).sum(1).mean())
    width = np.clip(width, .45, 1.25)
    t = ((anchors-anchors[0]) * (delta / energy)).sum((1, 2)).clip(0., 1.)
    base = targets[0] + (t*t*(3.-2.*t))[:, None] * (targets[3]-targets[0])
    invvar = np.float32(-.5/width**2)
    d2 = np.square(anchors[1:3, None]-anchors[None, 1:3]).sum(3).mean(2)
    residual = np.linalg.solve(np.exp(invvar*d2) + .015*np.eye(2), targets[1:3]-base[1:3])
    return {"anchors": anchors, "opening": targets[[0, 3]].astype(np.float32),
                "residual": residual.astype(np.float32), "invvar": invvar}


def fit(out):
    cv.setNumThreads(1)
    folder = out / "contours"
    targets, receipt = [], {}
    for name in SCANS:
        p = plan(out, name)
        rows = []
        for j, i in enumerate(p["frame"]):
            with np.load(folder / f"{name}-{i}.npz") as rec:
                if not len(rec["uv"]):
                    continue
                raw = np.load(out / name / f"{i}.npy", mmap_mode="r")
                rows.append(match(rec["alpha"], rec["uv"], rec["xyz"], rec["position"],
                                  raw, p["W"][j], p["K"][j]))
        if not rows:
            raise ValueError("No exposed chin boundary in " + name)
        prior = .56 * targets[0] if targets else np.zeros(5)
        target, receipt[name] = solve(np.concatenate(rows), prior)
        targets.append(target)
    with np.load(folder / "layout.npz") as layout:
        motion = fit_motion(layout["anchors"], np.stack(targets))
        np.savez(out / "surface.npz", ids=layout["ids"], neutral=layout["neutral"],
                 probe=layout["probe"], **motion)
    return receipt

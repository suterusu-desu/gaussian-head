# SPDX-License-Identifier: MIT
"""Invert the observed trajectories into millimetres and estimate fold contrast."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def smooth(t):
    u = np.clip(t, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def velocity(points, origin, pose, lens, flow, confidence, *, cheek=False):
    """Robust local linear fit with a tangent-plane constraint on the missing depth."""
    x = points - origin
    w = confidence**1.3
    observed = (flow * w[..., None]).sum(0) / w.sum(0)[:, None].clip(0.0001)
    trust = confidence.mean(0)
    yy, xx = np.mgrid[-90:45, -80:81]
    query = np.column_stack([xx.ravel(), yy.ravel()])
    tree = cKDTree(x[:, :2])
    parts = []
    for xy in np.array_split(query, 8):
        r, j = tree.query(xy, 88)
        delta = x[j, :2] - xy[:, None]
        f = trust[j] * np.exp(-0.5 * ((delta[..., 0] / 4.4) ** 2 + (delta[..., 1] / 2.9) ** 2))
        f /= f.sum(1, keepdims=True).clip(0.00001)
        plane = np.concatenate([delta, np.ones_like(delta[..., :1])], axis=2)
        weight = f
        target = observed[j]
        for _ in range(3):
            lhs = plane.transpose(0, 2, 1) * weight[:, None, :]
            coeff = np.linalg.solve(lhs @ plane + np.diag([0.68, 0.61, 0.012]), lhs @ target)
            err = plane @ coeff - target
            weight = f / (1 + np.sum(err**2, axis=2) / 5.5)
        uv = coeff[:, 2].clip(-24, 24)
        weight = trust[j] * np.exp(-0.5 * (r / 5.2) ** 2)
        lhs = plane.transpose(0, 2, 1) * weight[:, None, :]
        depth = np.linalg.solve(lhs @ plane + np.diag([4.0, 4.0, 0.001]), lhs @ x[j, 2:3])
        n = np.c_[depth[:, :2, 0], -np.ones(len(xy))]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        cam = (np.c_[xy, depth[:, 2, 0]] + origin) @ pose[:3, :3].T + pose[:3, 3]
        grad = pose[:2, :3] - cam[:, :2, None] / cam[:, 2:, None] * pose[2, :3]
        grad *= lens.diagonal()[:2][None, :, None] / cam[:, 2:, None]
        # Dampen grazing directions *within* the tangent plane. Regularizing
        # a stacked 3x3 solve would also relax the normal constraint.
        projector = np.eye(3) - n[:, :, None] * n[:, None, :]
        op = projector @ grad.transpose(0, 2, 1)
        v = (op @ np.linalg.solve(grad @ op + 0.003 * np.eye(2), uv[..., None]))[:, :, 0]
        v *= smooth((weight.sum(1) - 0.08) / 2.0)[:, None]
        ratio = (abs(v) / [10.0, 10.0, 3.5]).max(1, keepdims=True)
        parts.append(v / np.maximum(1.0, ratio))
    field = np.vstack(parts).reshape(*xx.shape, 3)
    # A bilateral hold estimates a shared motion. Independent control and
    # asymmetric surface detail remain available on the live subject.
    field = 0.5 * (field + field[:, ::-1] * [-1.0, 1.0, 1.0])
    field = gaussian_filter(field, (1.25, 1.8, 0))
    if cheek:
        # Do not extend tissue measurements across the palpebral aperture
        # or to the jaw. The lower lid has its own rotational constraint.
        valid = smooth((yy - 0.5) / 5.0) * smooth((39.0 - yy) / 9.0)
        valid *= smooth((abs(xx) - 8.0) / 9.0) * smooth((57.0 - abs(xx)) / 13.0)
        return (field * valid[..., None]).astype("f")
    field *= (smooth((yy + 82) / 17) * smooth((-yy - 5) / 8.5) * smooth((62 - abs(xx)) / 16))[..., None]
    return field.astype("f")


def photometry(movie, path, confidence, anchors, shape):
    """Measure the log signal of the same material, including feature compression."""
    h, w = shape
    x, y = np.meshgrid(np.arange(3 * w - 2), np.arange(3 * h - 2))
    uv = np.stack([x, y], -1).astype("f") / 3.0

    def expand(a):
        return cv.remap(
            a.reshape(h, w, -1).astype("f"), uv, None, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE
        )

    gray, weight = [], []
    for frame, xy, q in zip(movie, path, confidence, strict=True):
        im = cv.cvtColor(frame, cv.COLOR_RGB2GRAY).astype("f")
        light = cv.remap(im, expand(xy), None, cv.INTER_CUBIC)
        gray.append(np.log(20.0 + np.maximum(0.0, light)))
        weight.append(expand(q).clip(0.0, 1.0))
    return expand(anchors), np.asarray(gray), np.asarray(weight)


def _contrast(delta, confidence):
    wt = confidence / (1.0 + ((delta - np.median(delta, axis=0)) / 0.12) ** 2)
    support = wt.sum(0)
    den = support.clip(0.001)
    change = (wt * delta).sum(0) / den
    high = cv.GaussianBlur(change, (0, 0), 1.0) - 0.86 * cv.GaussianBlur(change, (0, 0), 11.0)
    noise = np.sqrt((wt * (delta - change) ** 2).sum(0) / den)
    return high, np.minimum(support / 2.0, 1.0) / (1.0 + (noise / 0.13) ** 2)


def resolve_folds(plate, lifting):
    """Regularized inverse of the optical footprint in the 0.5 mm material chart.

    The observed change will pass through a second blur when neighbouring
    Gaussians blend. Fit the incident change upstream of that blend. A squared
    gradient prior suppresses unresolved frequencies and the reflected boundary
    avoids a connection across opposite sides of the face.
    """
    h, w = plate.shape
    x = np.arange(w) * (np.pi / w)
    y = np.arange(h) * (np.pi / h)
    frequency2 = x[None, :] ** 2 + y[:, None] ** 2
    # Effective footprint, including registration and deposition. The narrower
    # glabella is sampled by smaller primitives than the upper forehead.
    sigma, penalty = (1.67, 0.044) if lifting else (1.45, 0.046)
    blur = np.exp(-0.5 * sigma**2 * frequency2)
    transfer = blur / (blur**2 + penalty * frequency2)
    return idctn(dctn(plate, norm="ortho") * transfer, norm="ortho")


def irradiance(xyz, gray, confidence, start, stop, lifting):
    """Agreement of separated portions of the hold, excluding dark fibres."""
    neutral = np.median(gray[:12], 0)
    span = (stop - start) * 2 // 5
    left = slice(start, start + span)
    right = slice(stop - span, stop)
    a, wa = _contrast(gray[left] - neutral, confidence[left])
    b, wb = _contrast(gray[right] - neutral, confidence[right])
    signal = (a * wa + b * wb) / (wa + wb).clip(0.01)
    consistency = np.sqrt(wa * wb) / (1 + ((a - b) / 0.105) ** 2)
    x, y, _ = xyz.transpose(2, 0, 1)
    mask = smooth((y + 57) / 9.0) * smooth((-y - 9.0) / 5.0) * smooth((54.0 - abs(x)) / 16.0)
    if lifting:
        mask *= smooth((-y - 15.0) / 5.5)
        blur = cv.GaussianBlur(signal, (0, 0), 1.35, sigmaY=0.52)
    else:
        mask *= smooth((25.0 - abs(x)) / 12.0) * smooth((y + 44) / 10.0)
        blur = cv.GaussianBlur(signal, (0, 0), 0.5, sigmaY=1.12)
    mask *= smooth((neutral - np.log(82.0)) / (np.log(159.0) - np.log(82.0)))
    common = mask > 0.5
    if common.sum() < 80:
        raise ValueError("Insufficient exposed skin to measure the crease response")
    score = (
        float(np.corrcoef(a[common], b[common])[0, 1])
        if min(np.std(a[common]), np.std(b[common])) > 1.0e-6
        else 0.0
    )
    # A changing direction of illumination must not become permanent skin detail.
    signal = smooth((score - 0.15) / 0.38) * mask * consistency**0.7 * blur.clip(-0.46, 0.32)
    restored = deposit(x, y, signal, lifting)
    return restored.clip(-0.47, 0.32).astype("f"), score


def deposit(x, y, signal, lifting, rows=190):
    """Deposit measured log light changes on the same physical chart as the material motion."""
    ix, iy = (x + 75) * 2.0, (y + 84) * 2.0
    num = np.zeros((rows, 301), "f")
    den = np.zeros_like(num)
    for i in (0, 1):
        for j in (0, 1):
            u, v = np.floor(ix).astype(int) + i, np.floor(iy).astype(int) + j
            weight = (1 - abs(u - ix)) * (1 - abs(v - iy))
            ok = (u >= 0) & (u < num.shape[1]) & (v >= 0) & (v < num.shape[0])
            np.add.at(den, (v[ok], u[ok]), weight[ok])
            np.add.at(num, (v[ok], u[ok]), (weight * signal)[ok])
    coverage = cv.GaussianBlur(den, (0, 0), 0.70)
    plate = cv.GaussianBlur(num, (0, 0), 0.70) / coverage.clip(0.10)
    return resolve_folds(plate, lifting) * smooth(coverage / 0.10)

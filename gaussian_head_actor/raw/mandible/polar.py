# SPDX-License-Identifier: MIT
"""Estimate an outer neck surface from registered foreground cones.

The radial origin is inside the neck in the millimetre head frame. Only
lines of sight with an observed skin edge can constrain the surface.
"""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def grid():
    y = np.arange(99., 171.01, .5, dtype=np.float32)
    theta = np.deg2rad(np.arange(-90., 90.1, 1., dtype=np.float32))
    direction = np.stack([np.sin(theta), np.zeros_like(theta), -np.cos(theta)], 1)
    centers = np.stack([y*0+4., y, y*0+4.], 1)
    return centers[:, None, :], direction[None, :, :]


def cast(raw, W, K):
    alpha = raw[:, :, 5].astype(np.float32)/255.
    support = raw[:, :, 6]
    center, d = grid()
    H = K @ W[:3, :]
    base = center @ H[:, :3].T + H[:, 3]
    ray = d @ H[:, :3].T
    if base[:, :, 2].min() <= 77.*np.abs(ray[:, :, 2]).max():
        raise ValueError("Neck crosses the camera plane")

    def uv(radius):
        pos = base+ray*radius[..., None]
        return (pos[:, :, :2]/pos[:, :, 2:]-.5).astype(np.float32)

    def inside(r):
        return cv.remap(alpha, uv(r), None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT) > .5

    a = np.full((len(center), d.shape[1]), 20., dtype=np.float32)
    b = a + 57.
    valid = inside(a) & ~inside(b)
    for _ in range(11):
        t = .5*(a+b)
        hit = inside(t)
        a, b = np.where(hit, t, a), np.where(hit, b, t)
    r = .5*(a+b)
    valid &= cv.remap(support, uv(r), None, cv.INTER_LINEAR) > 127
    return np.where(valid, r, np.inf)


def hull(samples):
    """Discard the most restrictive sample and require three further witnesses."""
    if len(samples) < 4:
        raise ValueError("Insufficient independent neck views")
    r = np.partition(samples, 3, axis=0)[1:4].mean(axis=0)
    known = np.isfinite(r)
    if not known.any():
        raise ValueError("No supported neck contour")
    weight = gaussian_filter(known.astype(np.float32), (1.4, 2.1), mode="nearest")
    value = gaussian_filter(np.where(known, r, 0.), (1.4, 2.1), mode="nearest")
    return (value / weight.clip(1.e-6)).astype(np.float32), weight


def signed_distance(X, radius, confidence):
    center, direction = grid()
    points = center + direction*radius[:, :, None]
    normals = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True).clip(1.e-6)
    x, y, z = X.T
    theta = np.degrees(np.arctan2(x-4., 4.-z))
    k = np.stack(((y-99.)*2., theta+90.))
    fields = np.dstack([points, normals, confidence])
    q = np.stack([map_coordinates(layer, k, order=1, mode="nearest")
                  for layer in np.moveaxis(fields, 2, 0)], 1)
    n = q[:, 3:6].copy()
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1.e-6)
    return ((X-q[:, :3])*n).sum(1), n, q[:, 6]


def _ramp(t):
    x = np.clip(t, 0., 1.)
    return x*x*(3.-2.*x)


def layout(X, C, part, rest, radius, confidence):
    """Include wide footprints that reach the boundary from inside the neck."""
    x, y, z = X.T
    k = np.flatnonzero((y >= 106.) & (y < 168.) & (z > -58.) & (z < 5.)
                       & (np.abs(x-4.) < 59.) & np.isin(part, [0, 1]))
    d, normal, known = signed_distance(X[k], radius, confidence)
    sigma = np.sqrt(((normal[:, None] @ C[k]) @ normal[:, :, None])[:, 0, 0].clip(.0001))
    side = np.abs(x[k]-4.)
    # Protect the deep mental fold. Otherwise a small change in the front
    # layer reveals dark material when the camera looks up the neck.
    throat = np.maximum(_ramp((y[k]-111.4)/7.2), _ramp((side-6.)/11.))
    weight = (_ramp((y[k]-107.)/7.) * _ramp((166.-y[k])/12.) * _ramp((z[k]+55.)/10.)
              * _ramp((2.-z[k])/15.) * _ramp((56.-side)/13.) * _ramp((d+sigma*2.5+2.2)/2.5)
              * _ramp((10.-d)/4.) * _ramp((known-.50)/.40) * throat)
    valid = weight > .001
    ids = k[valid]
    if len(ids) < 12:
        raise ValueError("No supported throat material")
    return {"ids": ids, "rest": rest[ids], "normal": normal[valid].astype(np.float32),
                "weight": weight[valid].astype(np.float32)}


def observations(X, weight, raw, W, K):
    """Precompute weights for real boundary pixels at native resolution."""
    q = X @ W[:3, :3].T + W[:3, 3]
    a = q @ K.T
    uv = np.rint(a[:, :2]/a[:, 2:]).astype(np.int32)
    h, w = raw.shape[:2]
    u, v = uv.T
    seen = (q[:, 2] > 1.) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    region = np.zeros((h, w), np.float32)
    np.maximum.at(region, (v[seen], u[seen]), weight[seen])
    cloud = cv.dilate(region, cv.getStructuringElement(cv.MORPH_ELLIPSE, (21, 21)))
    idx = np.flatnonzero((cloud > .02) & (raw[:, :, 6] > 128))
    near = cv.dilate((raw[:, :, 5] < 50).astype(np.uint8), np.ones((9, 9), np.uint8)).ravel()[idx]
    budget = cloud.ravel()[idx]*(1.+.3*(1.-near))
    return idx, raw[:, :, 5].ravel()[idx].astype(np.float32)/255., budget.astype(np.float32)

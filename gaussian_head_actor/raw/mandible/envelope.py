# SPDX-License-Identifier: MIT
"""Axial envelope of photographed head contours, in the neutral GNM frame."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy import ndimage
from scipy.interpolate import RectBivariateSpline

from ...volumetric.mandible import _ramp


def coverage(points):
    """Smooth observation windows on the bridge, lower lip and labiomental fold."""
    x, y, z = points.T
    side = np.abs(x-4.)
    nose = _ramp((-z-94.)/9.) * _ramp((y-14.)/8.) * _ramp((53.-y)/6.) * _ramp((19.-side)/7.)
    mouth = _ramp((-z-82.)/9.) * _ramp((y-45.)/10.) * _ramp((100.-y)/10.) * _ramp((28.-side)/11.)
    return np.maximum(nose, mouth)


def depth_constraint(X, mask, W, K):
    """Intersect head-space depth lines with local tangent planes of a sensor cone.

    If the outward normal has little forward component this camera has
    essentially no leverage on the depth. Such observations never vote.
    The mask is the *entire* measured silhouette, not a box around a lip.
    """
    if mask.ndim != 2 or mask.all() or not mask.any():
        raise ValueError("A complete nonempty silhouette is required")
    d = (cv.distanceTransform((~mask).astype(np.uint8), cv.DIST_L2, 5)
         - cv.distanceTransform(mask.astype(np.uint8), cv.DIST_L2, 5))
    sdf = np.sign(d) * (np.abs(d)-.5)
    smoothed = cv.GaussianBlur(sdf, (9, 9), 1.25)
    src = np.stack((sdf, cv.Sobel(smoothed, cv.CV_32F, 1, 0)*.125,
                    cv.Sobel(smoothed, cv.CV_32F, 0, 1)*.125), 2)
    camera = X @ W[:3, :3].T + W[:3, 3]
    if not len(camera) or (camera[:, 2] <= 0.).any():
        raise ValueError("Invalid neutral points or camera direction")
    uv = camera[:, :2] / camera[:, 2:]
    xy = uv * K.diagonal()[:2] + K[:2, 2] - .5
    J = K.diagonal()[:2, None] * (W[:2, :3] - uv[:, :, None]*W[2, :3]) / camera[:, 2:, None]
    # OpenCV remap has a signed 16-bit dimension limit.
    q = np.concatenate([cv.remap(src, p.astype(np.float32).reshape(-1, 1, 2), None, cv.INTER_LINEAR)[:, 0]
                        for p in np.array_split(xy, 1 + len(xy)//30000)])
    grad = (q[:, None, 1:3] @ J)[:, 0]
    nz = -grad[:, 2]
    usable = (nz > .34*np.linalg.norm(grad, axis=1).clip(1.))
    return np.where(usable, q[:, 0]/nz.clip(.34), -np.inf)


def intersection(points, cameras):
    """Drop three extreme observations per site, retaining only four planes in memory."""
    best = np.full((4, len(points)), -np.inf, np.float32)
    for mask, W, K in cameras:
        v = depth_constraint(points, mask, W, K)
        np.maximum(best[0], v, out=best[0])
        best.sort(axis=0)
    return best[0]


def surface(X, shift):
    """Fit a robust depth graph to visible exterior sites in a half-mm chart."""
    x, y, z = X.T
    col = np.arange(-28., 38., .5)
    row = np.arange(10., 105., .5)
    support = coverage(X)
    keep = np.isfinite(shift) & (shift > -2.7) & (support > .0001)
    if keep.sum() < 32:
        raise ValueError("Insufficient lateral camera support")
    r = ((y[keep]-row[0])*2).astype(int)
    c = ((x[keep]-col[0])*2).astype(int)
    w = _ramp((support[keep]+.02)/.3) * _ramp((shift[keep]+2.7)/2.2)

    def project(values):
        raster = np.zeros((len(row), len(col)), np.float64)
        np.add.at(raster, (r, c), values)
        return ndimage.gaussian_filter(raster, (2.4, 4.))

    weight = project(w)
    if weight.max() < .05:
        raise ValueError("No reliable surface depths")
    nearest = ndimage.distance_transform_edt(weight < .05, return_distances=False, return_indices=True)
    measured = project((z[keep]+shift[keep])*w)/weight.clip(1.e-7)
    return RectBivariateSpline(row, col, ndimage.gaussian_filter(measured[tuple(nearest)], .9))


def compression(graph, points):
    """Positive depth derivative. Use one volume map, including the lining behind the lip."""
    x, y, z = points.T
    side = np.abs(x-4.)
    window = _ramp((28.-side)/13.) * _ramp((y-12.)/8.) * _ramp((102.-y)/10.)
    window *= 1.-_ramp((side-10.)/9.)*_ramp((57.-y)/8.)
    window *= 1.-.72*_ramp((side-6.)/5.)*_ramp((56.-y)/5.)
    return .78 * .74 * np.logaddexp(0., (graph.ev(y, x) + .13-z)/.74) * window


def layout(X, rest, part, graph):
    x, y, z = X.T
    ids = np.flatnonzero((np.abs(x-4.) < 29.5) & (y > 10.) & (y < 105.) & (z < -71.)
                         & np.isin(part, [0, 4, 5, 8, 11]))
    pts = X[ids].astype(np.float64)
    u = compression(graph, pts)
    active = u > .014
    taper = _ramp((u[active]-.014)/.08)
    selected = ids[active]
    if len(selected) < 10:
        raise ValueError("No supported profile correction")
    q = pts[active]
    grad = np.stack([(compression(graph, q+b) - compression(graph, q-b))/.02 for b in .01*np.eye(3)], 1)
    # Soften the change in support near the boundary of the active set. Do
    # not collapse a Gaussian at a point with a very steep fold or nostril.
    grad *= taper[:, None]
    grad[:, :2] *= (1.1/np.linalg.norm(grad[:, :2], axis=1).clip(1.1))[:, None]
    i, j, k = pts.T
    lip = ids[np.isin(part[ids], [4, 5]) & (np.abs(i-4.) < 17.) & (j > 63.) & (j < 88.)][::81]
    nose = ids[(np.abs(i-4.) < 9.) & (j > 21.) & (j < 43.) & (k < -103.)][::21]
    if not len(nose) or not len(lip):
        raise ValueError("Missing anatomical motion probes")
    return {"ids": selected, "lip": lip, "nose": nose, "origin": X[lip], "bridge": X[nose],
                "rest": rest[selected], "grad": grad.astype(np.float32), "shift": (u[active]*taper).astype(np.float32),
                "cover": _ramp((q[:, 1]-45.)/10.).astype(np.float32),
                "coeff": np.zeros((len(selected), 11, 3), np.float32)}

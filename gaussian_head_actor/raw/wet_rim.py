"""Visible wet lip margins on held smiles and open-jaw studies."""

from __future__ import annotations

import cv2
import numpy as np


def lip_samples(lm):
    # Ordered by topology, independent of the detector's landmark ordering.
    from ..volumetric.base_rig import STICKY_LOWER_LIP_GRID, STICKY_UPPER_LIP_GRID

    lookup = {int(v): i for i, v in enumerate(lm)}
    upper = np.asarray(STICKY_UPPER_LIP_GRID).reshape(5, 19)[2]
    lower = np.asarray(STICKY_LOWER_LIP_GRID).reshape(5, 19)[2, ::-1]
    return tuple(np.array([lookup[v] for v in line if v in lookup], dtype=int) for line in (upper, lower))


def visible(samples, sigma):
    """Follow the camera-facing run on either side of the philtrum.

    Sorting the entire projection by x interleaves the far side of the
    aperture with the near lip when a corner disappears behind the cheek.
    """
    ok = np.isfinite(samples).all(1) & np.isfinite(sigma) & (sigma >= 0) & (sigma < 8.5)
    if np.sum(ok) < 5:
        return None
    keep = np.flatnonzero(ok)
    mid = np.argmin(np.abs(keep - (len(samples) - 1) * 0.5))
    p = samples[keep]
    a = b = mid
    while a and p[a, 0] > p[a - 1, 0] + 0.5:
        a -= 1
    while b + 1 < len(p) and p[b + 1, 0] > p[b, 0] + 0.5:
        b += 1
    if b - a < 3 or p[b, 0] - p[a, 0] < 15:
        return None
    return p[a:b + 1]


def refine(image, x, y, sign, scale):
    """Look just across the rim for shaded enamel, mucosa or the cavity.

    A relative red-channel trough can mark a shadow above the upper teeth.
    At the bottom, blue returns to the lip as the ivory band ends. Inspect
    both sides of the boundary. A tooth face is bright on both sides.
    """
    offsets = np.arange(-10, 11)[:, None] * (0.6 * scale)
    coords = y + offsets * sign
    # Pixel-edge camera coordinates to pixel-center coordinates for remap.
    xm = np.broadcast_to(x - 0.5, coords.shape).astype("f")
    rgb = cv2.remap(image, xm, (coords - 0.5).astype("f"), cv2.INTER_LINEAR)
    row = rgb.astype("f")
    outer, center, inner = row[:-8], row[4:-4], row[8:]
    r, g, b = np.moveaxis(outer - inner, -1, 0)
    red, blue = r - g, b - g
    shadow = outer[..., 0] - center[..., 0]
    if sign > 0:
        score = 0.018 * shadow + 0.021 * red + 0.016 * blue + 0.003 * r
    else:
        score = 0.022 * red + 0.042 * blue + 0.009 * r
    # Smooth the likelihood along the projected tangent, without blurring
    # the physical curve in the vertical direction.
    score = cv2.GaussianBlur(score, (5, 1), 0.96)
    delta = offsets[4:-4]
    score = np.clip(score, -2.5, 3.5) - 0.5 * (delta / (1.55 * scale)) ** 2
    weights = np.exp(score - score.max(axis=0))
    correction = (weights * delta).sum(0) / weights.sum(0)
    return y + sign * correction


def margins(image, xy, sigma, indices, scale):
    """Measure the common visible interval. Fall back when GLR has no usable opening."""
    rims = [visible(xy[ids], sigma[ids]) for ids in indices]
    if any(r is None for r in rims):
        return None
    left = max(r[0, 0] for r in rims)
    right = min(r[-1, 0] for r in rims)
    if right - left < 16 or left < 1 or right > image.shape[1] - 1:
        return None
    x = np.linspace(left, right, 25)
    y = np.stack([np.interp(x, *r.T) for r in rims])
    if y.min() < 10 or y.max() > image.shape[0] - 10 or np.median(y[1] - y[0]) < 6 * scale:
        return None
    top = refine(image, x, y[0], 1., scale)
    bottom = refine(image, x, y[1], -1., scale)
    return np.stack([np.column_stack([x, top]), np.column_stack([x, np.maximum(top, bottom)])])

def measure_open_study(z, frames, valid, glr, study, sensor):
    """Correct the wet boundary for the held grin and jaw, before resampling.

    The common visible domain can be narrower than the lip corners. Keep the
    original pixel detector when a frame lacks an independently supported arc.
    """
    if study not in (2, 3):
        raise ValueError("Expected an open-mouth study")
    indices = lip_samples(glr["landmark_indices"])
    xy = glr[f"stereo{study}_xy"][valid]
    sigma = glr[f"stereo{study}_sig"][valid]
    if sensor is not None:
        xy = xy * sensor[0, 0] + sensor[:2, 2]
    corrected = np.zeros(len(valid), dtype=bool)
    for j, frame in enumerate(valid):
        points = margins(frames[frame], xy[j], sigma[j], indices, frames.shape[1] / 720.0)
        if points is None:
            continue
        z["lip_xy"][j] = points
        z["lip_closed"][j] = False
        z["lip_gap"][j] = np.median(points[1, 8:-8, 1] - points[0, 8:-8, 1])
        corrected[j] = True
    z["measured_wet_rim"] = corrected

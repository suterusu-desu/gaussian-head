"""Training-only geometric evidence for visible sclera missed by the contour tracker.

A lid crease can be stronger than the actual aperture edge. Require agreement
between the current photograph, an independent landmark estimate and the
tracked eye before supplementing the measured aperture. No pixel or weight
from another frame is used, and this signal never becomes an actor feature.
"""

from __future__ import annotations

import numpy as np

_LIDS = (
    ((33, 246, 161, 160, 159, 158, 157, 173, 133), (33, 7, 163, 144, 145, 153, 154, 155, 133)),
    ((362, 398, 384, 385, 386, 387, 388, 466, 263), (362, 382, 381, 380, 374, 373, 390, 249, 263)),
)


def _ramp(z):
    t = np.clip(z, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _inside(mask, span, area, width, height):
    import cv2

    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    large = (
        (stats[:, cv2.CC_STAT_AREA] >= area * span**2)
        & (stats[:, cv2.CC_STAT_WIDTH] >= width * span)
        & (stats[:, cv2.CC_STAT_HEIGHT] >= height * span)
    )
    large[0] = False
    margin = cv2.distanceTransform(large[labels].astype(np.uint8), cv2.DIST_L2, 5)
    return _ramp((margin - 1.0) / max(1.0, 0.022 * span))


def _eye(seq, i, side):
    m = seq.observed
    if m["eye_closed"][i, side]:
        return None
    span = float(m["eye_span"][i, side])
    gap = float(m["eye_gap"][i, side])
    confidence = float(m["eye_conf"][i, side])
    trust = float(m["iris_conf"][i, side])
    light = float(m["glint_conf"][i, side])
    if not np.isfinite([span, gap, confidence, trust, light]).all():
        return None
    if span < 40 or gap < 0.23 * span or confidence < 0.70 or trust < 0.47:
        return None
    hints = seq.hints[i]
    if hints.ndim != 2 or hints.shape[1] != 2 or len(hints) < 474:
        return None
    seed = hints[np.asarray(_LIDS[side])]
    guess = hints[468 + 5 * side]
    center = m["iris_xy"][i, side]
    spot = m["glint_xy"][i, side]
    up, low = m["eye_xy"][i, side]
    if not all(np.isfinite(v).all() for v in (seed, guess, center, up, low)):
        return None
    if light > 0.13 and not np.isfinite(spot).all():
        return None
    if np.linalg.norm(center - guess) > 0.095 * span:
        return None
    if np.any(np.diff(up[:, 0]) <= 0) or np.any(np.diff(low[:, 0]) <= 0):
        return None

    # A narrow corridor above the measured lid allows for a missed strip.
    left, right = int(np.floor(up[0, 0])), int(np.ceil(up[-1, 0]))
    top = int(np.floor(up[:, 1].min() - 0.12 * span))
    bottom = int(np.ceil(low[:, 1].max() + 0.02 * span))
    if min(left, top) < 0 or max(right, bottom) > 720 or bottom <= top or right - left < 0.5 * span:
        return None
    y, x = np.mgrid[top:bottom, left:right]
    hi, lo = (np.interp(x, *v[np.argsort(v[:, 0], kind="stable")].T) for v in seed)
    upper, lower = np.interp(x, *up.T), np.interp(x, *low.T)
    clearance = np.minimum(x - up[0, 0], up[-1, 0] - x) / span
    middle = clearance[0] >= 0.25
    if not middle.any() or np.median((lo - hi)[0, middle]) < 0.15 * span:
        return None
    region = (
        (clearance > 0.050)
        & (lo - hi > 0.13 * span)
        & (lower - upper > 0.14 * span)
        & (y > hi - 0.062 * span)
        & (y > upper - 0.105 * span)
        & (y < lo + 0.003 * span)
        & (y < lower - 0.016 * span)
    )
    radius = np.hypot(x - center[0], y - center[1]) / span
    image = seq.image(i)
    r, g, b = image[y, x].astype(np.float32).transpose(2, 0, 1)
    clear = (g > 109) & (b > 98) & (r - g < 20) & (r - b < 26) & (b - r < 3) & (g - b < 20) & (g < 211)
    white = _inside(region & clear & (radius > 0.160), span, 0.015, 0.085, 0.118)
    if not np.any(white > 0):
        return None

    # A dark pupil corroborates an open eye but is never a positive target.
    dark = (r < 71) & (g < 61) & (b < 65) & (r - g < 19) & (r - b < 21) & (b - r < 5)
    iris = region & dark & (radius < 0.158) & (y > hi + 0.019 * span) & (y < lo - 0.024 * span)
    if not np.any(_inside(iris, span, 0.021, 0.142, 0.135) > 0):
        return None

    # Suppress the limbus, measured light and possible cool glints. The blue
    # channel alone is ambiguous far from the iris, especially in side views.
    cool = (b > 186) & (r < 199)
    white *= _ramp((radius - np.where(cool, 0.258, 0.201)) / 0.054)
    if light > 0.13:
        white *= _ramp((np.hypot(x - spot[0], y - spot[1]) / span - 0.106) / 0.042)
    strength = 0.85 * min(confidence, 1.0) * _ramp((span - 39.0) / 13.0)
    strength *= _ramp((gap / span - 0.218) / 0.08) * _ramp((trust - 0.43) / 0.32)
    weight = strength * white * _ramp((clearance - 0.051) / 0.051)
    keep = (weight > 0.02) & (x >= 2) & (x < 718) & (y >= 2) & (y < 718)
    u, v = x[keep], y[keep]
    if not len(u):
        return None
    # Check the full source neighborhood, even at a corridor boundary.
    dy, dx = np.mgrid[-2:3, -2:3]
    patch = image[v[:, None] + dy.ravel(), u[:, None] + dx.ravel()].astype(np.float32)
    neutral = (patch.mean(2) > 88) & (np.ptp(patch, axis=2) < 34)
    inside = neutral.sum(1) >= 19
    return np.stack([u[inside], v[inside]], 1), weight[keep][inside].astype(np.float32)


def visibility_gains(seq, i, xy, weights):
    """Return only new positive weight beyond existing training aperture evidence."""
    if not 0 <= i < seq.size or seq.check[i]:
        raise ValueError("Expected an admitted training observation for sclera visibility")
    empty = np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    # The first held study is a known closure. Near profile, foreshortening
    # makes pupil clearance unreliable even when the observed eye is open.
    if seq.kind[i] == 1 or not np.isfinite(seq.wpi[i]).all() or seq.wpi[i, 2, 2] < 0.60:
        return empty
    groups = [e for side in (0, 1) if (e := _eye(seq, i, side)) is not None]
    if not groups:
        return empty
    coords, proposed = (np.concatenate(q) for q in zip(*groups, strict=True))
    ids = coords[:, 1] * 720 + coords[:, 0]
    if len(groups) > 1 and len(np.unique(ids)) != len(ids):
        return empty
    if len(xy):
        original = xy[:, 1] * 720 + xy[:, 0]
        order = np.argsort(original)
        ordered = original[order]
        pos = np.searchsorted(ordered, ids).clip(max=len(ordered) - 1)
        proposed -= np.where(ordered[pos] == ids, weights[order[pos]], 0.0)
    valid = proposed > 0.015
    return coords[valid], proposed[valid]

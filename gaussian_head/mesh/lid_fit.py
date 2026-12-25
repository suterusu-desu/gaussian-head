# SPDX-License-Identifier: MIT
"""Periorbital controls measured from the lid margins and crease of the GNM head.

The fields and their amplitudes come from Humanoit's ``head/ocular.js`` (MIT,
(c) 2026 Avetis Zakharyan and Humanoit contributors). The source writes them in
coordinates of its own template: a parabola stands in for the lash line and the
fold sits four millimetres above it. Here every coordinate is measured on the
subject, from chains of mesh vertices on the margins and the crease.

``up`` and ``front`` are unit axes of the head in the mesh frame, lengths in mm.
Controls run from -1 to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .curve_fit import densify
from .surface import unit

CONTROLS = (
    "fold",
    "hood",
    "fold_height",
    "pad",
    "volume",
    "trough",
    "upper",
    "lower",
    "medial_canthus",
    "lateral_canthus",
    "span",
)


def bell(x):
    return np.exp(-np.square(x))


def smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class LidCoordinates:
    """Per vertex: place along the lid and distances to its three landmark lines."""

    along: np.ndarray  # 0 at the inner corner, 1 at the outer corner
    span: float  # corner to corner
    crease: np.ndarray  # signed distance from the crease, above it positive
    upper: np.ndarray  # above the upper margin positive
    lower: np.ndarray  # below the lower margin positive


def _signed(points, line, up, front):
    """Distance from a polyline across the lid, positive towards ``up``."""
    from scipy.spatial import cKDTree

    line = densify(line, 0.2)
    # Straight ends keep the distance smooth beside the corners.
    k = min(15, len(line) - 1)
    reach = np.arange(0.2, 25, 0.2)[:, None]
    head, tail = unit(line[[0]] - line[[k]]), unit(line[[-1]] - line[[-1 - k]])
    line = np.vstack((line[0] + reach[::-1] * head, line, line[-1] + reach * tail))
    tangent = unit(
        np.gradient(gaussian_filter1d(line, 5, axis=0, mode="nearest"), axis=0)
    )
    # Perpendicular to the line within the sheet that faces forward.
    across = unit(np.cross(front, tangent))
    across *= np.where((across @ up) < 0, -1, 1)[:, None]
    _, k = cKDTree(line).query(points)
    d = points - line[k]
    s = (d * across[k]).sum(1)
    depth = d @ front
    return np.sign(s) * np.sqrt(s * s + np.minimum(np.abs(depth), np.abs(s)) ** 2)


def coordinates(vertices, upper, lower, crease, up, front):
    """Measure lid coordinates. Chains run from the inner to the outer corner."""
    v = np.asarray(vertices, float)
    up, front = np.asarray(up, float), np.asarray(front, float)
    if abs(up @ front) > 0.05 or not np.allclose(
        [up @ up, front @ front], 1, atol=1e-6
    ):
        raise ValueError("Expected orthogonal unit head axes")
    du = _signed(v, v[np.asarray(upper)], up, front)
    dl = _signed(v, v[np.asarray(lower)], up, front)
    dc = _signed(v, v[np.asarray(crease)], up, front)
    a, b = v[upper[0]], v[upper[-1]]
    width = float(np.linalg.norm(b - a))
    if not 10 < width < 60:
        raise ValueError("Implausible eye opening")
    return LidCoordinates((v - a) @ (b - a) / width**2, width, dc, du, -dl)


def fields(c, *, fold_width=1.23, fold_fade=6.0, support=None):
    """Named weight fields. The fold defaults are the source values, a soft groove
    that fades over the last 6 mm at both corners."""
    if not min(fold_width, fold_fade) > 0:
        raise ValueError("Invalid fold width")
    x = (c.along - 0.5) * c.span  # mm from the middle of the opening
    half = c.span / 2
    edge = 1.0 if support is None else np.asarray(support, float)
    beyond = half + 1.5 - np.abs(x)
    span = smooth(beyond / 6) * edge
    above = smooth((c.upper - 0.6) / 1.2)
    return {
        # Steep below the hood, gentle towards the lashes.
        "fold": smooth(beyond / fold_fade)
        * edge
        * above
        * np.where(
            c.crease > 0,
            bell(c.crease / (0.55 * fold_width)),
            bell(c.crease / fold_width),
        ),
        "hood": span
        * above
        * bell((c.crease - 1.8) / 2.8)
        * smooth((c.crease + 0.4) / 0.9),
        "fold_height": span
        * bell((c.crease - 0.25) / 3.68)
        * smooth((c.upper - 1) / 2.8),
        "pad": span * bell((c.lower - 2.15) / 2.12) * smooth(c.lower / 0.8),
        "volume": edge * bell((x + 3 - half / 7) / 13) * bell((c.lower - 6) / 4.7),
        "trough": edge
        * bell((x + 7) / 9)
        * bell((c.lower - 7.6 - 0.44 * (x + 7)) / 2.6),
        # Each lid moves on its own side of the middle of the opening.
        "upper": span
        * bell(np.maximum(0, c.upper) / 3.4)
        * smooth((c.upper - c.lower) / 3),
        "lower": span
        * bell(np.maximum(0, c.lower) / 3.5)
        * smooth((c.lower - c.upper) / 3),
        "medial_canthus": edge
        * bell((x + half) / 7.8)
        * bell(np.minimum(c.upper, c.lower) / 8),
        "lateral_canthus": edge
        * bell((x - half) / 9)
        * bell(np.minimum(c.upper, c.lower) / 9),
    }


def apply(c, w, controls, up, front, *, radius=13.0, out=None):
    """Displacement of the rest shape and the part that fades as the eye closes.

    Returned separately, as in the source: a wider opening belongs to the open
    eye, so closing must take it back or the lids no longer meet. ``out`` is
    the lateral unit axis (inner towards outer corner).
    """
    unknown = set(controls) - set(CONTROLS)
    if unknown:
        raise ValueError(f"Unknown lid control: {sorted(unknown)}")
    g = {k: float(controls.get(k, 0)) for k in CONTROLS}
    if not all(np.isfinite(v) and abs(v) <= 1 for v in g.values()):
        raise ValueError("Lid controls run from -1 to 1")
    up, front = np.asarray(up, float), np.asarray(front, float)
    out = np.cross(up, front) if out is None else np.asarray(out, float)
    relief = (
        -0.85 * w["fold"] * g["fold"]
        + 0.96 * w["hood"] * g["hood"]
        + 1.05 * w["pad"] * g["pad"]
        + 1.48 * w["volume"] * g["volume"]
        - 1.28 * w["trough"] * g["trough"]
    )
    rise = 2.66 * w["fold_height"] * g["fold_height"] - 0.86 * w["hood"] * g["hood"]
    rest = relief[:, None] * front + rise[:, None] * up
    inner = g["medial_canthus"]
    vertical = (0.62 if inner > 0 else 1.9) * inner * w["medial_canthus"]
    vertical = vertical + 2.45 * g["lateral_canthus"] * w["lateral_canthus"]
    lateral = g["span"] * (1.8 * w["lateral_canthus"] - w["medial_canthus"])
    lift = 1.95 * g["upper"] * w["upper"] + 1.42 * g["lower"] * w["lower"]
    # The lid turns about the globe: a rise near the margin also moves back.
    x = (c.along - 0.5) * c.span
    height = 0.5 * (c.upper - c.lower)
    corner = -(vertical * height + lateral * x) / 22
    rest = rest + 0.27 * (
        vertical[:, None] * up + lateral[:, None] * out + corner[:, None] * front
    )
    mobile = (lift + 0.73 * vertical)[:, None] * up
    mobile = mobile + (0.73 * corner - lift * height / radius)[:, None] * front
    mobile = mobile + 0.73 * lateral[:, None] * out
    return rest, mobile


def closing(vertices, opening, closure):
    """Neutral with its extra opening withdrawn by the amount the eye is shut."""
    k = np.asarray(closure, float)
    if np.any((k < 0) | (k > 1)) or np.shape(opening) != np.shape(vertices):
        raise ValueError("Closure runs from 0 to 1")
    return vertices - k * opening

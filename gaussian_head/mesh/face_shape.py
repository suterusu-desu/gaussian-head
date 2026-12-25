# SPDX-License-Identifier: MIT
"""Bind the cheek, lip, jaw and brow controls to the GNM head.

The formulas live in :mod:`gaussian_head.mesh._support.mechanics` (ported from Humanoit,
MIT). They are written in millimetres of that project's template. This module
measures the eyes and the lip seam of a GNM head from its vertex groups, maps
between the two frames, and returns bounded offsets that never touch the
eyeballs, the lids, the ears or the inside of the mouth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._support import mechanics
from .surface import unit

# Eye centre and lip seam of the source template, in mm.
EYE = np.array([32.0, 8.0])
SEAM = -63.2
LIP_FRONT = 125.0

PROTECTED = (
    "eyes",
    "eye_sockets",
    "eyelid_keepabove",
    "eyelid_shrinkwrap",
    "eyelid_thickness",
    "ears",
    "mouth_sock",
    "teeth",
    "gums",
    "tongue",
)


@dataclass(frozen=True)
class Face:
    """GNM vertices in template coordinates: x to the subject's left, y up, z front."""

    points: np.ndarray
    axes: np.ndarray  # mesh-frame directions of x, y and z
    scale: float  # template mm per head mm
    skin: np.ndarray  # exterior skin that may move
    regions: dict

    def offset(self, delta):
        """Mesh-frame displacement in mm of an offset in template coordinates."""
        return (np.asarray(delta, float) / self.scale) @ self.axes


def seam_height(points, upper, lower, x, band=2.5):
    """Median height between the two lips near the lateral positions ``x``."""
    out = np.empty(len(x))
    for k, c in enumerate(x):
        near = np.abs(np.abs(points[:, 0]) - c) < band
        u, w = points[near & upper], points[near & lower]
        if len(u) < 2 or len(w) < 2:
            out[k] = np.nan
            continue
        front = max(u[:, 2].max(), w[:, 2].max()) - 6
        a, b = u[u[:, 2] > front], w[w[:, 2] > front]
        out[k] = 0.5 * (a[:, 1].min() + b[:, 1].max()) if len(a) and len(b) else np.nan
    ok = np.isfinite(out)
    if ok.sum() < 2:
        raise ValueError("The lips were not found")
    return np.interp(x, np.asarray(x)[ok], out[ok])


def face(surface, frame, vertices=None):
    """Measure a :class:`Face` from a GNM surface and its upright registration."""
    v = surface.vertices if vertices is None else np.asarray(vertices, float)
    q = frame.upright(v) * [1, -1, -1]
    origin = frame.from_upright(np.zeros((1, 3)))
    axes = unit(frame.from_upright(np.diag([1.0, -1.0, -1.0])) - origin)
    g = {str(n): surface.group(n) > 0.5 for n in surface.group_names}
    left, right = (q[g["corneas"] & (np.sign(q[:, 0]) == s)].mean(0) for s in (1, -1))
    middle = 0.5 * (left + right)
    q = q - [middle[0], 0, 0]
    seam = seam_height(q, g["upper_lip"], g["lower_lip"], np.array([0.0, 3.0]))[0]
    # The eye to mouth distance sets the scale. It varies less with expression
    # and fat than any width of the face.
    scale = (EYE[1] - SEAM) / (middle[1] - seam)
    if not 0.7 < scale < 1.4:
        raise ValueError("Implausible face proportions")
    lips = (g["upper_lip"] | g["lower_lip"]) & (np.abs(q[:, 0]) < 6)
    front = q[lips, 2].max()
    p = q * scale
    p[:, 1] += SEAM - seam * scale
    p[:, 2] += LIP_FRONT - front * scale
    keep = np.zeros(len(v), bool)
    for name in PROTECTED:
        if name in g:
            keep |= g[name]
    return Face(p, axes, float(scale), g["skin_exterior"] & ~keep, g)


def _taper(f, surface, rings=3):
    """0 on protected parts, rising to 1 within a few rings of free skin."""
    from .relief import neighborhood, relax

    w = relax(f.skin.astype(float), neighborhood(surface), rings)
    return np.where(f.skin, np.clip(2 * w - 1, 0, 1), 0)


def fairing_zone(f):
    """Where skin may be faired: forehead, cheeks and chin, 0 to 1.

    Leaves the lip border, eyes, nose, ears and neck alone. Port of
    ``smoothZone`` in ``head/smoothing.js`` (Humanoit, MIT).
    """
    x, y, z = f.points.T
    x = abs(x)

    def rise(a, b, v):
        return mechanics.ease((v - a) / (b - a))

    forehead = rise(29, 49, y) * rise(113, 80, y) * rise(65, 42, x) * rise(60, 88, z)
    cheek = rise(20, 32, x) * rise(65, 53, x) * rise(-7, -22, y) * rise(-110, -93, y)
    chin = rise(-78, -89, y) * rise(-111, -101, y) * rise(46, 34, x)
    mouth = ((x / 31) ** 4 + ((y - SEAM) / 18) ** 4) ** 0.25
    lower = np.maximum(cheek, chin) * rise(52, 78, z) * rise(0.99, 1.25, mouth)
    return np.where(forehead > 0, forehead, lower) * f.skin


def cheeks(f, surface, controls):
    """Offsets in mm for ``{"left": {...}, "right": {...}}`` cheek controls."""
    out = np.zeros_like(f.points)
    taper = _taper(f, surface)
    x, y, z = f.points.T
    for side, sign in (("left", 1), ("right", -1)):
        c = controls.get(side)
        if not c or not any(c.get(k) for k in ("buccal", "malar", "transfer")):
            continue
        u = 0.72 * (abs(x) - 49) - 0.694 * (z - 94)
        # Tethers: oral commissure, orbital margin, jaw edge and rear cheek.
        gate = (
            mechanics.ease((abs(x) - 25) / 12)
            * mechanics.ease((z - 40) / 18)
            * mechanics._ramp(y, -84, -7, 14)
            * mechanics._ramp(u, -34, 63, 16)
            * (np.sign(x) == sign)
            * taper
        )
        tri = surface.tri[(gate[surface.tri] > 0).all(1)]
        if not len(tri):
            raise ValueError("The cheek was not found")
        h = mechanics.cheek_compartments(
            f.points, tri, u, y, c, (gate > 0).astype(float)
        )
        out += (h * gate)[:, None] * [sign * 0.53, 0, 0.848]
    return f.offset(out)


def lips(f, surface, controls):
    """Offsets in mm for named lip profiles, the same on both sides or per side."""
    x, y, z = f.points.T
    stations = np.arange(0.0, 27.0, 2.0)
    seam = seam_height(
        f.points, f.regions["upper_lip"], f.regions["lower_lip"], stations
    )
    line = np.interp(abs(x), stations, seam)
    d = y - line
    rims = []
    for name, sign in (("upper_lip", 1), ("lower_lip", -1)):
        m = f.regions[name] & f.skin
        edge = []
        for s in stations:
            near = m & (abs(abs(x) - s) < 2.5)
            edge.append(np.max(sign * d[near]) if near.any() else np.nan)
        edge = np.asarray(edge)
        ok = np.isfinite(edge)
        rims.append(np.interp(abs(x), stations[ok], edge[ok]))
    access = mechanics.ease((z + 0.021 * x * x - 111) / 12)
    near = (abs(x) < 26) & (y > -90) & (y < -39) & f.skin
    sides = (
        controls
        if {"left", "right"} & set(controls)
        else {"left": controls, "right": controls}
    )
    t = mechanics.ease((x + 4) / 8)
    out = np.zeros_like(f.points)
    for side, share in (("left", t), ("right", 1 - t)):
        if not sides.get(side):
            continue
        rise, front = mechanics.lip_profiles(x, d, *rims, sides[side])
        out[:, 1] += share * rise
        out[:, 2] += share * front
    return f.offset(out * (access * near)[:, None])


def jaw(f, surface, left, right=None):
    """Neutral jaw offsets in mm. Both dental arches move with the skin."""
    g = f.regions
    dental = np.full(len(f.points), np.nan)
    dental[g["upper_teeth_and_gums"]] = 0
    dental[g["lower_teeth_and_gums"] | g["tongue"]] = 1
    d = mechanics.jaw_shape(
        f.points, left, left if right is None else right, dental=dental
    )
    d[g["eyes"] | g["eye_sockets"] | g["ears"]] = 0
    return f.offset(d)


def safe_move(vertices, offset, tri, share=1.0):
    """Largest part of an offset that turns no triangle over, and that part."""
    ids = np.flatnonzero(np.linalg.norm(offset, axis=1) > 1e-9)
    if not len(ids):
        return vertices.copy(), 1.0
    hit = np.zeros(len(vertices), bool)
    hit[ids] = True
    local = tri[hit[tri].any(1)]
    t = mechanics.largest_safe(
        lambda k: not mechanics.folded(vertices, vertices + share * k * offset, local)
    )
    return vertices + share * t * offset, share * t

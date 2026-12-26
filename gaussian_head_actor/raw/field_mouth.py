"""Seed the moving lip roll, dental arches and inner mouth in metric GNM coordinates."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK
from .field_eyes import _area, _sample


def mouth_samples(rig, rng, *, shell=None):
    """Separate material from motion. Each arch carries both enamel and gingiva."""
    v, f, g = rig.V_rest_np, rig.F_np, rig.G
    tri = v[f]
    area = _area(tri)
    soft = g["mouth_sock"][f]
    boundary = f[soft.any(1) & ~soft.all(1)]
    rim = np.unique(boundary[~g["mouth_sock"][boundary]])
    if not len(rim):
        raise ValueError("Missing exterior vermilion boundary")
    # Measure the corrected face centres against the original rim. Using an
    # already collapsed rim here discards the outer edges of the rolling lip.
    if shell is None:
        shell = v
    if shell.shape != v.shape or not np.isfinite(shell[rim]).all():
        raise ValueError("Invalid neutral lip shell")
    gap = cKDTree(shell[rim]).query(tri.mean(1))[0]
    roll = g["skin_exterior"][f].all(1) & (gap < 6.7)
    # Some GNM exports wrap all UVs into a single tile. Reconstruct the
    # dental island from its two anatomical components on the indexed mesh.
    arch = g["upper_teeth_and_gums"][f].all(1) | g["lower_teeth_and_gums"][f].all(1)
    crown = arch & (g["teeth"][f].sum(1) >= 2)
    tongue = g["tongue"][f].all(1)
    # Include the extra moving-lip support in the initial area budget.
    return _sample(area, roll, 11.3, 2, rng, 2, 0.29, 0.22), [
        _sample(area, soft.any(1), 1.55, 2, rng, 5, 0.71, 0.69),
        _sample(area, crown, 4.3, 2, rng, 6, 0.44, 0.88),
        _sample(area, arch & ~crown, 1.7, 2, rng, 7, 0.65, 0.84),
        _sample(area, tongue, 2.1, 1, rng, 8, 0.58, 0.90),
    ]


def lip_color(x, W, K, frames):
    """Initialize the exterior lip from close-to-frontal neutral training views."""
    from .field_attach import _photo

    valid = np.setdiff1d(np.arange(len(W)), DEFAULT_NEUTRAL_CHECK)
    total = np.zeros_like(x)
    weight = np.zeros((len(x), 1), dtype=x.dtype)
    for i in valid[np.argsort(-W[valid, 2, 2], kind="stable")[:6]]:
        rgb, ok, _ = _photo(x, W[i], K[i] if K.ndim == 3 else K, frames[i])
        total[ok] += rgb[ok]
        weight[ok] += 1.0
    observed = weight[:, 0] > 0
    if not observed.any():
        raise ValueError("No neutral lip observations")
    total[observed] /= weight[observed]
    if not observed.all():
        near = cKDTree(x[observed]).query(x[~observed])[1]
        total[~observed] = total[observed][near]
    return total


def mouth_color(x, kind, samples):
    """Estimate each tissue's radiance from measured open-mouth photographs.

    A front-facing crown can provide an illuminated albedo prior for another
    tooth. Its outgoing light must still decrease with depth inside the mouth.
    """
    out = np.empty((len(kind), 3), "f")
    if samples.shape[1:] != out.shape or not np.isin(kind, (5, 6, 7, 8)).all():
        raise ValueError("Expected paired oral material observations")
    for tag in (5, 6, 7, 8):
        select = kind == tag
        if not select.any():
            continue
        rgb = samples[:, select].reshape(-1, 3)
        rgb = rgb[np.isfinite(rgb).all(1)]
        if not len(rgb):
            raise ValueError("Missing measured oral material")
        r, g, b = rgb.T
        brightness = rgb.mean(1)
        if tag == 6:
            score = brightness - 0.7 * np.abs(r - b)
        elif tag == 5:
            score = -brightness
        else:
            score = r - 0.5 * (g + b)
        color = np.median(rgb[score >= np.quantile(score, 0.85)], axis=0)
        depth = -x[select, 2]
        if tag in (6, 7):
            gain = np.clip((depth - 64.0) / 25.0, 0.1, 1.0)
        elif tag == 8:
            gain = np.clip((depth - 62.0) / 23.0, 0.055, 1.0) ** 1.8
        else:
            gain = np.ones_like(depth)
        out[select] = color * gain[:, None]
    return out

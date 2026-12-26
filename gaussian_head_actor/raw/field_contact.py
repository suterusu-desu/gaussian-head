"""Restore the neutral vermilion seam before binding free Gaussians."""

import numpy as np

from .geometry import triangulate
from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK


def seam_height(xy, W, K, excluded=()):
    """Intersect paired inner margins across the frontal portion of the neutral orbit."""
    W, K = np.asarray(W), np.asarray(K)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (len(W), 3, 3))
    pairs = np.array([[81, 178], [82, 87], [13, 14], [312, 317], [311, 402]])
    xy = np.asarray(xy, dtype=float)
    pts = xy[:, pairs.ravel()]
    use = (W[:, 2, 2] > 0.85) & np.isfinite(pts).all((1, 2))
    use[np.asarray(excluded, dtype=int)] = False
    width = np.linalg.norm(xy[:, 291] - xy[:, 61], axis=-1)
    gap = np.linalg.norm(xy[:, 13] - xy[:, 14], axis=-1)
    use &= (width > 8) & (gap < 0.055 * width)
    if use.sum() < 6:
        raise ValueError("Need paired, closed neutral mouth observations for contact")
    v, conf = triangulate(pts[use], np.ones(pts[use].shape[:2]), W[use], K[use])
    valid = (conf.reshape(-1, 2) > 0).all(1)
    heights = v[:, 1].reshape(-1, 2)[valid].mean(1)
    if len(heights) < 3 or not np.isfinite(heights).all():
        raise ValueError("Unreliable neutral lip height")
    return float(np.median(heights))


def separate(vertices, groups, height):
    """Keep intact lip vertices and restore crossed margins on their own side in millimetres."""
    out = vertices.copy()
    upper, lower = groups["upper_lip"], groups["lower_lip"]
    if not (upper.any() and lower.any()) or (upper & lower).any() or not np.isfinite(height):
        raise ValueError("Invalid lip contact groups or height")
    if height < out[upper, 1].min() or height > out[lower, 1].max():
        raise ValueError("Observed mouth lies outside the modeled lip region")
    for sign, mask in ((-1, upper), (1, lower)):
        offset = sign * (vertices[mask, 1] - height)
        out[mask, 1] = height + sign * np.maximum(offset, 0.22 + 0.15 * np.maximum(0.0, -offset))
    return out


def contact_rest(rig, W, K, root):
    from .field_eyes import rebind_rest

    with np.load(root / "neutral_landmarks.npz", allow_pickle=False) as data:
        h = seam_height(data["xy"], W, K, DEFAULT_NEUTRAL_CHECK if len(W) == 361 else ())
    v = separate(rig.V_rest_np, rig.G, h)
    print("Neutral lip seam height (mm)", round(h, 4), flush=True)
    return rebind_rest(rig, v)

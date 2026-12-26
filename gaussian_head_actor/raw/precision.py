"""Precision of GNM v4 GLR correspondences shared by all raw fitting modes."""

from __future__ import annotations

import numpy as np

BROWS = ("left_brow_region", "middle_brow_region", "right_brow_region")
GLR_REFINEMENTS = 1
GLR_PRESET = "vit_large"


def check_glr(archive):
    """An old detector cache can share every source hash with a fresh fit."""
    message = "Expected GLR ViT-Large with one refinement. Rebuild the landmarks and dependent stages."
    if "preset" not in archive or "refinement_steps" not in archive:
        raise ValueError(message)
    tag, count = archive["preset"], archive["refinement_steps"]
    if (tag.shape != () or count.shape != () or count.dtype.kind not in "iu"
            or tag.item() != GLR_PRESET or count.item() != GLR_REFINEMENTS):
        raise ValueError(message)


def check_glr_file(path):
    with np.load(path, allow_pickle=False) as archive:
        check_glr(archive)


def anatomical_precision(lm, groups):
    """Precompute one per-marker table for held, gaze and temporal solves.

    The v4 margin mask comes from GNM Prediction's extra vertex groups.
    The head NPZ on its own does not contain this correspondence.
    """
    lid = np.asarray(groups["eyelid_keepabove"])[lm] > 0.5
    brow = np.logical_or.reduce([np.asarray(groups[key])[lm] > 0.5 for key in BROWS])
    # Two center samples also belong to the outer brow sets (13 + 9 + 13 - 2).
    if len(lm) != 729 or lid.sum() != 76 or brow.sum() != 33 or np.any(lid & brow):
        raise ValueError("Expected GNM v4's 729 landmarks, 76 lid and 33 distinct brow samples")
    part = np.full(len(lm), 0.35, dtype=np.float32)
    for key, emphasis in (
        ("eyelid_keepabove", 3.5),
        ("eye_interiors", 3.5),
        ("upper_lip", 2.5),
        ("lower_lip", 2.5),
        ("upper_teeth_and_gums", 3.0),
        ("lower_teeth_and_gums", 3.0),
        ("tongue", 2.5),
        *((key, 1.8) for key in BROWS),
        ("nose_region", 1.0),
        ("left_cheek_region", 0.6),
        ("right_cheek_region", 0.6),
    ):
        keep = np.asarray(groups[key])[lm] > 0.5
        part[keep] = np.maximum(part[keep], emphasis)
    part[lid] *= 6.0
    part[brow] *= 2.5
    for key in ("ears", "left_parotid_region", "right_parotid_region"):
        part[np.asarray(groups[key])[lm] > 0.5] = 0.0
    return part


def sensor_sigmas(xy, sigmas, *, size=(720, 720), padded=False):
    """Give extrapolations beyond the photographed pixels zero precision."""
    width, height = size
    if padded and size != (720, 720):
        raise ValueError("Only the 720px registration grid contains side padding")
    margin = 90 if padded else 0
    x, y = xy[..., 0], xy[..., 1]
    valid = (x >= margin) & (x < width - margin) & (y >= 0) & (y < height)
    return np.where(valid & np.isfinite(sigmas) & (sigmas >= 0), sigmas, 999.0)


def build_landmark_weights(glr_xy, glr_sig, part, res=720, *, padded=False):
    """Inverse-variance weights on the actual image sensor, zero elsewhere."""
    xy = np.asarray(glr_xy)
    raw = np.asarray(glr_sig, dtype="f")
    if xy.shape != (*raw.shape, 2) or raw.shape[-1] != len(part):
        raise ValueError("Expected one sigma per GLR correspondence")
    raw = sensor_sigmas(xy, raw, size=(res, res), padded=padded)
    valid = raw < 8.5
    sigma = np.where(valid, raw, 1.0).clip(min=1.0)
    return np.where(valid, (0.5 / sigma**2) * part, 0.0).astype("f")

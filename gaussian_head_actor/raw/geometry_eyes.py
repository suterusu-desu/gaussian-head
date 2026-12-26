"""Opt-in bilateral spacing calibration from paired, open neutral iris measurements."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .geometry import project


def spacing_shift(pupils, observed, W, K, *, max_mm=2.5):
    """Fit one signed displacement per globe, cancelling common gaze and camera bias."""
    pupils, observed = np.asarray(pupils, float), np.asarray(observed, float)
    if pupils.shape != (2, 3) or observed.shape != (len(W), 2, 2):
        raise ValueError("Expected two neutral pupil positions and their paired pixel tracks")
    baseline = pupils[1] - pupils[0]
    width = np.linalg.norm(baseline)
    if not 35 < width < 86 or not np.isfinite(observed).all() or len(observed) < 6:
        raise ValueError("Insufficient valid paired eye observations")
    axis = baseline / width
    direction = np.stack([-axis, axis])
    target = observed[:, 1] - observed[:, 0]
    # Reject implausible side ordering before fitting. A reflection of the
    # eyes in image space must never silently become an extreme spacing.
    if np.median(target[:, 0]) <= 0:
        raise ValueError("Iris tracks disagree with the calibrated left/right ordering")

    def residual(theta):
        xy = project(pupils + theta[0] * direction, W, K)
        return xy[:, 1] - xy[:, 0] - target

    max_mm = min(.045 * width, max_mm)
    fit = least_squares(lambda theta: residual(theta).ravel(), np.zeros(1), loss="soft_l1",
                        f_scale=1.5, bounds=(-max_mm, max_mm))
    error = np.linalg.norm(residual(fit.x), axis=1)
    before = np.linalg.norm(residual([0]), axis=1)
    if np.median(error) > 5. or np.median(error) > np.median(before) + .1:
        raise ValueError("Inconsistent multiview iris separation")
    return fit.x[0] * direction, dict(paired_views=len(observed), shift_mm=float(fit.x[0]),
                                      initial_median_px=float(np.median(before)),
                                      fitted_median_px=float(np.median(error)))


def calibrate_spacing(actor, model, groups, data, train, W, K, strength):
    """Translate only the disconnected ocular components, moving each pivot with its globe."""
    points = np.asarray(data["xy"])
    if points.shape[1:] != (478, 2):
        raise ValueError("Iris spacing requires the dense 478-point face detector")
    visible = train & (W[:, 2, 2] > .9) & np.isfinite(points[:, 468:]).all((1, 2))
    for upper, lower, iris in ((159, 145, 468), (386, 374, 473)):
        diameter = np.linalg.norm(points[:, iris+1] - points[:, iris+3], axis=-1)
        opening = points[:, lower, 1] - points[:, upper, 1]
        visible &= (diameter > 4.) & (opening > .38 * diameter)
    mask = [groups["right_eye"], groups["left_eye"]]
    if ((mask[0] & mask[1]).any() or not np.array_equal(mask[0] | mask[1], groups["eyes"])
            or (groups["skin_exterior"] & groups["eyes"]).any()):
        raise ValueError("Expected isolated right and left GNM eye components")
    for side in mask:
        tri = side[model["triangles"]]
        if not (side & groups["pupils"]).any() or (tri.any(1) & ~tri.all(1)).any():
            raise ValueError("Moving that eye would tear the neutral mesh")
    pupils = np.stack([actor["v"][side & groups["pupils"]].mean(0) for side in mask])
    delta, stats = spacing_shift(pupils, points[visible][:, [468, 473]], W[visible], K[visible])
    shift = np.zeros_like(actor["v"])
    for side, d in zip(mask, delta, strict=True):
        shift[side] = strength * d
    actor["v"] += shift
    actor["residual"] += shift
    actor["joints"] += model["joint_regressor"] @ shift
    predicted = project(pupils + strength * delta, W[visible], K[visible])
    target = points[visible][:, [468, 473]]
    discrepancy = (predicted - target)[:, 1] - (predicted - target)[:, 0]
    return dict(stats, strength=strength, applied_median_px=float(np.median(np.linalg.norm(discrepancy, axis=1))))

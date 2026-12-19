"""Keep the photographed aperture through winks, blinks and short partial releases.

A v4 GLR pair estimates the width of a narrow slit, even when a single dark
lash line makes separate photometric edge detection impossible. Use image
evidence to locate the line, the marker pairs for its opening, and the
subject's actual upper and lower 3D margins for contact. No new runtime mesh
or appearance is created. The result stays in the deployed GNM basis.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.optimize import minimize

from .prediction import segments


def measured_width(xy, selection):
    """Signed gap in nominal mm along the normal to the local canthus axis."""
    indices = np.flatnonzero(selection)
    if len(indices) != 38:
        raise ValueError("Expected 38 GLR v4 lid sites on this eye")
    sites = np.asarray(xy)[:, indices]
    # v4 GLR order within either keepabove half. Pair the three central
    # apposed samples in reverse winding. Sites 13 and 33 span about 26 mm.
    axis = sites[:, 13] - sites[:, 33]
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    tangent = axis / np.maximum(length, 1)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1) * np.sign(tangent[:, :1])
    delta = sites[:, [17, 16, 15]] - sites[:, 8:11]
    height = np.median(np.sum(delta * normal[:, None], -1), 1)
    return np.where(length[:, 0] >= 8, 26 * height / np.maximum(length[:, 0], 1), np.nan)


def target_width(gap, closed, take, check):
    """Propagate evidence by at most three frames inside one take and split.

    A wink with a sustained fold over one eye biases the observed separation
    upwards. A fast blink need never close completely. Keep that distinction
    and let adjacent low-aperture samples begin the release progressively.
    """
    if gap.shape != (len(take), 2) or gap.shape != closed.shape or take.shape != check.shape:
        raise ValueError("Invalid lid timing dimensions")

    def smooth(t):
        x = np.clip(t, 0, 1)
        return x * x * (3 - 2 * x)

    output = np.zeros_like(gap, dtype=np.float32)
    breaks = (take[1:] != take[:-1]) | (check[1:] != check[:-1])
    for rows in np.split(np.arange(len(gap)), np.flatnonzero(breaks) + 1):
        detected = closed[rows].astype("f")
        near = maximum_filter1d(detected, 5, axis=0, mode="nearest") > 0.5
        use = (closed[rows] | (near & (gap[rows] < 3.8))) & np.isfinite(gap[rows])
        hold = uniform_filter1d(detected, 7, axis=0, mode="nearest")
        other_open = (gap[rows, ::-1] > 6).astype("f")
        other = uniform_filter1d(other_open, 7, axis=0, mode="nearest")
        wink = smooth((hold - 0.35) / 0.4) * other
        width = np.maximum(0, gap[rows] - 0.54 - 0.32 * hold) * (1 - 0.85 * wink)
        output[rows] = np.where(use, 0.19 + 0.95 * width, 0.0)
    return output


def _interpolate(points, basis, axis):
    order = np.argsort(points[:, 0])
    v, b = points[order], basis[order]
    j = np.clip(np.searchsorted(v[:, 0], axis), 1, len(v) - 1)
    frac = (axis - v[j - 1, 0]) / np.maximum(v[j, 0] - v[j - 1, 0], 0.01)
    t = np.clip(frac, 0, 1)[:, None]
    return v[j - 1] + (v[j] - v[j - 1]) * t, b[j - 1] + (b[j] - b[j - 1]) * t[:, :, None]


def _project(mid, basis, camera):
    hom = mid @ camera[:, :3].T + camera[:, 3]
    if np.min(hom[:, 2]) <= 0:
        raise ValueError("Expected eye in front of capture camera")
    uv = hom[:, :2] / hom[:, 2:]
    jac = (camera[None, :2, :3] - uv[:, :, None] * camera[None, 2, :3]) / hom[:, 2:, None]
    return uv, jac @ basis, camera[1, 1] / hom[:, 2].mean()


def _gram(basis):
    block = basis.reshape(-1, 200)
    return (block.T @ block) / len(block)


def _terms(v, basis, pair, camera, line, target, conf):
    a, b = pair
    lo = max(v[a, 0].min(), v[b, 0].min())
    hi = min(v[a, 0].max(), v[b, 0].max())
    axis = np.linspace(lo + 0.17 * (hi - lo), hi - 0.17 * (hi - lo), 16)
    upper, bu = _interpolate(v[a], basis[a], axis)
    lower, bl = _interpolate(v[b], basis[b], axis)
    uv, derivative, px_mm = _project((upper + lower) * 0.5, (bu + bl) * 0.5, camera)
    visible = (uv[:, 0] > line[:, 0].min()) & (uv[:, 0] < line[:, 0].max())
    measured = np.interp(uv[:, 0], line[:, 0], line[:, 1])
    return (
        np.stack([bl[:, 1] - bu[:, 1], derivative[:, 1]]),
        np.stack([target - (lower[:, 1] - upper[:, 1]), measured - uv[:, 1] - 0.12 * px_mm]),
        np.stack([np.full(16, 0.68), (0.11 + 0.4 * conf) * visible]) / 16,
    )


def _refine(seed, prior, terms, width):
    jac, offset, weight = (np.stack(block).astype(float) for block in zip(*terms))
    mat = jac.reshape(-1, 200)
    scale = np.array([0.4, 1.3])[None, :, None]  # mm of gap, px of seam center
    ref = seed.astype(float)

    def objective(x):
        delta = x - ref
        error = (mat @ delta).reshape(offset.shape) - offset
        residual = error / scale
        penalty = np.sqrt(1 + residual**2)
        grad = (weight / scale) * residual / penalty
        # Signed no-crossing barrier in the same local anatomy as the solve.
        intrusion = np.minimum(error[:, 0] + width[:, None] - 0.075, 0)
        grad[:, 0] += 0.9 * intrusion
        normal = prior @ delta
        cost = delta @ normal + (weight * (penalty - 1)).sum() + 0.45 * (intrusion**2).sum()
        return cost, 2 * normal + grad.ravel() @ mat

    trial = minimize(
        objective, ref, jac=True, bounds=[(-3.5, 3.5)] * 200, method="L-BFGS-B",
        options={"maxiter": 110, "ftol": 1e-8, "maxcor": 14},
    )
    if not np.isfinite(trial.fun) or not np.isfinite(trial.x).all() or trial.status not in (0, 1):
        raise ValueError(f"Unstable moving lid contact: {trial.message}")
    return trial.x.astype("f")


def moving_margin(rig, expression, views, glr):
    """Fit independent upper-GNM rows only where narrow apertures were measured."""
    groups, rest = rig.G, rig.V_rest_np
    indices = glr["landmark_indices"]
    xy = glr["dyn_xy"]
    lid = groups["eyelid_keepabove"]
    sides = (lid & groups["right"], lid & groups["left"])
    height = np.stack([measured_width(xy, half[indices]) for half in sides], axis=1)
    width = target_width(height, views["eye_closed"], views["take"], views["check"])
    frames = np.flatnonzero(np.any(width > 0, 1))
    result = np.empty((len(frames), 200), "f")
    if not len(frames):
        return frames, result
    if expression.shape != (segments()[-1][2], 383) or not np.isfinite(expression).all():
        raise ValueError("Invalid temporal GNM expression")
    curves = [t[2:-2] for pair in rig.eye_rims for t in pair]
    raw = np.concatenate(curves)
    pieces = np.split(np.arange(len(raw)), np.cumsum([len(t) for t in curves])[:-1])
    pairs = [pieces[:2], pieces[2:]]
    # With head pose in the camera, these skin margins have no ocular joint
    # weights. The moving lid is affine in expression at these vertices.
    if np.any(rig.W_lbs_np[2:, raw] > 1e-6):
        raise ValueError("Unexpected ocular skinning on v4 margins")
    coeff = rig.B_exp_np.reshape(383, -1, 3)
    source = expression[frames] @ coeff[:, raw].reshape(383, -1)
    anchors = rest[raw] + source.reshape(len(frames), -1, 3)
    upper = coeff[:200].transpose(1, 2, 0)
    basis = upper[raw]
    brow = groups["left_brow_region"] | groups["middle_brow_region"] | groups["right_brow_region"]
    far = groups["skin_exterior"] & ~(groups["eye_sockets"] | lid) & (rest[:, 2] < -35)
    prior = 0.38 * np.eye(200) / 200 + 0.49 * _gram(upper[far]) + 1.15 * _gram(upper[brow])
    preserve = [2.7 * _gram(basis[np.concatenate(pair)]) for pair in pairs]
    camera = views["K"] @ views["camera"][:, :3]
    center = views["eye_xy"].mean(2)
    confidence = views["eye_conf"]
    for j, f in enumerate(frames):
        normal = prior.copy()
        terms = []
        for side, pair in enumerate(pairs):
            if width[f, side] > 0:
                terms.append(_terms(
                    anchors[j], basis, pair, camera[f], center[f, side], width[f, side], confidence[f, side]
                ))
            else:
                normal += preserve[side]
        result[j] = _refine(expression[f, :200], normal, terms, width[f, width[f] > 0])
    return frames, result

"""Joint calibration of natural blink, gaze follow, contact and squeeze.

The training-only release paths are converted into compact, independent
per-eye GNM controls. No time or camera input is required for playback.
"""

import numpy as np
import torch
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from ..volumetric.controls import (
    _CONTACT_AXIS,
    _CONTACT_GRID,
    _blink_follow_combine,
    _gaze_follow_apply,
    curve,
)
from ..volumetric.optics import anatomy
from .eyelids_fit import Shape, load_geometry, opening, squint
from .expression import expression_vectors


def training_rows(seq, take, indices):
    start, end = seq.ranges[take - 1]
    rows = start + np.asarray(indices, dtype=int)
    if (rows < start).any() or (rows >= end).any() or seq.check[rows].any():
        raise ValueError(f"Missing or held-out calibration samples in take {take}")
    return rows


def release(seq, take):
    """Find the first half-open point after sustained bilateral contact."""
    start, end = seq.ranges[take - 1]
    stop = min(end, start + 100)
    train = ~seq.check[start:stop]
    initial = training_rows(seq, take, np.arange(14))
    gap = seq.observed["eye_gap"]
    rest = np.median(gap[initial], 0)
    if (rest <= 1).any() or not np.isfinite(rest).all():
        raise ValueError(f"Missing neutral opening at the start of take {take}")
    level = np.full(stop - start, np.nan)
    level[train] = (gap[start:stop][train] / rest).mean(1)
    for j in range(10, len(level) - 2):
        # Require the entire donor interval to be in the training split.
        if not train[j - 9 : j + 3].all():
            continue
        if (
            level[j - 1] < 0.49 <= level[j]
            and level[j + 2] > 0.53
            and (level[j - 9 : j - 2] < 0.1).sum() >= 4
        ):
            return start + j
    raise ValueError(f"No training-only blink release found in take {take}")


def blink_pose(actions, t):
    """The bilateral unforced upper command before contact resampling."""
    close = (
        curve(t, (0.0, 0.50, 0.78, 1.0), actions["blink_axis"])
        if "blink_axis" in actions
        else 1.0 - (1.0 - t) ** 1.55
    )
    z = actions["blink"][:200] * close
    if "blink_arc" in actions:
        z = z + curve(t, (0.0, 0.54, 0.78, 1.0), actions["blink_arc"])
    if "blink_follow" in actions:
        z = _blink_follow_combine(actions, slice(0, 200), z, 0.0, 0.0, t, 0.0, 0.0)
    return np.asarray(np.clip(z, -3.5, 3.5), dtype="f")


def arc(cap, shape, actions, *, evidence=None):
    """Project measured macro eyelid travel away from brow motion."""
    seq = cap.sequence
    raw = shape.b.numpy()
    G = shape.r.G
    brow = G["left_brow_region"] | G["right_brow_region"]
    markers = seq.pts[brow[seq.pts]]
    if not len(markers):
        raise ValueError("Need tracked brow vertices for blink isolation")

    def grant(mask, w):
        k = raw[:, mask].reshape(200, -1).astype(float)
        return k @ k.T * w / (k.shape[1] / 3)

    M = (
        grant(shape.rim.numpy(), 35.0)
        + grant(G["eye_sockets"] | G["eyelid_keepabove"], 4.0)
        + np.eye(200) * 0.11
    )
    R = grant(brow, 6.0) + grant(markers, 2.0)
    bb = raw[:, markers, 1].mean(1)
    R += np.outer(bb, bb) * 21.0
    if evidence is not None:
        neutral = evidence.mean("neutral")[:200]
    else:
        half = release(seq, 5)
        neutral = cap.e[training_rows(seq, 5, np.arange(9, 19)), :200].mean(0)

    def residual(t, offsets, weights):
        if evidence is not None:
            donor = evidence.blink_at(t)
        else:
            rows = half + np.asarray(offsets)
            if seq.check[rows].any():
                raise ValueError("Regression frame reached blink arc solve")
            donor = np.average(cap.e[rows, :200], weights=weights, axis=0)
        want = donor - blink_pose(actions, t) - 0.35 * (1.0 - t) * neutral
        return np.linalg.solve(M + R, M @ want).astype("f")

    p = residual(0.54, [-1, 0, 1, 2], [1, 2, 3, 2])
    q = residual(0.78, [-3, -2], [0.24, 0.76])
    # Adjust the two GNM hemifaces independently to limit lag at release.
    q[:100] *= 0.64
    bl = actions["blink"][:200]
    p[:100] += 0.017 * bl[:100]
    p[100:] -= 0.060 * bl[100:]
    q[:100] += 0.028 * bl[:100]
    q[100:] -= 0.070 * bl[100:]
    z = np.zeros(200, "f")
    return np.stack((z, p, q, z))


def follow(cap, shape, actions, *, evidence=None):
    """Joint tangential lid glide from upper-diagonal gaze and the fitted eyeballs."""
    if evidence is not None:
        # Seek a measured upper diagonal. Keep the world-space eye geometry
        # prior if the capture only reached cardinal gaze directions.
        ids = np.concatenate([cap.sequence.training(k) for k in (5, 9)])
        good = ~cap.sequence.observed["eye_closed"][ids].any(axis=1)
        upward = ids[good & (cap.g[ids, 1] < -8)]
        if not len(upward):
            raise ValueError("Missing an open-eye upward gaze sample")
        g = cap.g[upward]
        target = g[np.argmin(g[:, 1] - .4 * abs(g[:, 0]))]
        ids = upward[np.argsort(np.linalg.norm(g - target, axis=1))[:5]]
        evidence.receipt["upward_glide_rows"] = ids.tolist()
    else:
        # The third legacy take includes a diagonal target before its last blink.
        ids = training_rows(cap.sequence, 3, np.arange(217, 221))
    pt = cap.g[ids].mean(0)
    baseline = _gaze_follow_apply(actions["gaze_follow"], *pt)[:200]
    delta = cap.e[ids, :200].mean(0) - np.clip(baseline, -3.5, 3.5)
    center, *_ = anatomy(shape.r)
    base = shape.V.numpy()
    origin = center[(base[:, 0] > 4.0).astype(int)]
    target = (base - origin) @ (Rotation.from_rotvec([-0.173, 0.0, 0.0]).as_matrix() - np.eye(3)).T
    raw = shape.b.numpy()
    G = shape.r.G
    brow = G["left_brow_region"] | G["right_brow_region"]
    # The two solves share the same left-hand side. Blend their zero and
    # measured priors in the right-hand side before solving once.
    P = np.eye(200) * 0.17
    y = delta.astype(float) * (0.32 * 0.17)
    for ix, w, factor in [
        (shape.rim.numpy(), 9.0, 1.0),
        (G["eyelid_keepabove"], 2.0, 0.65),
        (G["eye_sockets"], 0.5, 0.5),
        (brow, 3.0, 0.0),
    ]:
        M = raw[:, ix].reshape(200, -1).astype(float)
        P += M @ M.T * (w / M.shape[1])
        y += M @ target[ix].flatten() * (w / M.shape[1] * factor)
    return np.linalg.solve(P, y).astype("f")


def resample(actions, observed):
    """Interpolate absolute GNM paths and then subtract the nonlinear base controller."""

    def orig(t):
        return blink_pose(actions, t).astype(float)

    pose = observed.astype(float).copy()
    u = np.array([0.40, 0.485, 0.56, 0.625, 0.700, 0.748, 0.795, 0.841, 0.892, 0.944, 1.0])
    for i, w in enumerate((0.45, 0.55, 0.70), 1):
        pose[i] = w * observed[i] + (1.0 - w) * orig(u[i])
    deriv = np.empty_like(pose)
    deriv[1:-1] = 0.9 * (pose[2:] - pose[:-2]) / (u[2:] - u[:-2])[:, None]
    # Approach contact with the tangent of the sealed side.
    deriv[4] = (pose[5] - pose[4]) / (u[5] - u[4]) * 0.88
    deriv[0] = (orig(u[0] + 0.0005) - orig(u[0])) / 0.0005
    deriv[-1] = (orig(1.0) - orig(1.0 - 0.0005)) / 0.0005
    path = CubicHermiteSpline(u, pose, deriv)
    values = np.stack([path(t) - orig(t) for t in _CONTACT_GRID]).astype("f")
    values[[0, -1]] = 0
    return values


def contact(cap, shape, actions, *, evidence=None):
    """Fit the first take's opening poses to the actuator while retaining remote motion."""
    if evidence is None:
        half = release(cap.sequence, 1)
    donors = [
        (0, 0.0),
        (0, 0.18),
        (0, 0.72),
        (-1, 0.85),
        (-3, 1.0),
        (-4, 1.0),
        (-5, 0.98),
        (-6, 0.89),
        (-7, 0.58),
        (-8, 0.28),
        (-9, 0.0),
    ]
    poses = []
    for b, (offset, w) in zip(_CONTACT_AXIS, donors, strict=True):
        z = blink_pose(actions, b)
        if w > 0.0:
            if evidence is not None:
                x = evidence.blink_at(b)
            else:
                x = cap.e[half + offset, :200]
                if offset == -1:
                    x = 0.72 * x + 0.28 * cap.e[half, :200]
            z = opening(shape, torch.as_tensor(z), torch.as_tensor(x, dtype=torch.float32), w).numpy()
        poses.append(z)
    return resample(actions, np.stack(poses))


def eyelid_controls(ctx, cap, actions, *, evidence=None):
    """Calibrate independent blink, squeeze and smile responses for the upper face."""
    if any(key in actions for key in ("blink_arc", "blink_follow", "blink_contact")):
        raise ValueError("Expected the base controls before lid calibration")
    # The CPU solver differentiates repeated indices on the lid mesh.
    # Small changes in reduction order alter the quasi-Newton line search.
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        return _fit_lids(Shape(load_geometry(ctx)), cap, actions, evidence=evidence)
    finally:
        torch.set_num_threads(previous)


def _fit_lids(shape, cap, actions, *, evidence=None):
    partial, sealed = squint(shape, actions)
    options = {} if evidence is None else {"evidence": evidence}
    result = {
        "blink_arc": arc(cap, shape, actions, **options),
        "blink_follow": follow(cap, shape, actions, **options),
        "lash_finish": np.float32(0.66),
        "squint_partial": partial,
        "squint_contact": sealed,
    }
    result["blink_contact"] = contact(cap, shape, {**actions, **result}, **options)
    result.update(expression_vectors(shape, actions, partial, sealed), cranial_guard=True)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite lid calibration")
    return result

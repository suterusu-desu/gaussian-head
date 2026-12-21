# SPDX-License-Identifier: MIT
"""Fit bilateral lid margins and gaze along each measured fixation transition."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import isotonic_regression

from .camera import camera, gaps, project


def _rim_ids(rest, groups, rims, lm):
    # Match the central eleven samples on each physical rim to GLR's exterior
    # lid sites. The outer corners remain a geometric constraint, not targets.
    distance = np.linalg.norm(rest[rims[..., 5:16], None, :] - rest[lm], axis=-1)
    skin = groups["eyelid_keepabove"][lm] & groups["skin_exterior"][lm]
    distance[..., ~skin] = np.inf
    ids = distance.argmin(-1)
    if distance.min(-1).max() > 5 or min(len(np.unique(row)) for row in ids.reshape(4, -1)) < 4:
        raise ValueError("GLR lacks reliable eyelid skin coverage")
    return ids


def _projector(rest, groups, rims, basis):
    """Decouple each eye's GNM response while penalizing movement away from the lids."""
    x, y, z = rest.T
    lateral = x - x[groups["lower_lip"]].mean()
    face = groups["skin_exterior"] & (np.abs(lateral) > 9) & (np.abs(lateral) < 54) & (z < -47)
    eyes = face & (y > -9) & (y < 15)
    brow = face & (y <= -10) & (y > -34)
    cheek = face & (y >= 16) & (y < 56)
    fringe = (y > -61) & (y < -36)

    def metric(where):
        columns = basis[:200, where].reshape(200, -1).astype(float)
        if not columns.shape[1]:
            raise ValueError("Incomplete anatomical support for the gaze solve")
        return columns @ columns.T * (3.0 / columns.shape[1])

    per_eye = np.stack([
        170 * metric(rims[i].ravel()) + 4 * metric(eyes & ((lateral > 0) == i)) for i in range(2)
    ])
    lock = (275 * metric(brow) + 128 * metric(cheek) + 12 * metric(groups["skin_exterior"])
            + 90 * metric(fringe) + 0.11 * np.eye(200))
    inverse = np.linalg.inv(per_eye.sum(0) + lock)
    return inverse, (inverse @ per_eye).swapaxes(-2, -1)


def _phase(points, visible):
    """One monotone gaze arc, interpolating only across invisible pupil centers."""
    t = np.arange(len(points))
    delta = points - points[0]
    axis = delta[-1]
    length2 = (axis * axis).sum()
    if length2 < 1e-7:
        return np.linspace(0, 1, len(t))
    s = ((axis * delta).sum(-1) / length2).clip(0.0, 1.0)
    valid = visible.copy()
    valid[[0, -1]] = True
    observed = isotonic_regression(s[valid]).x
    return PchipInterpolator(t[valid], observed)(t).clip(0.0, 1.0)


def _gaze(globes, rest, k, w, gaze, xy, sigma, span):
    # The apparent ocular center moves with the head even during a fixed gaze.
    expected = np.stack([project(rest, m, lens).mean(0) for m, lens in zip(w, k)])
    visible = (sigma[:, globes].mean(1) < 1.3) & (span.mean(1) > 5.0)
    if np.linalg.norm(gaze[-1] - gaze[0]) < 6:
        return np.linspace(0.0, 1.0, len(w))
    return _phase(xy[:, globes].mean(1) - expected, visible)


def _targets(observed, span, gain, endpoints):
    """Anchor both margins. Collapse any excess registration gap during closure."""
    n = len(observed)
    offset = endpoints - observed[[0, -1]]
    target = observed + np.linspace(*offset, n)
    gap = target[:, :, 1] - target[:, :, 0]
    shrink = np.minimum(gap - 0.15, (gap - span) * gain)
    target[:, :, 0] += 0.55 * shrink
    target[:, :, 1] -= 0.45 * shrink
    # Small acceleration cost on the interiors only. A blink can last three frames.
    acc = np.diff(np.eye(n), 2, axis=0)
    base = target.reshape(n, -1)
    lhs = np.eye(n - 2) + 0.018 * acc[:, 1:-1].T @ acc[:, 1:-1]
    rhs = base[1:-1] - 0.018 * acc[:, 1:-1].T @ (acc[:, [0, -1]] @ base[[0, -1]])
    base[1:-1] = np.linalg.solve(lhs, rhs)
    return base.reshape(n, 2, 2)


def _jacobian(vertices, basis, w, k):
    """Four projected mean margin heights with respect to 200 upper-face coefficients."""
    p = vertices @ w[:3, :3].T + w[:3, 3]
    dy = k[1, 1] / p[:, 2:] * (w[1, :3] - (p[:, 1:2] / p[:, 2:]) * w[2, :3])
    jac = np.einsum("nij,ij->ni", basis[:200], dy)
    return jac.reshape(200, 4, -1).mean(2).T


def solve(rest, basis, groups, rims, shot, observations, closed):
    intervals = gaps(shot.row, shot.check)
    lm, xy, sigma = (observations[k] for k in ("lm", "xy", "sigma"))
    globes = groups["eyes"][lm]
    if globes.sum() != 16 or rims.shape != (2, 2, 21):
        raise ValueError("Expected bilateral GNM v4 eye rims and ocular observations")
    ids = _rim_ids(rest, groups, rims, lm)
    w = camera(rest, basis, groups, shot, observations, intervals)
    inverse, operators = _projector(rest, groups, rims, basis)
    ix = rims[..., 5:16].ravel()
    rim_basis = basis[:, ix]
    vertices = rest[ix] + (shot.e @ rim_basis.reshape(383, -1)).reshape(len(w), len(ix), 3)
    nominal = np.stack([project(v, m, k) for v, m, k in zip(vertices, w, shot.K)])
    margins = nominal.reshape(len(w), 2, 2, -1, 2).mean(3)[..., 1]
    upper = shot.e[:, :200].copy()
    gaze = shot.g.copy()
    closure = np.zeros((len(w), 2))

    for a, b in intervals:
        frame = np.arange(a, b + 1)
        ends = [a, b]
        observed = xy[frame][:, ids, 1].mean(-1)
        span = observed[:, :, 1] - observed[:, :, 0]
        t = _gaze(globes, rest[lm[globes]], shot.K[frame], w[frame], gaze[frame], xy[frame], sigma[frame], span)

        def between(values, fraction=t):
            return values[0] + fraction[:, None] * (values[-1] - values[0])

        # Use the opening at this gaze, independently per eye.
        gain = (1.0 - np.maximum(span, 0.0) / np.maximum(between(span), 1.0)).clip(0.0, 1.0)
        gain[[0, -1]] = 0.0
        open_pose = between(upper[ends])
        target = _targets(observed, span, gain, margins[ends])
        gaze[a+1:b] = between(gaze[ends])[1:-1]
        closure[a+1:b] = gain[1:-1]
        for j, i in enumerate(frame[1:-1], 1):
            proposal = open_pose[j] + gain[j, :, None] * (closed[:200] - open_pose[j])
            delta = np.einsum("ki,kij->j", proposal - upper[i], operators)
            # Evaluate the single-pose product in the same precision as playback.
            point = rest[ix] + (shot.e[i] @ rim_basis.reshape(383, -1)).reshape(len(ix), 3)
            jac = _jacobian(point, rim_basis, w[i], shot.K[i])
            prior = project(point, w[i], shot.K[i]).reshape(2, 2, -1, 2).mean(2)[..., 1]
            error = (target[j] - prior).ravel() - jac @ delta
            # Rank-four update preserves the anatomical metric in the underconstrained space.
            delta += inverse @ jac.T @ np.linalg.solve(jac @ inverse @ jac.T + np.eye(4) / 680.0, error)
            upper[i] = np.clip(upper[i] + delta, -3.5, 3.5)
    return upper, gaze, w, closure

"""Recover a shared gaze from visible limbal arcs despite upper-lid occlusion."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import expit

from .photo import unit


def aperture(rgb, curves, center):
    """Signed dark and pale evidence inside a measured aperture, excluding glare and skin."""
    if not np.isfinite(curves).all() or not np.isfinite(center).all():
        return None
    u, l = curves
    span = u[-1, 0] - u[0, 0]
    if span < 22 or (l[:, 1] - u[:, 1]).max() < 0.16 * span:
        return None
    x0 = max(0, int(u[0, 0]))
    x1 = min(rgb.shape[1], int(u[-1, 0] + 1))
    y0 = max(0, int(u[:, 1].min()))
    y1 = min(rgb.shape[0], int(l[:, 1].max() + 1))
    if min(x1 - x0, y1 - y0) <= 0:
        return None
    y, x = np.mgrid[y0:y1, x0:x1]
    top = np.interp(x + 0.5, *u.T)
    bottom = np.interp(x + 0.5, *l.T)
    gap = np.minimum(y + 0.5 - top, bottom - y - 0.5)
    valid = (gap > max(0.023 * span, 1.05)) & (
        (x + 0.5 - center[0]) ** 2 + (y + 0.5 - center[1]) ** 2 < (0.57 * span) ** 2
    )
    y, x = y[valid], x[valid]
    r, g, b = rgb[y, x].astype(float).T / 255.0
    lum = 0.22 * r + 0.51 * g + 0.27 * b
    dark = np.clip((0.385 - lum) / 0.18, 0.0, 1.0)
    white = np.clip((lum - 0.44) / 0.23, 0.0, 1.0)
    skin = np.clip((0.185 - r + g) / 0.08, 0.0, 1.0)
    glare = np.clip((0.076 - b + r) / 0.047, 0.0, 1.0)
    w = skin * glare * np.clip((gap[valid] - 0.012 * span) / (0.055 * span), 0.0, 1.0)
    merit = (dark - white) * w
    if min((dark * w).sum(), (white * w).sum()) < 10.0:
        return None
    idx = np.flatnonzero(np.abs(merit) > 0.05)
    if len(idx) < 28:
        return None
    if len(idx) > 330:
        idx = idx[np.linspace(0, len(idx) - 1, 330, dtype=int)]
    return np.c_[x[idx] + 0.5, y[idx] + 0.5].astype("f"), merit[idx].astype("f")


def disks(rest, chart, angles):
    """3D reference points and two physical radius vectors in each eye's moving chart."""
    center = rest[:, 18:20].mean(1)
    axis = unit(rest[:, 20] - center)
    rotation = Rotation.from_rotvec(np.deg2rad(np.c_[angles[:, 1], -angles[:, 0], np.zeros(len(angles))]))
    n = axis @ rotation.as_matrix().transpose(0, 2, 1)
    tangent = unit(np.cross(n, [0.0, 1.0, 0.0]))
    basis = np.stack([tangent, np.cross(tangent, n), n], axis=-1)
    origin = center + (basis @ chart[:, [0, 1, 4], None])[..., 0]
    return origin, basis[..., :2] * chart[None, :, None, 2:4]


def estimate(rest, chart, initial, evidence):
    """All views and both eyes vote on the same two GNM rotation coordinates."""
    if any(sum(eye == s for eye, *_ in evidence) < 3 for s in (0, 1)):
        raise ValueError("Need bilateral visible iris and sclera evidence")

    def cost(angles):
        origin, basis = disks(rest, chart, angles)
        values = []
        for side, P, pixels, weight in evidence:
            h = origin[:, side] @ P[:, :3].T + P[:, 3]
            if (h[:, 2] <= 0.0).any():
                raise ValueError("Corneal apex behind sensor")
            screen = h[:, :2] / h[:, 2:]
            J = (P[None, :2, :3] - screen[..., None] * P[2, :3]) / h[:, 2:, None]
            ellipse = J @ basis[:, side]
            inverse = np.linalg.pinv(ellipse, rcond=1.0e-6)
            delta = (pixels[None] - screen[:, None]) @ inverse.transpose(0, 2, 1)
            d = np.einsum("bni,bni->bn", delta, delta)
            sigma = expit((1.0 - d) * 7.5)
            missed = np.maximum(weight, 0.0).sum() - sigma @ weight
            values.append(missed / np.abs(weight).sum())
        return np.mean(np.log1p(np.maximum(values, 0.0) / 0.125), axis=0)

    best = np.array(initial, dtype=float)
    for step, size in ((3.0, 8), (0.65, 4), (0.12, 4)):
        xs = np.arange(-size, size + 1)
        offsets = np.stack(np.meshgrid(xs, xs), axis=-1).reshape(-1, 2)
        candidates = (best + offsets * step).clip([-43.0, -32.0], [43.0, 26.0])
        candidates = np.vstack([initial, best, candidates])
        best = candidates[cost(candidates).argmin()]
    before, after = 0.125 * np.expm1(cost(np.stack([initial, best])))
    if not np.isfinite(after) or after > 0.34:
        raise ValueError("The registered gaze lacks limbal support")
    return best.astype("f"), {"initial_error": float(before), "fitted_error": float(after)}


def refine(net, takes):
    """Disambiguate the observed centroid and the occluded iris center on admitted frontal rows."""
    from gaussian_head_actor.raw.measure_contours import organ

    from .actuation import front

    rest = net.lid_field.rest.detach().cpu().numpy()
    chart = net.reflection.stroma.chart.detach().cpu().numpy()
    result, receipt = [], []
    for take in takes:
        sweep = take.samples
        ids = front(sweep.W, sweep.training, rest)
        if len(ids) < 4 or sweep.held[ids].any():
            raise ValueError("Insufficient disjoint frontal views for gaze calibration")
        evidence = []
        for i in ids:
            image, points = sweep.rgb[i], sweep.points[i]
            P = sweep.K[i] @ sweep.W[i, :3]
            for s in (0, 1):
                outline = organ(image, points, s)[0]
                item = aperture(image, outline, points[(468, 473)[s]])
                if item is not None:
                    evidence.append((s, P, *item))
        angles, record = estimate(rest, chart, sweep.g, evidence)
        record.update(
            training=ids.tolist(),
            observations=len(evidence),
            initial=sweep.g.tolist(),
            fitted=angles.tolist(),
        )
        receipt.append(record)
        result.append(replace(take, samples=replace(sweep, g=angles)))
    return tuple(result), receipt

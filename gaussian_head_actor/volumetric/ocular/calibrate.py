"""MIT. Estimate entrance-pupil support, raw pigment and the corneal beam from admitted observations."""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from .basis import ramp
from .entrance import beam_geometry, features
from .photo import rays, unit


def dark_samples(observations):
    pieces = []
    for d in observations:
        for s in (0, 1):
            labels = d.labels[s]
            sel = labels.any(1)
            if sel.sum() < 18:
                continue
            x, y, cos = d.projected(s, sel)
            dark = labels[sel, 0]
            use = x * x + y * y < 1.8**2
            count = dark[use].sum()
            if min(count, use.sum() - count) < 9:
                continue
            pieces.append(
                np.column_stack([np.full(len(x), cos), x, y, dark, d.coverage[sel], d.source[sel]])[use]
            )
    if not pieces:
        raise ValueError("Insufficient raw dark and pale support")
    return np.vstack(pieces)


def profile(params, x, y, cos):
    k, d, r = params
    height = np.sqrt(np.maximum(0.0, 1.0 - cos**2))
    width = np.sqrt(k * k + (1.0 - k * k) * cos**2)
    u = (x - d * height) / np.maximum(0.075, width)
    return np.sqrt(u * u + y * y) / r


def entrance_shape(groups):
    evidence = [dark_samples(group) for group in groups]
    Z = np.vstack(evidence)
    v = Z[Z[:, 0] > -0.03]
    if len(v) < 500 or np.ptp(v[:, 0]) < 0.23:
        raise ValueError("Insufficient incidence variation for an entrance pupil")
    cos, x, y, truth, coverage = v[:, :5].T
    prior = np.array([0.22, 0.0, 1.0])
    weight = (0.60 + 0.40 * coverage) * (0.35 + 0.65 * (abs(cos) < 0.6))

    def objective(p):
        rho = profile(p, x, y, cos)
        prob = expit(16.0 * (1.0 - rho))
        error = np.sqrt(0.012 + (truth - prob) ** 2)
        return np.average(error, weights=weight) + 0.0035 * np.mean(((p - prior) / [0.32, 0.15, 0.14]) ** 2)

    result = minimize(objective, prior, method="L-BFGS-B", bounds=[(0.04, 0.61), (-0.25, 0.25), (0.84, 1.18)])
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Unstable entrance pupil geometry")
    profiles = []
    for z in evidence:
        raw = z[z[:, 3] > 0.5]
        distances = profile(result.x, raw[:, 1], raw[:, 2], raw[:, 0])
        levels = []
        for j in range(5):
            valid = (distances >= 0.22 * j) & (distances < 0.22 * (j + 1))
            if valid.sum() < 60:
                raise ValueError("A radial pigment interval is unobserved")
            levels.append(np.quantile(raw[valid, 5:8], [0.50, 0.77], axis=0))
        profiles.append(levels)
    return result.x.astype("f"), np.asarray(profiles, "f")


def spot(image, center, basis, scale, radius):
    """Reject pale sclera by testing local contrast and a dark surrounding arc."""
    import cv2 as cv

    lo = np.floor(center - 1.46 * radius * scale).astype(int)
    hi = np.ceil(center + 1.46 * radius * scale).astype(int)
    x0, y0 = np.maximum(0, lo)
    x1, y1 = np.minimum([image.shape[1], image.shape[0]], hi)
    if min(x1 - x0, y1 - y0) < 6 or abs(np.linalg.det(basis)) < 0.5:
        return None
    y, x = np.mgrid[y0:y1, x0:x1]
    crop = image[y, x].astype("f") / 255.0
    lum = crop @ np.array([0.2, 0.5, 0.3], "f")
    points = np.column_stack([x.ravel() + 0.5, y.ravel() + 0.5])
    loc = (points - center) @ np.linalg.inv(basis).T
    rho = np.linalg.norm(loc, axis=1).reshape(x.shape)
    narrow = cv.GaussianBlur(lum, (0, 0), 0.038 * radius * scale)
    wide = cv.GaussianBlur(lum, (0, 0), 0.225 * radius * scale)
    contrast = narrow - wide
    mask = (contrast > 0.082) & (lum > 0.35) & (crop[:, :, 2] - crop[:, :, 0] > -0.015) & (rho < 1.22)
    count, component, _, centers = cv.connectedComponentsWithStats(mask.astype("u1"))
    best = 0.0
    result = None
    for j in range(1, count):
        m = component == j
        area = m.sum() / (scale * scale)
        if area < 0.0013 * radius**2 or area > 0.325 * radius**2:
            continue
        spot_radius = np.sqrt(area / np.pi)
        angle = np.arange(16) * np.pi / 8.0
        steps = (spot_radius + radius * np.array([0.09, 0.16, 0.25])) * scale
        ax, ay = (
            centers[j][:, None, None] + steps[:, None] * np.stack([np.cos(angle), np.sin(angle)])[:, None, :]
        )
        neighbor = cv.remap(lum, ax.astype("f"), ay.astype("f"), cv.INTER_LINEAR)
        dark = np.mean(np.min(neighbor, axis=0) < 0.28)
        score = (dark**2.5) * np.mean(contrast[m]) * np.sqrt(area) * np.exp(-0.45 * np.mean(rho[m]) ** 2)
        if score <= best:
            continue
        best = score
        result = (centers[j] + [x0 + 0.5, y0 + 0.5], spot_radius, np.max(lum[m]), dark, score)
    return result


def highlight(d, image, s):
    center, basis, scale, radius = d.screen(s)
    _, n, _, view, _, _ = d.axis(s)
    cos = n @ view
    if cos < 0.10:
        return None
    measured = spot(image, center, basis, scale, radius)
    if measured is None:
        return None
    xy, r, peak, dark, score = measured
    if dark < 0.52:
        return None
    geo = d.geo[s]
    v = rays(xy[None], d.W, d.K)[0]
    miss = np.cross(v, np.cross(-geo[:3], v))
    depth = geo[18] ** 2 - miss @ miss
    if depth < 0.045 * geo[18] ** 2:
        return None
    normal = unit(miss + v * np.sqrt(depth))
    dual = geo[9:15].reshape(2, 3)
    pole = unit(np.cross(*dual))
    pole *= np.sign(pole @ geo[6:9])
    if normal @ n < geo[19] - 0.062 or normal @ pole < 0.86:
        return None
    sky = (d.env[s] * geo[15:18, None, None]).mean(0).max()
    if sky <= 0.04:
        return None
    shape = np.sqrt(0.25**2 + (1.0 - 0.25**2) * cos**2)
    weight = np.sqrt(np.clip(score / 0.17, 0.04, 2.0)) * np.clip(dark / 0.8, 0.0, 1.0)
    return np.r_[s, weight, r / (radius * np.sqrt(shape)), peak / sky, normal, pole, geo]


def robust(X, y, weights, regularization, offset, threshold):
    delta = y - offset
    coeff = np.zeros((X.shape[1], y.shape[1]))
    for _ in range(10):
        d = delta - X @ coeff
        w = weights / np.sqrt(1.0 + np.mean(d**2, axis=1) / threshold**2)
        coeff = np.linalg.solve(
            X.T @ (w[:, None] * X) + regularization * np.eye(X.shape[1]), X.T @ (w[:, None] * delta)
        )
    return coeff.astype("f")


def learn_beam(groups, sweeps):
    records = []
    for witnesses, sweep in zip(groups, sweeps, strict=True):
        for d in witnesses:
            if sweep.held[d.index] or not sweep.training[d.index]:
                raise ValueError("Reserved highlight")
            for s in (0, 1):
                detected = highlight(d, sweep.rgb[d.index], s)
                if detected is not None:
                    records.append(detected)
    if len(records) < 16:
        raise ValueError("Insufficient admitted highlights")
    data = np.asarray(records)
    side, weight = data[:, :2].T
    if min(np.sum(side == 0.0), np.sum(side == 1.0)) < 6:
        raise ValueError("Unilateral specular coverage")
    power = data[:, 2:4]
    observed, reference = data[:, 4:7], data[:, 7:10]
    geo = data[:, 10:]
    X = features(torch.as_tensor(geo), torch.as_tensor(2.0 * side - 1.0)).numpy()
    prior = 0.72 * geo[:, 6:9] + 0.28 * reference
    residual = robust(X, observed, weight, 0.86, prior, 0.038)
    typical = np.median(power, axis=0).astype("f")
    intensity = robust(X, power, weight, 1.4, typical, 0.052)
    return {"rotate": residual, "power": intensity, "reference": typical}, len(data)


def transport(d, beam):
    to_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return beam_geometry(
        to_tensor(d.geo),
        to_tensor(d.env),
        to_tensor(d.chart),
        to_tensor([-1.0, 1.0]),
        to_tensor([1.0, 1.0]),
        to_tensor(beam["rotate"]),
        to_tensor(beam["power"]),
        to_tensor(beam["reference"]),
    ).numpy()


def chart_basis(uv, kernel):
    pos = (uv / 3.65 + 1.0) * ((kernel - 1) / 2.0)
    lower = np.floor(pos).astype("i")
    x, y = (pos - lower).T
    cols = lower[:, 0] + kernel * lower[:, 1]
    idx = cols[:, None] + np.array([0, 1, kernel, kernel + 1])
    vals = np.column_stack([(1.0 - x) * (1.0 - y), x * (1.0 - y), (1.0 - x) * y, x * y])
    vals[np.max(np.abs(uv), 1) >= 3.65] = 0.0
    return sp.coo_matrix(
        (vals.ravel(), (np.repeat(np.arange(len(pos)), 4), np.clip(idx.ravel(), 0, kernel**2 - 1))),
        shape=(len(pos), kernel**2),
    ).tocsr()


def map_terms(d, s, kernel, shape, pigment, beam):
    geo = transport(d, beam)
    t = d.transport[:, s]
    mask = t > 0.06
    t = t[mask]
    x, y, cos = d.projected(s, mask)
    rho = profile(shape, x, y, cos)
    uv, value = d.angles(s, mask, geo)
    response = t * value * geo[s, 15:18].mean()
    rgb = d.source[mask]
    lum = rgb.mean(1)
    base = np.interp(rho, 0.11 + 0.22 * np.arange(5), pigment[:, 0, :].mean(1))
    raw_luma = d.primary[mask].mean(1) - d.light[mask].mean(1)
    light = d.flux(geo, d.env)[mask].mean(1)
    lit = ramp((rgb[:, 2] - rgb[:, 0] + 0.031) / 0.085) * ramp((lum - 0.21) / 0.15)
    dark = ramp((0.36 - lum) / 0.15)
    support = ramp((1.23 - rho) / 0.47)
    confidence = (
        support * (0.65 * dark + lit + 0.22) * ramp((response - 0.04) / 0.22) * ramp((cos + 0.12) / 0.34)
    )
    residual = lum - raw_luma - light
    target = np.where(lit > 0.24, lum - base - np.maximum(0.0, raw_luma - base) * 0.22 - light, residual)
    target = np.where(target > 0.0, target * lit, target)
    select = (confidence > 0.002) & (np.abs(uv).max(1) < 3.65)
    basis = chart_basis(uv[select], kernel).multiply(response[select, None])
    v = unit(-d.geo[s, :3])
    axis = np.array([1.0, v[0], 1.0 + v[2], v[1]]) * np.array([1.0, 2.0, 3.0, 0.7])
    A = sp.hstack([basis * q for q in axis], format="csr")
    return A, confidence[select], target[select]


def chart_grid(count, kernel):
    y, x = np.mgrid[-3.65 : 3.65 : complex(count), -3.65 : 3.65 : complex(count)]
    return chart_basis(np.column_stack([x.ravel(), y.ravel()]), kernel)


def smooth_chart(entries, grid, kernel, scale, damping, prior, robust_width):
    """Robust inverse of the corneal chart with a membrane penalty on each coefficient."""
    A = sp.vstack([item[0] for item in entries], format="csr")
    weight = np.concatenate([item[1] for item in entries])
    target = np.concatenate([item[2] for item in entries])
    if len(target) < 100:
        raise ValueError("Insufficient visible corneal rays")
    identity = sp.eye(kernel, format="csr")
    diff = identity[1:] - identity[:-1]
    smooth = sp.vstack([sp.kron(identity, diff), sp.kron(diff, identity)])
    regularizer = (sp.eye(A.shape[1]) * prior + sp.kron(sp.eye(4), smooth.T @ smooth)) * damping
    x = np.zeros(A.shape[1])
    for _ in range(3):
        w = weight / np.sqrt(1.0 + ((A @ x - target) / robust_width) ** 2)
        x = spsolve(A.T @ A.multiply(w[:, None]) + regularizer, A.T @ (w * target))
    count = int(np.sqrt(grid.shape[0]))
    basis = np.stack([(grid @ a).reshape(count, count) for a in x.reshape(4, -1)])
    if not np.isfinite(basis).all():
        raise ValueError("Unstable corneal fit")
    return (basis * scale[:, None, None]).astype("f")


def emission_field(observations, shape, pigment, beam, side, kernel=13, damping=0.55):
    entries = [map_terms(d, side, kernel, shape, pigment, beam) for d in observations]
    grid = chart_grid(observations[0].env.shape[-1], kernel)
    return smooth_chart(entries, grid, kernel, np.array([1.0, 2.0, 3.0, 0.7]), damping, 0.45, 0.196)


def emitter_jacobian(d, frame, residual, table, shape, s, grid, scale):
    """Differentiate RGB through opacity, the live emitter bound and bilinear corneal transport."""
    geom = frame.geometry
    v = unit(-d.geo[s, :3])
    f = np.array([1.0, v[0], 1.0 + v[2], v[1]])
    q = np.einsum("i,ixy->xy", f, table[s])
    env = d.env[s]
    lum = env.mean(0)
    hue = (env + 0.06) / (lum[None] + 0.06)
    slope = np.where(q > 0.0, ramp((lum - 0.008) / 0.125), 0.83)
    # A small slope at saturation lets a later iteration reverse the previous one.
    slope *= np.where((q <= -lum) | (q >= (1.04 - lum).clip(0.0)), 0.11, 1.0)
    derivative = (geom[s, 15:18, None, None] * hue).mean(0) * slope
    mask = d.transport[:, s] > 0.035
    uv, factor = d.angles(s, mask, geom)
    x, y, cos = d.projected(s, mask)
    rho = profile(shape, x, y, cos)
    response = d.transport[mask, s] * factor
    rgb = d.source[mask]
    observed = rgb.mean(1)
    lit = ramp((rgb[:, 2] - rgb[:, 0] + 0.031) / 0.085) * ramp((observed - 0.21) / 0.15)
    dark = ramp((0.40 - observed) / 0.19)
    support = ramp((1.33 - rho) / 0.42) * ramp((response - 0.025) / 0.19) * ramp((cos + 0.12) / 0.34)
    delta = residual[mask].mean(1)
    signed = np.where(delta > 0.0, 0.12 + 0.88 * lit, np.maximum(dark, 0.53 + 0.47 * lit))
    weight = d.weight[mask] * support * signed
    use = (weight > 0.002) & (abs(uv).max(1) < 3.65)
    sample = chart_basis(uv[use], table.shape[-1]) @ sp.diags(derivative.ravel()) @ grid
    sample = sample.multiply(response[use, None])
    terms = sp.hstack([sample * a for a in f * scale], format="csr")
    return terms, weight[use], delta[use]


def correct_emitter(group, frames, residuals, table, shape, damping):
    """Re-evaluate the light at the measured pupil after the diffuse response has saturated."""
    grid = chart_grid(table.shape[-1], 17)
    scale = np.array([1.0, 1.9, 2.9, 0.75])
    result = table.copy()
    for side in (0, 1):
        entries = [
            emitter_jacobian(d, frame, err, table, shape, side, grid, scale)
            for d, frame, err in zip(group, frames, residuals, strict=True)
        ]
        if sum(len(item[1]) for item in entries) >= 100:
            result[side] += smooth_chart(entries, grid, 17, scale, damping, 0.36, 0.117)
    return result

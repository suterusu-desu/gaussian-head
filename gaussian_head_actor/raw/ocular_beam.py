"""Inverse corneal lighting calibration with angular uncertainty."""

import cv2 as cv
import numpy as np
import torch
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter

from ..volumetric.optics import Beam
from .appearance_calibration import _unit as unit
from .appearance_calibration import eye_geometry
from .geometry import project


def ramp(v):
    x = np.clip(v, 0, 1)
    return x * x * (3.0 - 2.0 * x)


def read(S, i, j, pred, scale):
    m = S.observed
    if S.check[i]:
        raise ValueError("Regression view cannot provide reflection evidence")
    conf = m["glint_conf"][i, j]
    center = m["glint_xy"][i, j]
    if m["eye_closed"][i, j] or conf < 0.20 or not np.isfinite(center).all():
        return
    if np.linalg.norm(center - pred) > 4.0 * scale:
        return
    img = S.image(i)
    u, v = np.rint(center).astype(int)
    d = int(np.ceil(4.6 * scale))
    l, t = u - d, v - d
    if min(l, t, 719 - u - d, 719 - v - d) < 0:
        return
    roi = img[t : t + 2 * d + 1, l : l + 2 * d + 1].astype(float) / 255.0
    r, g, b = roi.transpose(2, 0, 1)
    xx, yy = np.meshgrid(np.arange(l, u + d + 1) + 0.5, np.arange(t, v + d + 1) + 0.5)
    up, low = m["eye_xy"][i, j]
    top = yy - np.interp(xx, up[:, 0], up[:, 1])
    bottom = np.interp(xx, low[:, 0], low[:, 1]) - yy
    distance = np.hypot(xx - center[0], yy - center[1]) / scale
    vis = (
        ramp(np.minimum(top, bottom) / (0.55 * scale))
        * ramp((xx - up[0, 0]) / scale)
        * ramp((up[-1, 0] - xx) / scale)
    )
    # In the original capture the window has higher blue than red, and
    # neighboring sclera is neutral/coral. Exclude light and skin witnesses.
    quiet = (vis > 0.65) & (distance > 1.47) & (distance < 3.95) & (b - r < 0.026) & (g < 0.29)
    if quiet.sum() < 5:
        return
    base = np.quantile(roi[quiet], 0.38, axis=0)
    # Refine toward a local background, regularized across a partial edge.
    prior = (roi - base).clip(0.0)
    # Compressed film has several pixels of chroma smear. Use hue to
    # identify a reflection, then luminance to recover edges within that
    # connected region. Estimate sclera contact outside the glint.
    light = ramp((g - base[1] - 0.02) / 0.178)
    cool = ramp((b - r + 0.012) / 0.037)
    seed = cool * light * vis * ramp((1.90 - distance) / 0.65)
    influence = gaussian_filter(seed, 0.405 * scale)
    direct = light * ramp((b - r + 0.048) / 0.035) * ramp(influence / 0.105)
    surround = ramp((distance - 1.66) / 0.57) * ramp((g - 0.33) / 0.30) * vis
    companion = gaussian_filter(surround, 0.65 * scale)
    contamination = ramp((companion - 0.019) / 0.15)
    blue = direct * vis * ramp((2.51 - distance) / 0.59) * (1.0 - 0.88 * contamination)
    if blue.sum() / scale**2 < 0.42:
        return
    # Normalize energy in each channel above the local measured pigment.
    muscle = cv.GaussianBlur(blue, (3, 3), 0.40)
    candidate = np.maximum(blue, 0.93 * muscle)
    glow = prior * candidate[:, :, None]
    lum = glow.mean(2)
    z = lum.sum()
    if z < 0.15 * scale**2:
        return
    pos = np.stack([xx, yy], -1)
    ctr = (pos * lum[:, :, None]).sum((0, 1)) / z
    var = np.sum(lum[:, :, None] * np.square(pos - ctr), axis=(0, 1)) / z / scale**2
    width = np.sqrt(var)
    flux = z / scale**2
    peak = lum.max()
    if not (0.27 < flux < 7.8 and width.max() < 1.42 and width.min() > 0.184 and peak > 0.17):
        return
    purity = ramp((peak - 0.15) / 0.29) * ramp((flux - 0.28) / 0.75) * ramp((6.46 - flux) / 2.0)
    quality = conf * (0.33 + 0.67 * purity)

    return np.array([quality, *ctr, *width, peak, flux, *base])


def regress(features, goal, confidence, amplitude, ridge=0.025):
    """Trust is computed from the same robust normal matrix as the correction."""
    if len(goal) < 8:
        raise ValueError("Insufficient reliable training glints for angular calibration")
    goal = amplitude * np.arctanh(np.clip(goal / amplitude, -0.925, 0.925))
    weight = confidence
    prior = np.eye(features.shape[1]) * ridge
    for _ in range(7):
        lhs = features.T * weight
        normal = lhs @ features + prior
        coeff = solve(normal, lhs @ goal, assume_a="pos", check_finite=True)
        dev = np.linalg.norm(features @ coeff - goal, axis=1)
        weight = confidence / np.sqrt(1.0 + (dev / 0.29) ** 2)
    factor = np.linalg.inv(np.linalg.cholesky(normal).T)
    return coeff.astype("f"), factor.astype("f")


def calibrate_beam(cap, rig, cal):
    """Backproject glint centers onto the corneal sphere in each registered pose."""
    s = cap.sequence
    W, K = cap.W, cap.K
    normal, c, R, _, v, scale = eye_geometry(rig, cap)
    p = np.asarray(cal, dtype=float)
    if p.shape != (13,) or not np.isfinite(p).all():
        raise ValueError("Need the first-order 13-element optical calibration")
    light = unit(np.r_[p[:2], -1.0])
    camera = -(W[:, None, :3, 3] @ W[:, :3, :3])
    illumination = unit(p[2] * light[None, None, :] + (1.0 - p[2]) * (light @ W[:, :3, :3])[:, None, :])
    H = unit(illumination + v)
    t = unit(np.cross(H, np.array([0.0, 1.0, 0.0])))
    b = np.cross(t, H)
    lr = np.broadcast_to(np.array([-1.0, 1.0])[None, :, None], normal[:, :, :1].shape)
    offset = np.concatenate([normal[:, :, :2], v[:, :, :2], lr], -1) @ p[3:].reshape(-1, 2)
    ray = unit(H + (t * offset[:, :, :1] + b * offset[:, :, 1:]) / R)
    centers = project(c + R * ray, W, K)
    samples = np.zeros((s.size, 2, 10))
    for i in np.flatnonzero(~s.check):
        for j in range(2):
            obs = read(s, i, j, centers[i, j], scale[i])
            if obs is not None:
                samples[i, j] = obs
    model = Beam(torch.zeros(1, dtype=torch.float64))
    feature = (
        model.features(*[torch.tensor(k.reshape(-1, k.shape[-1])) for k in (normal, v, lr)])
        .numpy()
        .reshape(s.size, 2, -1)
    )
    variation = (np.abs(normal[:, :, 0]) > 0.26) | (abs(normal[:, :, 1] - 0.076) > 0.19)
    xy1 = np.concatenate([samples[:, :, 1:3], np.ones_like(samples[:, :, :1])], 2)
    d = unit((xy1 @ np.linalg.inv(K).transpose(0, 2, 1)) @ W[:, :3, :3])
    off = camera - c
    nearest = off - np.sum(d * off, 2, keepdims=True) * d
    det = R * R - np.sum(nearest * nearest, 2, keepdims=True)
    direction = unit(nearest - d * np.sqrt(np.maximum(1.0e-6, det)))
    cos = np.sum(H * direction, axis=2, keepdims=True)
    shape = R * np.stack([np.sum(k * direction, 2) for k in (t, b)], -1) / np.maximum(0.19, cos)
    correct = shape - offset
    valid = (cos[:, :, 0] > 0.55) & (det[:, :, 0] > 1.0) & (np.linalg.norm(correct, axis=2) < 4.8)
    ids = (samples[:, :, 0] > 0.01) & valid & (~s.check[:, None])
    robust = np.clip(samples[:, :, 4] / 0.52, 0.25, 1.0)
    weight = samples[:, :, 0] ** 1.4 * robust * (1.0 + 1.4 * variation)
    print("angular glints", ids.sum(), "peripheral", variation[ids].sum(), flush=True)
    return regress(feature[ids], correct[ids], weight[ids], model.amplitude)

# SPDX-License-Identifier: MIT
"""Estimate 3D head drift and follow material on an exposed forehead in both directions."""

from __future__ import annotations

import itertools

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .precision import BROWS, sensor_sigmas
from .sweep_fit import oriented, project


def reference(verts, lm, basis, groups):
    """Exclude the region being measured from absolute camera registration."""
    xyz = verts[lm].astype(float)
    rigid = 1 / np.sqrt(1 + (np.linalg.norm(basis[:, lm], axis=(0, 2)) / 4) ** 2)
    for name in (
        *BROWS,
        "tongue",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
        "eye_interiors",
        "eyelid_keepabove",
        "ears",
        "lower_lip",
        "upper_lip",
        "forehead",
        "chin_region",
    ):
        if name in groups:
            rigid[groups[name][lm]] = 0
    rigid[(xyz[:, 1] < -10) | (xyz[:, 1] > 62) | (xyz[:, 2] > -44)] = 0
    brows = np.logical_or.reduce([groups[k][lm] for k in BROWS])
    lids = groups["eyelid_keepabove"][lm]
    ears = groups["ears"][lm]
    x, y, z = xyz.T
    fixed = ((rigid > 0.25) & (y > 3) & (y < 43)) | ears
    fixed |= (y > 75) & (y < 99) & (abs(x - 3) < 41) & (z < -60)
    fixed &= ~(brows | lids)
    brow = np.flatnonzero(brows & (y < -6))
    if (rigid > 0).sum() < 60 or fixed.sum() < 60 or len(brow) < 14:
        raise ValueError("Insufficient stationary facial landmarks or exposed brow samples")
    return xyz, rigid, fixed, brow, lids


def cameras(reference, xy, sigma, first, primary, focal):
    """Relative PnP on stable features. Cancel subject-specific landmark bias at rest."""
    xyz, rigid, fixed, brow, lids = reference
    k = np.array([[focal, 0.0, 360.0], [0.0, focal, 360.0], [0.0, 0.0, 1.0]])

    def anchor(uv, err, lens):
        s = sensor_sigmas(uv, err, size=(720, 720))
        w = rigid / np.maximum(1.0, s) ** 1.25 * (s < 8.5)
        return oriented(xyz, uv, lens, w)

    neutral = anchor(xy[0], sigma[0], primary)
    obs = xy[1:]
    xy0 = obs[:10].mean(0)
    pose = anchor(xy0, sigma[1:11].mean(0), k) @ np.linalg.inv(neutral) @ first
    uv = project(pose[None], xyz, k[None])[0]
    weight = np.minimum(1.0, 1.6 / sigma[1:, fixed].clip(0.1)) ** 2
    delta = obs - xy0
    states = np.array(
        [oriented(xyz[fixed], row[fixed] + uv[fixed], k, w) for row, w in zip(delta, weight, strict=True)]
    )
    still = project(states, xyz, k[None]) - uv
    residual = delta - still
    errors = np.linalg.norm(residual[:, fixed], axis=-1)
    if (
        np.percentile(errors, 90) > 4
        or np.median(errors, axis=1).max() > 4
        or np.max(abs(states[:, 2, :2])) > 0.27
        or np.min(states[:, 2, 2]) < 0.94
    ):
        raise ValueError("Use a frontal, stationary performance without jaw or camera motion")
    lids = (xyz[lids], xy0[lids], residual[:, lids])
    return pose, k, states, xy0[brow], residual[:, brow], np.median(errors, axis=1), lids


def sightlines(sensor, xyz, pose, k, states):
    """Intersect neutral pinhole rays with the local depth of the recovered actor."""
    uv = project(pose[None], xyz, k[None])[0]
    _, j = cKDTree(uv).query(sensor, k=18)
    depth = np.median(xyz[j] @ pose[2, :3] + pose[2, 3], axis=1)
    rays = np.c_[sensor, np.ones(len(sensor))] @ np.linalg.inv(k).T
    points = (rays * depth[:, None] - pose[:3, 3]) @ pose[:3, :3]
    return points, project(states, points, k[None]) - 0.5


def border(rgb, cols, rows):
    """First stable warm region after the dark roots. Only used to seed optical flow."""
    r, g, b = rgb[rows[:, None], cols].astype("f").transpose(2, 0, 1)
    warm = (r - b > 26) & (r > 108) & (r > g)
    stable = cv.blur(warm.astype("f"), (5, 7)) > 0.73
    return rows[(stable.cumsum(0) > 3).argmax(0)] - 4, stable.sum(0) > 10


def seed(movie, skin, pose, k, states, brow, motion):
    """Place a material sampling lattice in the full sensor, in pixel-centre coordinates."""
    centre = round(float(np.median(brow[:, 0])))
    low = int(np.floor(np.median(brow[:, 1])))
    x0 = centre - 135
    y0 = low - 134
    if not 175 < centre < 545 or not 175 < low < 360:
        raise ValueError("The brow arcs do not fit within the supported camera framing")
    cols = np.arange(x0 - 6, x0 + 277)
    rows = np.arange(y0 - 38, low - 14)
    roof, ok = border(movie[0], cols, rows)
    if ok[65:-65].mean() < 0.84 or np.median(roof[ok]) > low - 40:
        raise ValueError("Need clearly exposed skin between the brow and the hairline")
    _, edge = sightlines(np.c_[cols, roof] + 0.5, skin[skin[:, 1] < -20], pose, k, states)
    roots = []
    for image, uv in zip(movie, edge, strict=True):
        h, valid = border(image, cols, rows)
        if valid.sum() < 85:
            raise ValueError("Hairline tracking failed")
        distance = np.interp(uv[:, 0], cols[valid], h[valid]) - uv[:, 1]
        roots.append(np.median(distance[63:-63][ok[63:-63]]))
    xx, yy = np.meshgrid(x0 + np.arange(91) * 3, y0 + np.arange(54) * 3)
    pixel = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    anchors, base = sightlines(pixel + 0.5, skin, pose, k, states)
    # Broad priors initialize the tracker. Only optical correspondences that
    # agree in forward/reverse time can contribute to the calibration.
    x = pixel[:, 0]
    dist = (x[:, None] - brow[:, 0]) / 18.0
    w = np.exp(-0.5 * dist**2)
    w /= w.sum(1, keepdims=True)
    lower = w @ brow[:, 1]
    upper = np.interp(x, cols[ok], roof[ok])
    t = ((pixel[:, 1] - upper) / (lower - upper).clip(15)).clip(0, 1)
    t = t * (0.74 + 0.26 * t)
    guess = base + np.einsum("nm,tmd->tnd", w, motion, optimize=True) * t[:, None]
    guess[..., 1] += (1.0 - t) * np.asarray(roots)[:, None]
    return anchors, pixel, base, guess.astype("f"), xx.shape, lower


def contrast(rgb):
    mono = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    return cv.addWeighted(mono, 2.35, cv.GaussianBlur(mono, (0, 0), 6.0), -1.65, 34.0)


def match(old, new, xy, prior, direct):
    args = {
        "winSize": (19, 19) if direct else (15, 15),
        "maxLevel": 1,
        "criteria": (3, 18, 0.009),
        "flags": cv.OPTFLOW_USE_INITIAL_FLOW,
        "minEigThreshold": 2.0e-6 if direct else 1.0e-5,
    }
    moved, a, err = cv.calcOpticalFlowPyrLK(old, new, xy, prior.copy(), **args)
    back, b, _ = cv.calcOpticalFlowPyrLK(new, old, moved, xy.copy(), **args)
    cycle = np.linalg.norm(back - xy, axis=1)
    limit = np.linalg.norm(moved - prior, axis=1)
    good = (a[:, 0] != 0) & (b[:, 0] != 0)
    if direct:
        good &= (cycle < 1.3) & (err[:, 0] < 18) & (limit < 13.0)
        sx, se = 0.55, 7.0
    else:
        good &= (cycle < 0.75) & (err[:, 0] < 7) & (limit < 3.5)
        sx, se = 0.28, 4.5
    confidence = np.zeros(len(good), "f")
    confidence[good] = 1 / ((1 + (cycle[good] / sx) ** 2) * (1 + (err[good, 0] / se) ** 2))
    moved[~good] = prior[~good]
    return moved, confidence


def integrate(movie, pixel, guess, shape):
    """Integrate two independent traversals. Re-anchor only with corroborating direct flow."""
    gray = [contrast(f) for f in movie]
    first = pixel.astype("f")
    direct = [match(gray[0], g, first, p, True) for g, p in zip(gray, guess, strict=True)]

    def blur(v):
        return cv.GaussianBlur(v.reshape(*shape, -1).astype("f"), (7, 7), 1.13).reshape(len(v), -1)

    def travel(order):
        path = guess.copy()
        mass = np.zeros(path.shape[:2], "f")
        prev = guess[order[0]].copy()
        mass[order[0]] = 1
        for i, j in itertools.pairwise(order):
            pre = prev + (guess[j] - guess[i])
            moved, w = match(gray[i], gray[j], prev, pre, False)
            den = blur(w)
            step = blur((moved - pre) * w[:, None]) / den.clip(0.08)
            point = pre + step
            target, q = direct[j]
            same = np.linalg.norm(point - target, axis=1) < 1.55
            point += (target - point) * (0.31 * q * same)[:, None]
            drift = point - guess[j]
            drift = 0.8 * drift + 0.2 * blur(drift)
            prev = guess[j] + np.clip(drift, -18, 18)
            path[j] = prev
            mass[j] = np.where(np.linalg.norm(drift, axis=1) < 15.0, den[:, 0], 0.0)
        return path, mass

    start, a = travel(range(len(gray)))
    end, b = travel(range(len(gray) - 1, -1, -1))
    error = np.linalg.norm(start - end, axis=2)
    trust = np.sqrt(a * b) / (1 + (error / 2.0) ** 2)
    if not np.isfinite(trust).all() or not np.isfinite(error).all():
        raise ValueError("Invalid optical trajectories")
    return 0.5 * (start + end), trust, error

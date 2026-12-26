# SPDX-License-Identifier: MIT
"""Measure cheek compression and the shadow cast across the medial brow."""

from __future__ import annotations

import cv2 as cv
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import upper_tracks as track
from .upper_basis import _contrast, deposit, photometry, smooth, velocity

LIGHT_ROWS = 251  # Half millimetres, 84 mm above to 41 mm below the eye origin.


def _slices(gray, confidence, start, stop):
    neutral = np.median(gray[:12], 0)
    span = (stop - start) * 2 // 5
    for section in (slice(start, start + span), slice(stop - span, stop)):
        yield gray[section] - neutral, confidence[section]


def shelf(light, start, stop):
    """Estimate the broadening shadow on skin as the brows move together."""
    xyz, gray, confidence = light
    x, y, _ = xyz.transpose(2, 0, 1)
    ref = np.median(gray[:12], 0)
    portions = []
    for delta, support in _slices(gray, confidence, start, stop):
        w = support / (1.0 + ((delta - np.median(delta, axis=0)) / 0.11) ** 2)
        total = w.sum(0)
        value = (delta * w).sum(0) / total.clip(0.001)
        reliable = np.minimum(total / 6.0, 1.0) / (1 + (np.std(delta, axis=0) / 0.13) ** 2)
        portions.append((value, reliable))
    (a, wa), (b, wb) = portions
    stable = np.sqrt(wa * wb) / (1.0 + ((a - b) / 0.13) ** 2)
    raw = (wa * a + wb * b) / (wa + wb).clip(0.001)
    # Infer occlusion only on observed, previously exposed skin. A passing
    # eyebrow fibre is not itself evidence of a new dark line in the skin.
    enough = (1 - np.exp(-5 * stable)) * smooth((ref - np.log(74.0)) / np.log(130.0 / 74.0))
    fade = smooth((y + 21.0) / 7.0) * smooth((-y - 0.8) / 5.0)
    inner = 1.0 - smooth((abs(x) - 8.0) / 13.0)
    band = smooth((40.0 - abs(x)) / 17.0)

    def blur(v, sx=2.5, sy=1.6):
        return cv.GaussianBlur(v, (0, 0), sx, sigmaY=sy)

    fraction = blur(enough)
    low = blur(enough * raw) / fraction.clip(0.12)
    broad = low.clip(-0.43, 0.075) * (0.38 * band + 0.62 * inner) * smooth(fraction / 0.46)
    high = blur(raw, 1.1, 0.83) - blur(raw, 3.8, 3.0)
    valley = smooth((y + 14.0) / 5.0) * enough * inner * high
    return deposit(x, y, fade * (broad + valley), False, LIGHT_ROWS).clip(-0.56, 0.18)


def reflected(light, start, stop):
    """Estimate shading under the lower lid from repeated, registered material."""
    xyz, gray, confidence = light
    x, y, _ = xyz.transpose(2, 0, 1)
    ref = np.median(gray[:12], 0)
    (a, wa), (b, wb) = [_contrast(*s) for s in _slices(gray, confidence, start, stop)]
    contrast = (a * wa + b * wb) / (wa + wb).clip(0.01)
    low = cv.GaussianBlur(np.median(gray[start:stop], 0) - ref, (0, 0), 10.0)
    confidence = np.sqrt(wa * wb) / (1 + ((a - b) / 0.086) ** 2)
    area = smooth((y - 4.5) / 4.0) * smooth((26.0 - y) / 12.0)
    area *= smooth((abs(x) - 9.0) / 8.0) * smooth((55.0 - abs(x)) / 11.0)
    area *= smooth((ref - np.log(94.0)) / 0.36)
    value = cv.GaussianBlur(contrast + 0.38 * low, (0, 0), 1.48, sigmaY=0.88)
    restored = deposit(x, y, value * area * confidence, True, LIGHT_ROWS)
    return restored.clip(-0.36, 0.22)


def compress(press):
    """Limit compression of the actual centres between the brow and lid.

    Starting at the lid, take the greatest displacement below the measured
    field whose downward slope is bounded. This is the lower envelope of
    the one-sided cones. A positive smoothing kernel preserves this bound.
    """
    top = press[:87].copy()
    observed = top[..., 1].copy()
    for row in range(len(top) - 2, -1, -1):
        top[row, :, 1] = np.minimum(top[row, :, 1], top[row + 1, :, 1] + 0.48)
    ratio = np.divide(top[..., 1], observed, where=observed > 1.0e-5, out=np.ones_like(observed))
    top[..., 0] *= 0.5 * (1.0 + ratio)
    top[..., 2] *= ratio
    result = press.copy()
    result[:87] = gaussian_filter1d(top, 1.15, axis=0)
    return result


def solve(movie, camera, skin, eyes, holds, upper, motion, light):
    pose, lens, states, *_ = camera
    origin = eyes.mean(0)
    u, v = np.rint(track.project(pose[None], eyes, lens[None])[0].mean(0)).astype(int)
    xx, yy = np.meshgrid(u + np.arange(-144, 145, 3), v + np.arange(-24, 88, 3))
    pixel = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    anchor, base = track.sightlines(pixel + 0.5, skin, pose, lens, states)
    path, support, cycle = track.integrate(movie, pixel, base.astype("f"), xx.shape)
    photo = photometry(movie, path, support, anchor - origin, xx.shape)
    # A common chart lets the same material point and its covariance cross
    # the transition between lower-lid rotation and cheek translation.
    actions = np.stack(motion)
    maps = np.zeros((2, LIGHT_ROWS, 301), "f")
    for i, (a, b) in enumerate(holds):
        sl = slice(a + (b - a) // 6, b - (b - a) // 6)
        under = velocity(anchor, origin, pose, lens, path[sl] - base[sl], support[sl], cheek=True)
        actions[i] += under
        # Partial occlusion by static layers reduces visible contrast. Account
        # for it in material space before interpolation onto individual sites.
        active = light[i]
        dark, bright = [(1.73, 1.49), (1.59, 1.20)][i]
        maps[i, : len(active)] = active * np.where(active < 0.0, dark, bright)
        lower = reflected(photo, a, b)
        maps[i] += lower * np.where(lower < 0.0, 1.37, 0.92)
    maps[1] += shelf(upper, *holds[1])
    # Near the bend, the optical stencil mixes the moving fibres with
    # neighbouring skin. Restore lateral contraction and the medial rise
    # in compression before differentiating the field in three dimensions.
    y, x = np.mgrid[-90:45, -80:81]
    compression = 1.0 + 0.18 * smooth((y + 34) / 12) * smooth((-y - 6) / 8)
    actions[1, :, :, 0] *= compression
    actions[1, :, :, 2] *= compression
    medial = smooth((28 - abs(x)) / 17) * smooth((abs(x) - 1) / 10)
    actions[1, :, :, 1] *= 1.0 + 0.36 * medial * smooth((y + 27) / 11) * smooth((-y - 5) / 6)
    actions[1] = compress(actions[1])
    actions[:, :, :, 2] = actions[:, :, :, 2].clip(-3.5, 3.5)
    return actions, maps.clip(-0.81, 0.48), np.percentile(cycle, [10, 50, 90]).tolist()

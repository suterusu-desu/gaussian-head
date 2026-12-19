# SPDX-License-Identifier: MIT
"""Recover the characteristic mucosal colour near the two coronal margins from raw observations."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .check import read
from .photo import Data, load
from .sources import digest, smooth


def sample(hist, data, row, tissue, lower):
    # Project sensor centres into the current rigid arch, then evaluate the metrically
    # nearest section of the tooth envelope. All opacity comes from actual ordered rays.
    K, W, R = row["K"], row["W"], row["R"]
    x0 = data.layout["inc0"]
    x1 = row["metric"][12:15] if lower else x0
    graph = data.layout["chart"]
    h, w = row["goal"].shape[:2]
    x = (np.arange(w, dtype="f") + 0.5 + row["box"][0] - K[0, 2]) / K[0, 0]
    y = (np.arange(h, dtype="f") + 0.5 + row["box"][1] - K[1, 2]) / K[1, 1]
    directions = np.stack(np.broadcast_arrays(x[None], y[:, None], 1.0), axis=2) @ W[:3, :3]
    eye = -W[:3, 3] @ W[:3, :3] - x1
    if lower:
        directions = directions @ R.T
        eye = eye @ R.T
    ok = directions[:, :, 2] > 0.35
    ray = directions[:, :, :2] / np.maximum(0.35, directions[:, :, 2:])
    plane = eye[:2] - eye[2] * ray
    p = plane
    for _ in range(3):
        z = np.interp(p[:, :, 0], graph[0], graph[3 if lower else 1]).astype("f")
        p = plane + z[:, :, None] * ray
    proximity = p[:, :, 1] - (row["metric"][10 if lower else 19] - x0[1])
    side = p[:, :, 0]
    q = np.rint((side + 32.0) * 2.0).astype("i")
    r, g, b = np.moveaxis(row["goal"], -1, 0)
    # Constrain tissue measurements to red, illuminated mucosa. The upper and lower
    # envelopes have distinct pigments and degrees of shadow. Preserve their asymmetry.
    red = smooth((r - g - 0.085) / 0.105) * smooth((r - b - 0.06) / 0.095)
    shade = smooth((r - 0.14) / 0.22) * smooth((0.91 - r) / 0.16) * smooth((g - 0.025) / 0.11)
    tint = smooth((0.11 - g + b) / 0.09)
    confidence = smooth((tissue - 0.04) / 0.34)
    contact = smooth((4.3 - abs(proximity)) / 2.5)
    mass = row["mask"] * red * shade * tint * confidence * contact * (3.0 / row["scale"]) ** 1.55
    valid = ok & (abs(side) < 25.0) & (mass > 0.003)
    for bins, color in zip(hist, (r, g, b)):
        v = np.rint(255.0 * color[valid]).astype("i")
        bins += np.bincount(q[valid] * 256 + v, weights=mass[valid], minlength=129 * 256).reshape(129, 256)


def reduce(hist):
    hist = gaussian_filter1d(hist, 3.8, axis=2)
    prior = hist.sum(2, keepdims=True)
    if np.min(prior.sum(3)) < 240.0:
        raise ValueError("Insufficient visible red tissue in training images")
    hist += prior * 0.00045
    cdf = np.cumsum(hist, axis=3)
    level = 0.47 * cdf[:, :, :, -1:]
    mean = (cdf < level).sum(3).astype("f") / 255.0
    filtered = gaussian_filter1d(mean, 1.5, axis=2).transpose(0, 2, 1)
    if np.min(filtered[:, :, 0] - filtered[:, :, 1]) <= 0.04:
        raise ValueError("Unreliable mucosal colour separation")
    return np.ascontiguousarray(filtered)


def measure(data):
    data.train_only()
    start = time.perf_counter()
    m = data.receipt["metric"]
    selected = np.flatnonzero((m[:, 21] > 9.0) & (m[:, 3] > 26.0))
    if len(selected) < 12:
        raise ValueError("Insufficient observations for gingival illumination")
    hist = np.zeros((2, 3, 129, 256))
    for count, j in enumerate(selected):
        row = data.row(j)
        t = row["tag"]
        labels = np.where(t == 4, 0, np.where(t == 5, 1, np.where(t == 8, 2, -1))).astype("i")
        mix = data.engine.integrate(row["G"], row["bg"], row["mask"].shape, labels, 3, False)[1][:, :, :, 0]
        for k in (0, 1):
            sample(hist[k], data, row, mix[:, :, k] + 0.35 * mix[:, :, 2], k)
        if count % 40 == 0:
            print(
                "illumination sample",
                count + 1,
                "of",
                len(selected),
                "seconds",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    return reduce(hist), hist


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=Path, required=True)
    p.add_argument("--name", default="pigment")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--strength", nargs=4, type=float, default=[0.74, 0.88, 0.91, 0.87])
    a = p.parse_args()
    gain = np.asarray(a.strength, "f")
    if not a.name.isidentifier() or not np.isfinite(gain).all() or np.any(gain < 0.0) or np.any(gain > 1.0):
        raise ValueError("Invalid material gains")
    data = Data(a.out)
    data.train_only()
    z, active = read(data, a.seed)
    if "gate" not in z or "rim" in z or not np.all(active):
        raise ValueError("Expected a calibrated full arch without a tissue correction")
    marker = digest(data.work / "identity.json")
    if a.reuse is None:
        rim, hist = measure(data)
        np.savez_compressed(data.work / (a.name + "_pigment.npz"), identity=marker, hist=hist)
    else:
        prior = load(a.reuse)
        if str(prior["identity"]) != marker:
            raise ValueError("Tissue support belongs to a different calibration")
        rim = reduce(prior["hist"])
    target = a.out / (a.name + ".npz")
    draft = target.with_suffix(".partial.npz")
    np.savez_compressed(draft, **z, rim=rim, tissue=gain)
    draft.replace(target)
    print("centres", np.round(rim[:, 64] * 255.0, 1), "gains", gain, "saved", target.name, flush=True)


if __name__ == "__main__":
    run()

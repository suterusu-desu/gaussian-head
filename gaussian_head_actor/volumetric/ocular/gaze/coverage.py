# SPDX-License-Identifier: MIT
"""Measure emitter width and out-of-support angles from the registered training split."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from ....raw.appearance_calibration import eye_geometry
from ....raw.ocular_beam import read
from ...base_rig import CORNEAL_APEX_INDEX


def light_width(calibration):
    # The directional chart has a 7.3 mm field of view, sampled at its endpoints.
    field = np.asarray(calibration, dtype=float)
    if field.shape != (1, 3, 36, 36):
        raise ValueError("Need a joint 36 x 36 source chart")
    signal = np.maximum(0.0, field[0].mean(0) - 0.025)
    if not np.isfinite(signal).all() or signal.sum() <= 0.0:
        raise ValueError("No measured emission")
    weight = signal / signal.sum()
    ticks = np.linspace(-3.65, 3.65, 36)
    coords = np.stack(np.meshgrid(ticks, ticks), -1)
    center = (coords * weight[..., None]).sum((0, 1))
    return float(np.sqrt((weight[..., None] * (coords - center) ** 2).sum() / 2.0))


SCALES = np.array([0.14, 0.05, 0.17, 0.155])


def cells(x, w):
    key = np.round(x / (0.45 * SCALES))
    uniq, idx = np.unique(key, axis=0, return_inverse=True)
    sums = np.zeros((len(uniq), 5))
    np.add.at(sums, idx.reshape(-1), np.c_[x * w[:, None], w])
    return sums[:, :4] / sums[:, 4:]


def distance(x, c):
    d = (x[:, None] - c) / SCALES
    d2 = np.sum(d * d, axis=-1)
    return np.sqrt(np.sum(d2 * softmax(-1.8 * d2, axis=1), axis=1))


def training_rows(sequence):
    obs = sequence.observed
    ok = (~sequence.check[:, None]) & (obs["eye_closed"] < 0.5)
    ok &= (obs["eye_conf"] > 0.75) & (obs["iris_conf"] > 0.60)
    w = np.where(ok, obs["iris_conf"], 0.0)
    idx = np.flatnonzero(w.mean(1) > 0.0)
    block = np.full(sequence.size, -1)
    key = 0
    for a, b in sequence.ranges:
        for t in range(a, b, 5):
            block[t : min(b, t + 5)] = key
            key += 1
    if len(idx) < 24 or np.any(block[idx] < 0) or np.any(sequence.check[idx]):
        raise ValueError("Insufficient training-only coverage")
    return idx, w, block[idx]


def blocked(x, axes, w, block, sigma):
    # Remove a whole five-exposure training window before measuring the hole.
    # Preserve at least 95% of the training support under this perturbation.
    error = np.zeros(len(x))
    for key in np.unique(block):
        held = block == key
        if held.all():
            raise ValueError("Insufficient independent training windows")
        other = cells(x[~held], w[~held])
        error[held] = distance(x[held], other)
    radius = np.quantile(error, 0.95, method="higher")
    # Work in chunks so larger studies need no all-pairs distance matrix.
    nearest = []
    for i in range(0, len(axes), 256):
        keep = block[i : i + 256, None] != block[None, :]
        nearest.extend(np.min(np.where(keep, cdist(axes[i : i + 256], axes), np.inf), axis=1))
    uncertainty = max(sigma, np.quantile(nearest, 0.95, method="higher"))
    _, first = np.unique(np.round(axes / (0.5 * sigma)), axis=0, return_index=True)
    return {
        "support": cells(x, w),
        "support_radius": radius,
        "directions": axes[first],
        "angular_radius": uncertainty,
        "angular_width": sigma,
    }


def source_samples(sequence, spec):
    if spec["selected"].shape != (sequence.size, 2) or np.any(spec["selected"][sequence.check]):
        raise ValueError("Measured specular selection disagrees with the training split")
    observed = dict(sequence.observed, glint_xy=spec["glint_xy"], glint_conf=spec["glint_conf"])
    view = SimpleNamespace(check=sequence.check, observed=observed, image=sequence.image)
    samples = np.zeros((sequence.size, 2, 10))
    for i, eye in zip(*np.where(spec["selected"])):
        sample = read(view, i, eye, spec["pred"][i, eye], spec["scale"][i])
        if sample is not None:
            samples[i, eye] = sample
    return samples


def measure(stage, capture):
    rig = stage.A.r
    seq = capture.sequence
    n, _, _, _, view, _ = eye_geometry(rig, capture)
    x = np.concatenate((view.mean(1)[:, :2], n.mean(1)[:, :2]), 1)
    with np.load(stage.ctx.resolve_calibration("specular_init"), allow_pickle=False) as spec:
        samples = source_samples(seq, dict(spec))
    measured = samples[..., 0] > 0.35
    if measured.sum() < 8:
        raise ValueError("Need eight measured source positions")
    radius = np.sqrt(np.mean(samples[..., 3:5] ** 2, axis=-1))
    width = float(np.median(radius[measured]))
    spectrum = stage.net.reflection.sky.cal.detach().cpu().numpy()
    ratio = light_width(spectrum) / width
    ids, open_iris, block = training_rows(seq)
    # A well-tracked open eye without a visible glint is a valid dark witness.
    w = np.maximum(np.where(measured, samples[..., 0], 0.0), open_iris).mean(1)
    source = cells(x[w > 0.0], w[w > 0.0])
    centers = rig.J_rest_np[[3, 2]]
    apex = rig.V_rest_np[[CORNEAL_APEX_INDEX[k] for k in ("right", "left")]]
    sigma = width / float(np.linalg.norm(apex - centers, axis=1).mean())
    axes = n[ids].mean(1)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    response = blocked(x[ids], axes, open_iris[ids].mean(1), block, sigma)
    result = dict(source=source, spread=SCALES, source_width=width, source_ratio=ratio, **response)
    return result, {"primary_train": ids.tolist(), "measured_glints": int(measured.sum())}

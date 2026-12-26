# SPDX-License-Identifier: MIT
"""Low-order illumination fit with a per-arch spatial smoothness prior."""

import time

import cv2
import numpy as np
import torch
from scipy import sparse
from scipy.optimize import minimize

from .photo import exposure, neighbours, optical
from .runtime import metric_features
from .sources import smooth


def rays(data, row, D, lookup, count):
    image, _, ledger, *_ = optical(data, row, D, ledger=True)
    hits, sites = ledger[:, :2].view("i").T
    mass = ledger[:, 3]
    slots = lookup[row["index"][hits]]
    use = (slots >= 0) & (mass > 0.001)
    # Store only the optical columns visible to each camera. Each column is evaluated with
    # the same fitted coefficients in every pose and all directions of observation.
    matrix = sparse.csr_matrix(
        (mass[use], (sites[use], slots[use])), shape=(row["mask"].size, count), dtype="f"
    )
    intensity = np.array([0.25, 0.55, 0.20], "f")
    target = row["goal"] @ intensity
    error = image @ intensity - target
    weight = (
        row["mask"]
        * (0.22 + 0.78 * np.maximum(row["pressure"], row["hard"]))
        * (3.0 / float(row["scale"])) ** 1.6
    )
    support = np.asarray(matrix.sum(axis=1)).reshape(error.shape)
    ok = cv2.dilate((support > 0.004).astype("u1"), np.ones((3, 3), "u1")).ravel().astype(bool)
    return matrix[ok], ok, error, weight, target


def fit(data, D, steps=60):
    data.train_only()
    start = time.perf_counter()
    confidence = smooth((data.stats[:, 2] / (data.stats[:, 0] + 0.25) - 0.045) / 0.40)
    mask = (data.stats[:, 0] > 0.56) & ((~data.soft) | (confidence > 0.02))
    index = np.flatnonzero(mask)
    full_gain = np.where(data.soft, 0.48 * confidence, 1.0).astype("f")
    full_gain[~mask] = 0.0
    gain = full_gain[mask]
    lookup = np.full(len(mask) + 1, -1, "i")
    lookup[index] = np.arange(len(index))
    metric = data.receipt["metric"]
    F = metric_features(torch.from_numpy(metric), torch.from_numpy(data.layout["inc0"])).numpy()
    drive = np.asarray([exposure(m) for m in metric], "f")[:, None]
    matrix = np.eye(F.shape[1], dtype="f") * 0.11 + F.T @ F / len(F)
    vals, U = np.linalg.eigh(matrix)
    Q = np.ascontiguousarray((U * (1.0 / np.sqrt(vals))) @ U.T, dtype="f")
    X = F @ Q
    reg, rough = 2.8, 2.1
    eye = neighbours(data)[index][:, index].tocsr()
    rows = []
    for j in range(data.count):
        rows.append(rays(data, data.row(j), D, lookup, len(index)))
    pixels = sum(m.shape[0] for m, *_ in rows)
    dose = sum(m.nnz for m, *_ in rows)
    print(
        "irradiance",
        len(index),
        "carriers",
        pixels,
        "pixels",
        dose,
        "contributions",
        "seconds",
        round(time.perf_counter() - start, 1),
        flush=True,
    )
    projected = np.vstack(
        [np.asarray(M.power(2).T @ w.ravel()[select]).ravel() for M, select, err, w, target in rows]
    )
    power = projected.T @ ((X * drive) ** 2)
    P = 1.0 / np.sqrt(power + reg + rough * eye.diagonal()[:, None])
    iteration = 0

    def loss(flat):
        nonlocal iteration
        coef = flat.reshape(P.shape).astype("f") * P
        prior = reg * coef + rough * (eye @ coef)
        error = 0.5 * np.sum(coef * prior, dtype="f")
        ramp = np.tanh((X @ coef.T) / 0.21)
        delta = 0.21 * drive * gain * ramp
        gradient = np.empty_like(delta)
        for j, (M, select, base, w, target) in enumerate(rows):
            residual = base.copy()
            residual.ravel()[select] += M @ delta[j]
            length = np.sqrt(residual * residual + 0.026**2)
            error += np.sum(w * length)
            d = w * residual / length
            for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
                e = residual[a] - residual[b] - 0.06 * (target[a] - target[b])
                distance = np.sqrt(e * e + 0.027**2)
                error += 0.27 * np.sum(w[a] * distance)
                t = 0.27 * w[a] * e / distance
                d[a] += t
                d[b] -= t
            gradient[j] = M.T @ d.ravel()[select]
        full = ((gradient * (1.0 - ramp * ramp) * gain * drive).T @ X + prior) * P
        iteration += 1
        if iteration % 10 == 1:
            print(
                "light",
                iteration,
                "loss",
                round(float(error), 3),
                "seconds",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        return float(error), full.ravel().astype(float)

    result = minimize(
        loss,
        np.zeros(P.size),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": steps, "maxcor": 7, "ftol": 1.0e-8},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or result.status > 1:
        raise FloatingPointError("Illumination solve failed: " + str(result.message))
    dc = np.zeros((len(mask), F.shape[1]), "f")
    dc[index] = (result.x.reshape(P.shape).astype("f") * P) @ Q.T
    print("illumination solver", result.message, flush=True)
    return dc, full_gain

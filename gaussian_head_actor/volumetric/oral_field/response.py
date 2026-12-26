# SPDX-License-Identifier: MIT
"""Calibrate independent upper and lower optical visibility on actual raw apertures."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from scipy.special import expit

from . import check
from .photo import Data, load, optical
from .runtime import optical_coordinates
from .sources import digest, smooth
from .stereo import probability


def measure(data, component, view, steps):
    # The inserted rigid points are always in the projected depth order. Optical density,
    # occlusion and illumination of pre-existing points vary linearly with the two gates.
    z, _active = component
    delta = check.apply(data, component, view)
    after = check.support(data, component, view)
    G1 = optical(data, after, delta)[3]
    initial = optical(data, view, delta)[3]
    G0 = G1.copy()
    G0[: len(initial), 6:] = initial[:, 6:]
    selected = (after["index"] >= 0) & (z["crown"][after["index"], 12] > 0.0)
    G0[selected, 6] = 0.0
    G0[selected, 7:] = G1[selected, 7:]
    target = view["goal"]
    n, w = target.shape[:2]
    seam = 0.5 * (view["metric"][12:15] + data.layout["inc0"])
    q = (seam @ view["W"][:3, :3].T + view["W"][:3, 3]) @ view["K"].T
    below = smooth((np.arange(n, dtype="f")[:, None] + 0.5 + view["box"][1] - q[1] / q[2]) / 3.0 + 0.5)
    # Mid-aperture pressure provides two local objective functions. This image-space
    # partition is never available at runtime and never used for reconstruction.
    p = probability(target)
    pressure = np.maximum(p, view["pressure"])
    weight = view["mask"] * (0.16 + 0.84 * pressure) * (3.0 / float(view["scale"])) ** 1.6
    regions = np.stack([(1.0 - below) * weight, below * weight])
    tags = after["tag"]
    groups = np.where(tags == 9, 0, np.where(tags == 10, 1, 2)).astype("i")
    scores = []
    for g in steps:
        G = G0.copy()
        G[:, 6:] += float(g) * (G1[:, 6:] - G0[:, 6:])
        picture, mixture, _ = data.engine.integrate(G, view["bg"], (n, w), groups, 3, False)
        residual = picture - target
        loss = np.sqrt(residual**2 + 0.024**2).mean(2)
        for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
            e = (residual[a] - residual[b]) - 0.018 * (target[a] - target[b])
            loss[a] += 0.34 * np.sqrt(e**2 + 0.019**2).mean(2)
        local = np.sum(regions * loss[None], axis=(1, 2))
        rgb = np.sum(regions * abs(residual[None]).mean(3), axis=(1, 2))
        target_upper = p * (1.0 - below)
        target_lower = view["lower_target"] * below
        demand = np.stack([target_upper, target_lower])
        flux = np.stack([mixture[:, :, 0, 0], mixture[:, :, 1, 0]])
        missed = np.maximum(0.0, 0.83 - flux)
        cover = np.sum(regions * demand * missed**2, axis=(1, 2))
        red = smooth((target[:, :, 0] - target[:, :, 1] - 0.14) / 0.13) * smooth(
            (0.48 - target[:, :, 1]) / 0.18
        )
        excess = np.sum(regions * red[None] * flux**2, axis=(1, 2))
        scores.append(np.stack([local, rgb, cover, excess], axis=-1))
    return np.stack(scores, axis=1)


def prepare(data, component):
    data.train_only()
    z, active = component
    if not np.all(active) or "profile" not in z or "coverage" in z:
        raise ValueError("Input must be a full-arch profile without an existing visibility fit")
    m = data.receipt["metric"]
    y0 = data.layout["inc0"][1]
    inc = m[:, 13] - y0
    gap = m[:, 21]
    width = m[:, 3]
    show = smooth((inc - 3.8) / 6.0) * smooth((gap - 11.0) / 11.0) * smooth((width - 27.0) / 7.0)
    select = np.flatnonzero(show > 0.025)
    t = time.perf_counter()
    steps = np.linspace(0.0, 1.0, 9)
    out = []
    for j, i in enumerate(select):
        row = data.row(int(i))
        out.append(measure(data, component, row, steps))
        if j % 15 == 0:
            print(
                "sample", j + 1, "of", len(select), "seconds", round(time.perf_counter() - t, 1), flush=True
            )
    return {
        "scores": np.stack(out),
        "metric": m[select],
        "gate": show[select],
        "steps": steps,
        "slot": select,
        "origin": np.array(y0),
    }


def coordinates(metric, origin):
    m = torch.as_tensor(metric, dtype=torch.float32)
    return (
        optical_coordinates(m[:, 13] - origin, m[:, 19] - origin, m[:, 10] - origin, m[:, 21], m[:, 3])
        .numpy()
        .astype(float)
    )


def solve(z, force=0.26, prior=1.5, witness=None, confidence=12.0):
    m = z["metric"]
    scores = z["scores"].astype(float)
    demand = scores[:, :, :, 0] + force * (scores[:, :, :, 2] + 0.68 * scores[:, :, :, 3])
    basis = coordinates(m, float(z["origin"]))
    # Broad smiles require architecture even where measurements are sparse. Constrain the
    # sign of response to lip lift and width. Contact and camera position are never inputs.
    priors = np.array(
        [[-1.0, 3.3, 2.4, 1.7, 0.0, 1.0, -0.5, 0.3], [-0.45, 2.9, 2.1, 1.5, -1.9, 0.5, -0.65, 1.45]]
    )
    lo = np.array([-6.0, 0.2, 0.2, 0.0, -6.0, -4.0, -4.0, -4.0])
    hi = np.array([4.0, 9.0, 9.0, 8.0, 5.0, 6.0, 4.0, 6.0])
    bounds = list(zip(lo, hi))
    measured = None
    if witness is not None:
        if witness.shape != (5,) or not np.isfinite(witness).all() or np.max(abs(witness)) > 100.0:
            raise ValueError("Invalid held measurement")
        measured = optical_coordinates(*torch.from_numpy(witness.astype("f"))).numpy().astype(float)
    parameters = []
    solved = []
    for k, target in enumerate(priors):
        raw = demand[:, k]
        erosion = np.maximum(1.0, np.ptp(raw, axis=1) / 85.0)
        curve = (raw - raw[:, 0, None]) / erosion[:, None]
        interp = PchipInterpolator(z["steps"], curve, axis=1)
        slopes = interp.derivative()
        strength = np.sqrt(np.maximum(0.1, z["gate"]))

        def objective(theta, interp=interp, slopes=slopes, target=target, strength=strength):
            gate = expit(basis @ theta)
            values = np.diag(interp(gate))
            dy = np.diag(slopes(gate))
            delta = theta - target
            penalty = prior * np.array([1.4, 1.0, 1.0, 1.05, 1.2, 1.15, 1.4, 1.25])
            loss = np.mean(strength * values) + 0.5 * np.sum(penalty * delta**2)
            grad = (basis.T @ (strength * dy * gate * (1.0 - gate))) / len(gate) + penalty * delta
            if measured is not None:
                # A complete, textured arch on a measured held aperture supplies a physical
                # exposure constraint where registered open views are otherwise sparse.
                gap = float(measured @ theta) - 3.65
                loss += 0.5 * confidence * gap * gap
                grad += confidence * gap * measured
            return float(loss), grad

        solution = minimize(
            objective,
            target,
            jac=True,
            bounds=bounds,
            method="L-BFGS-B",
            options={"maxiter": 70, "ftol": 1.0e-9},
        )
        if not np.isfinite(solution.x).all() or not np.isfinite(solution.fun):
            raise ValueError("Bad coverage solution")
        y = expit(basis @ solution.x)
        print(
            "arch",
            k,
            "loss",
            round(objective(target)[0], 3),
            round(solution.fun, 3),
            "parameters",
            solution.x.round(3),
            "response",
            np.percentile(y, [5, 50, 95]).round(3),
            flush=True,
        )
        parameters.append(solution.x)
        solved.extend([z["steps"][np.argmin(raw, axis=1)], y])
    trace = np.column_stack([z["slot"], m[:, [13, 19, 10, 21, 3]], *solved])
    return np.asarray(parameters, "f"), trace


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", required=True, type=Path)
    p.add_argument("--name", default="visible")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--force", type=float, default=0.26)
    p.add_argument("--prior", type=float, default=1.50)
    p.add_argument("--anchor", type=Path)
    p.add_argument("--confidence", type=float, default=12.0)
    a = p.parse_args()
    if (
        not 0.0 <= a.confidence <= 100.0
        or not a.name.isidentifier()
        or not 0.0 <= a.force <= 1.5
        or not 0.01 <= a.prior <= 20.0
    ):
        raise ValueError("Invalid visibility settings")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    data = Data(a.out)
    data.train_only()
    component = check.read(data, a.seed)
    marker = digest(data.work / "identity.json")
    signature = digest(a.seed)
    if a.reuse is None:
        values = prepare(data, component)
        np.savez(data.work / (a.name + "_loss.npz"), identity=marker, seed=signature, **values)
    else:
        values = load(a.reuse)
        if str(values["identity"]) != marker or str(values["seed"]) != signature:
            raise ValueError("Mismatched source or field")
    witness = None
    if a.anchor is not None:
        factor = load(a.anchor)
        if set(factor) != {"video", "registration", "witness"} or "supplement" not in component[0]:
            raise ValueError("Prior requires identified supplemental scan geometry")
        for key in ("video", "registration"):
            if str(factor[key]) != str(component[0].get("supplement_" + key, "")):
                raise ValueError("Geometry and visibility prior must use the same registered source")
        witness = factor["witness"]
        component[0]["anchor_digest"] = np.array(digest(a.anchor))
        print("held activation prior", witness.round(3), flush=True)
    weights, trace = solve(values, a.force, a.prior, witness, a.confidence)
    target = data.out / (a.name + ".npz")
    draft = target.with_suffix(".partial.npz")
    np.savez_compressed(draft, **component[0], coverage=weights)
    draft.replace(target)
    np.savetxt(
        data.out / (a.name + "_gate.csv"),
        trace,
        delimiter=",",
        fmt="%.6f",
        comments="",
        header="slot,incisor,top,lip,gap,width,ideal_upper,fit_upper,ideal_lower,fit_lower",
    )
    print("saved", target.name, target.stat().st_size, flush=True)


if __name__ == "__main__":
    run()

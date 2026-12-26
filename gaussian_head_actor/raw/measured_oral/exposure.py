# SPDX-License-Identifier: MIT
"""Estimate occlusal edges and aperture response from physical registered samples."""

from __future__ import annotations

import csv
import json

import cv2 as cv
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from gaussian_head_actor.volumetric.oral_field import sources
from gaussian_head_actor.volumetric.oral_field.runtime import signature
from gaussian_head_actor.volumetric.oral_field.sources import smooth
from gaussian_head_actor.volumetric.train.capture import RegisteredCapture

from .prepare import Survey, data


def enamel(rgb):
    red, g, b = np.moveaxis(rgb, -1, 0)
    value = smooth((g - 0.24) / 0.23) * smooth((red - 0.3) / 0.20)
    return (
        value
        * smooth((0.28 - red + g) / 0.14)
        * smooth((0.24 - g + b) / 0.13)
        * smooth((g - b + 0.15) / 0.12)
    )


def sample(frame, points, origin, lower):
    W, K, metric = frame["W"], frame["K"], frame["metric"]
    rotation = metric[22:31].reshape(3, 3) if lower else np.eye(3, dtype="f")
    basis = rotation @ W[:3, :3].T
    center = metric[12:15] if lower else origin
    v = points @ basis + center @ W[:3, :3].T + W[:3, 3]
    if np.min(v[..., 2]) < 1.0:
        raise ValueError("Invalid camera projection")
    uv = v[..., :2] / v[..., 2:] * np.diag(K)[:2] + K[:2, 2] - 0.5
    rgb = cv.remap(frame["raw"], uv.astype("f"), None, cv.INTER_LINEAR)
    return rgb.astype("f") / 255.0, basis[:, 2]


def margin(frame, chart, origin, lower):
    step = 0.125
    shift = np.arange(-5.0, 5.1, step, dtype="f")
    pts = np.broadcast_to(chart["xyz"][0], (len(shift), len(chart["x"]), 3)).copy()
    pts[:, :, 1] = chart["margin"][None] + shift[:, None]
    rgb, look = sample(frame, pts, origin, lower)
    p = enamel(rgb)
    sign = 1 if lower else -1
    deriv = ndimage.gaussian_filter(rgb[..., 1], (0.21 / step, 1.15), order=(1, 0)) / step * sign
    idx = np.arange(len(shift))
    inside = np.stack([p[np.clip(idx + sign * k, 0, len(shift) - 1)] for k in [2, 5, 9, 13]]).mean(0)
    score = smooth((deriv - 0.025) / 0.22) * inside * np.exp(-0.5 * (shift[:, None] / 2.85) ** 2)
    x = chart["x"]
    valid = (
        (chart["normal"] @ look > 0.36)
        & (np.max(chart["uniform"], axis=0) > 0.45)
        & (np.abs(x) < (9.8 if lower else 16.5))
        & (score.max(0) > 0.27)
    )
    if valid.sum() < 8:
        return 0, 0.0, 0.0, 0.0
    # Thresholded confidence saturates at high contrast. Resolve the margin
    # with its actual signed slope, avoiding a bias toward the search origin.
    y = shift[np.argmax(score * deriv, axis=0)][valid]
    return int(valid.sum()), *np.percentile(y, [20, 50, 80])


def carriers(chart, lower):
    y = chart["y"]
    height = (y[:, None] - chart["margin"][None]) * (1 if lower else -1)
    rgb = chart["albedo"]
    use = (
        (height > 0.5)
        & (height < (3.05 if lower else 5.0))
        & (chart["uniform"] > 0.68)
        & (rgb[:, :, 1] > 0.36)
        & (np.abs(chart["x"][None]) < 12.0)
    )
    row, col = np.nonzero(use)
    if len(row) < 80:
        raise ValueError("Not enough well-supported enamel samples")
    return chart["xyz"][row, col], rgb[row, col], chart["normal"][col]


def transfer(frame, bundle, origin, lower, shift):
    xyz, rgb, normals = bundle
    tap = xyz.copy()
    tap[:, 1] += shift
    image, look = sample(frame, tap[None], origin, lower)
    value = image[0]
    u = normals @ look
    soft = smooth((value[:, 0] - 0.24) / 0.26) * smooth((0.25 - value[:, 0] + value[:, 1]) / 0.12)
    ok = (u > 0.47) & (soft > 0.35) & (np.abs(xyz[:, 0]) < 8.0)
    if ok.sum() < 40:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0
    color = np.median(value[ok] / np.maximum(rgb[ok], 0.08), axis=0)
    luminance = np.asarray([0.25, 0.58, 0.17])
    ratio = np.median((value[ok] @ luminance) / (rgb[ok] @ luminance))
    return int(ok.sum()), float(np.median(u[ok])), float(ratio), *color


def collect(args):
    cap = RegisteredCapture.from_json(args.capture)
    folder = args.output
    layout = data(folder / "geometry.npz")
    survey = Survey(cap, args.footage, layout)
    receipt = json.loads((folder / "evidence.json").read_text())
    if (
        receipt["inputs"] != survey.info
        or receipt["split"] != signature(cap.sequence.check)
        or receipt["driver"] != sources.digest(cap.driver)
        or receipt["capture"] != sources.digest(args.capture)
    ):
        raise ValueError("Capture changed since dental survey")
    charts = [data(folder / name) for name in ("upper.npz", "lower.npz")]
    sites = [carriers(chart, bool(k)) for k, chart in enumerate(charts)]
    origin = layout["inc0"]
    ids = survey.train
    pose = layout["metric"][ids]
    use = (pose[:, 21] > 7.9) & np.isin(survey.seq.kind[ids], [0, *receipt["holds"]])
    table = []
    for frame in survey.samples(ids[use]):
        m = frame["metric"]
        values = {
            "row": frame["row"],
            "frame": frame["frame"],
            "kind": frame["kind"],
            "group": frame["group"],
            "inc": m[13] - origin[1],
            "top": m[19] - origin[1],
            "lip": m[10] - origin[1],
            "depth": m[11] - origin[2],
            "gap": m[21],
            "width": m[3],
        }
        for j, prefix in enumerate(["up_", "lo_"]):
            n, lo, delta, hi = margin(frame, charts[j], origin, j)
            values[prefix + "count"] = n
            values[prefix + "delta"] = float(delta)
            values[prefix + "spread"] = float(hi - lo)
            measured = n >= 22 and (
                abs(delta) <= 3.25 or (not j and frame["kind"] == receipt["holds"][1])
            )
            out = transfer(frame, sites[j], origin, j, delta) if measured else np.zeros(6)
            for col, v in zip(("n", "cos", "lum", "r", "g", "b"), out, strict=True):
                values[prefix + col] = float(v)
        table.append(values)
    if len(table) < 60:
        raise ValueError("Too few observations for calibrated aperture illumination")
    with (folder / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print("Exposed training observations", len(table), flush=True)


def basis(x):
    return np.stack(
        [
            np.ones(len(x)),
            smooth((x["gap"] - 10.5) / 7.5),
            smooth((x["inc"] - 0.5) / 5.5),
            smooth((-x["top"] - 1.3) / 8.3),
            smooth((x["lip"] - 2.3) / 4.2),
        ],
        1,
    )


def fit(folder):
    table = np.genfromtxt(folder / "measurements.csv", delimiter=",", names=True)
    receipt = json.loads((folder / "evidence.json").read_text())
    if not np.isin(table["row"], receipt["train"]).all() or len(np.unique(table["row"])) != len(table):
        raise ValueError("Only distinct training measurements may inform irradiance")
    matrix = basis(table)
    coef, tint = [], []
    for lower, prefix in enumerate(("up_", "lo_")):
        facing = table[prefix + "cos"]
        number = table[prefix + "n"]
        active = (
            (facing > 0.60)
            & (number > 80)
            & (table["top"] < 0.6)
            & ((table["width"] > 30.0) | (table["kind"] == receipt["holds"][1]))
        )
        weights = np.sqrt(np.clip((facing - 0.52) / 0.33, 0.07, 1.0) * np.clip(number / 300.0, 0.20, 1.0))
        count = np.bincount(table["group"][active].astype(int), minlength=int(table["group"].max()) + 1)
        if active.sum() < 40 or np.sum(count > 6) < 3:
            raise ValueError("Insufficient independent visible performances")
        weights *= np.sqrt(50.0 / np.maximum(12, count[table["group"].astype(int)])) * active
        target = table[prefix + "lum"]

        def residual(z, weight=weights, observed=target):
            return weight * (matrix @ z - observed)

        start = [0.60, 0.14, 0.13, 0.03, 0.03] if lower else [0.65, 0.08, 0.002, 0.33, 0.01]
        upper = [0.94, 0.27, 0.28, 0.12, 0.15] if lower else [0.92, 0.19, 0.03, 0.52, 0.08]
        solved = least_squares(
            residual, start, bounds=([0.42, 0.0, 0.0, 0.0, 0.0], upper), loss="soft_l1", f_scale=0.067
        )
        if not solved.success:
            raise RuntimeError("Calibrating the arch irradiance failed")
        coef.append(solved.x)
        rgb = np.column_stack([table[prefix + k] for k in ["r", "g", "b"]])
        # Fit a chromatic correction independently of exposure. Shadows on the
        # lower teeth and saturation at the upper root move with the aperture.
        shade = rgb / np.maximum(target[:, None], 0.1)
        chroma = []
        for c in range(3):

            def color_fit(v, weight=weights, observed=shade[:, c]):
                return np.r_[weight * (1.0 + matrix @ v - observed), 2.0 * v]

            result = least_squares(
                color_fit, np.zeros(5), bounds=(-0.11, 0.11), loss="soft_l1", f_scale=0.03
            )
            if not result.success:
                raise RuntimeError("Calibrating chromatic transfer failed")
            chroma.append(result.x)
        tint.append(chroma)
        for group in np.flatnonzero(count > 0):
            use = (table["group"] == group) & active
            y = matrix[use] @ solved.x
            print(
                "arch",
                lower,
                "group",
                group,
                "n",
                use.sum(),
                "fit median/observed/MAE",
                np.round([np.median(y), np.median(target[use]), np.median(abs(y - target[use]))], 3),
            )
    np.savez_compressed(
        folder / "illumination.npz", irradiance=np.asarray(coef, "f"), tint=np.asarray(tint, "f")
    )

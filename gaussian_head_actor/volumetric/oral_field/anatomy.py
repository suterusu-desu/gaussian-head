# SPDX-License-Identifier: MIT
"""Calibrate crown and visible cervix supports. Optional geometry-only held scan."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as nd
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from . import alignment
from .check import read
from .photo import Data, load
from .sources import digest, smooth
from .stereo import InsufficientExposure, matches, measure, parallax


def seam(layer):
    x, y = layer["x"], layer["y"]
    step = float(y[1] - y[0])
    # Central trough in visible crown height. Find before cross-expression fusion.
    h = np.sum(layer["uniform"], 0) * step
    indices = find_peaks(-h, distance=round(2.5 / step), prominence=0.09)[0]
    keep = indices[(abs(x[indices] - 2.0) < 4.0) & (h[indices] > 2.0)]
    if not len(keep):
        raise InsufficientExposure("Insufficient central incisor evidence")
    return float(x[keep[np.argmin(h[keep])]])


def resolve_arch(data, ids, lower, spacing):
    """Use the nominal rigid pose if supported. Recover a complementary lower pose when occluded."""
    data.train_only()
    if not lower:
        layer = measure(data, ids, False, spacing)
        try:
            seam(layer)
        except InsufficientExposure:
            layer["central_x"] = np.array(alignment.landmark(layer, False), "f")
        return layer
    try:
        layer = measure(data, ids, True, spacing)
        alignment.grade(layer)
        seam(layer)
        return layer
    except InsufficientExposure as error:
        print("reselect lower exposure", str(error), flush=True)
        return alignment.recover(data, spacing)


def geometry(data, layer, lower, extra, crest, depth, relief):
    # Retain physical arch curvature and irregularities supported by raw parallax.
    x, y = layer["x"], layer["y"]
    step = float(y[1] - y[0])
    mid = float(layer["central_x"]) if "central_x" in layer else seam(layer)
    u = x - mid
    front = abs(u) < 5.5
    edge = layer["margin"].copy()
    dy = (y[:, None] - edge[None]) * (1.0 if lower else -1.0)
    pos = layer["xyz"].copy()
    upper = not lower
    source_z = pos[0, :, 2]
    blend = np.zeros_like(x)
    extend = 0.0
    if extra is not None:
        key = "lower" if lower else "upper"
        values = extra[key]
        if (
            values.ndim != 2
            or values.shape[1] != 5
            or len(values) < 20
            or not np.isfinite(values).all()
            or np.max(abs(values)) > 50.0
            or np.any(np.diff(values[:, 0]) <= 0.0)
            or np.min(values[:, 4]) < 0.0
            or np.max(values[:, 4]) > 1.0
        ):
            raise ValueError("Invalid geometry-only arch")
        ey, ez, span, w = [np.interp(u, values[:, 0], col).astype("f") for col in values.T[1:]]
        blend = relief * w
        diff = nd.gaussian_filter1d(ez - (source_z - np.median(source_z[front])), 0.46 / step)
        pos[:, :, 2] += blend[None] * np.clip(diff, -1.75, 1.75)
        edge += blend * np.clip(ey - (edge - np.median(edge[front])), -1.25, 1.25)
        if upper:
            height = np.sum(layer["uniform"] > 0.44, 0) * step
            change = nd.gaussian_filter1d(span - height, 0.4 / step)
            extend = blend[None] * np.clip(change[None] / 8.0, -0.15, 0.10)
    # The apparent incisal shift between the held and open evidence is regularised in mm.
    edge += crest
    pos[:, :, 1] = edge[None] + dy * (1.0 if lower else -1.0) * (1.0 + extend)
    pos += depth * layer["normal"][None]
    print(
        "arch",
        int(lower),
        "midline",
        round(float(mid + data.layout["inc0"][0]), 3),
        "edge y",
        round(float(np.median(edge[front]) + data.layout["inc0"][1]), 3),
        "depth",
        round(float(np.median(pos[0, front, 2]) + data.layout["inc0"][2]), 3),
        flush=True,
    )
    return pos, dy, u


def surface(data, layer, lower, extra, crest, depth, relief, margin, gain, contrast):
    pos, dy, u = geometry(data, layer, lower, extra, crest, depth, relief)
    step = float(np.diff(layer["y"])[0])
    rgb = layer["albedo"]
    p = layer["uniform"]
    dose = layer["dose"]
    n = layer["normal"]
    m = smooth((p - 0.095) / 0.48)
    distance = nd.distance_transform_edt(m < 0.42, sampling=(step, step))
    # Include shallow, contiguous reddish gum from the same raw rays. Sparse specular and
    # dark unsupported samples cannot bridge an unobserved area in this support.
    if lower:
        score = m * smooth((5.9 - dy) / 1.5)
    else:
        red = smooth((rgb[:, :, 0] - rgb[:, :, 1] - 0.018) / 0.09) * smooth((rgb[:, :, 0] - 0.22) / 0.21)
        gingiva = red * smooth((margin - distance) / 0.65) * smooth((dy - 3.0) / 1.5)
        score = np.maximum(m, gingiva)
    score *= smooth((dose - 1.25) / 4.0) * smooth((dy + 0.26) / 0.50) * smooth((22.0 - abs(u[None])) / 3.5)
    score *= smooth((12.2 - dy) / 1.65)
    # The intensity contours come exclusively from the original registered raw sources.
    # Expressing local structure around each measured mean avoids any material transfer
    # from the supplemental geometry sweep.
    weight = nd.gaussian_filter1d(score, 0.92 / step, axis=1)
    avg = nd.gaussian_filter1d(rgb * score[:, :, None], 0.92 / step, axis=1) / np.maximum(
        0.08, weight[:, :, None]
    )
    light = np.clip((rgb - avg) @ np.array([0.24, 0.57, 0.19]), -0.080, 0.040)
    color = rgb + (contrast * light + gain * m)[:, :, None]
    color = np.clip(color, 0.015, 1.08)
    # A shallow surface valley at a repeatedly dark interdental seam. Depth is bounded
    # by the camera-independent local variability in the registered arch.
    pos += n[None] * np.clip(-2.4 * light, -0.10, 0.24)[:, :, None]
    dx, dy3 = np.gradient(pos, axis=1), np.gradient(pos, axis=0)
    length = np.linalg.norm(dx, axis=2)
    dx *= (np.clip(length, 0.74 * step, 1.85 * step) / np.maximum(length, 1.0e-5))[:, :, None]
    frame = np.stack([dx * 0.70, dy3 * 0.68, step * 0.34 * np.broadcast_to(n, pos.shape)], -1)
    spread = frame @ frame.transpose(0, 1, 3, 2)
    alpha = 0.772 * score
    valid = alpha > 0.036
    groups, _count = nd.label(valid)
    sizes = np.bincount(groups.ravel())
    valid &= sizes[groups] >= 12
    model = np.column_stack(
        [pos[valid] + data.layout["inc0"], spread[valid].reshape(-1, 9), alpha[valid], color[valid]]
    )
    return model.astype("f")


def redistribute(data, model, tag):
    ids = np.flatnonzero(data.tag == tag)
    dose = data.stats[:, 0]
    d = cKDTree(model[:, :3]).query(data.layout["coord"][ids], workers=1)[0]
    cost = np.sqrt(np.maximum(dose[ids], 0.0) / 0.0015) + 0.052 * d
    slots = ids[np.argsort(cost)[: len(model)]]
    if len(slots) != len(model) or np.max(dose[slots]) > 0.15:
        raise ValueError("Insufficient low-dose native samples, increase spacing")
    print(
        "recovered",
        tag,
        len(model),
        "moved dose",
        round(float(dose[slots].sum()), 4),
        "max",
        round(float(dose[slots].max()), 5),
        "original",
        round(float(dose[ids].sum()), 1),
        flush=True,
    )
    return slots[np.argsort(data.layout["coord"][slots, 0])], model[np.argsort(model[:, 0])]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=Path, required=True)
    p.add_argument("--scan", type=Path)
    p.add_argument("--name", default="crest")
    p.add_argument("--spacing", type=float, default=0.295)
    p.add_argument("--upper", type=float, default=-0.34)
    p.add_argument("--lower", type=float, default=-1.40)
    p.add_argument("--uz", type=float, default=-1.15)
    p.add_argument("--lz", type=float, default=-2.35)
    p.add_argument("--margin", type=float, default=2.55)
    p.add_argument("--relief", type=float, default=0.7)
    p.add_argument("--contrast", type=float, default=1.1)
    p.add_argument("--dimmer", type=float, default=-0.034)
    p.add_argument("--reuse", type=Path)
    a = p.parse_args()
    if (
        not a.name.isidentifier()
        or not 0.25 <= a.spacing <= 0.46
        or not -1.5 <= a.upper <= 1.5
        or not -2.8 <= a.lower <= 1.5
        or not -3.0 <= a.uz <= 1.0
        or not -4.0 <= a.lz <= 1.0
        or not 0.0 <= a.margin <= 5.0
        or not 0.0 <= a.relief <= 1.0
        or not 0.0 <= a.contrast <= 2.5
        or not -0.18 <= a.dimmer <= 0.12
    ):
        raise ValueError("Invalid configuration")
    cv2.setNumThreads(1)
    data = Data(a.out)
    data.train_only()
    base, _ = read(data, a.seed)
    if "crown" in base or "anchor" in base:
        raise ValueError("Use an unmodified residual seed")
    marker = digest(data.work / "identity.json")
    if a.reuse is None:
        ids = matches(data)
        charts = []
        offsets = []
        for lower in (False, True):
            chart = resolve_arch(data, ids, lower, a.spacing)
            offset = parallax(data, lower, chart)
            charts.append(chart)
            offsets.append(offset)
        np.savez_compressed(
            data.work / (a.name + "_charts.npz"),
            identity=marker,
            offsets=offsets,
            spacing=a.spacing,
            **{str(i) + k: v for i, q in enumerate(charts) for k, v in q.items()},
        )
    else:
        z = load(a.reuse)
        if str(z["identity"]) != marker or abs(float(z["spacing"]) - a.spacing) > 1.0e-6:
            raise ValueError("Mismatched chart registration")
        charts = [{k[1:]: v for k, v in z.items() if k.startswith(str(i))} for i in (0, 1)]
        offsets = z["offsets"]
    extra = load(a.scan) if a.scan is not None else None
    if extra is not None:
        if set(extra) != {"upper", "lower", "video", "registration"}:
            raise ValueError("Only accept geometry-only supplementary evidence")
        for key in ("video", "registration"):
            value = str(extra[key])
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Invalid geometry source receipt")
            base["supplement_" + key] = np.array(value)
        print(
            "additional geometric source",
            str(extra["video"]),
            "registration",
            str(extra["registration"]),
            flush=True,
        )
    template = np.zeros((len(data.tag), 16), "f")
    for lower, layer in enumerate(charts):
        crest = a.lower if lower else float(np.clip(offsets[0][1] + a.upper, 0.3, 2.4))
        depth = a.lz if lower else a.uz
        model = surface(
            data,
            layer,
            lower,
            extra,
            crest,
            depth,
            a.relief,
            a.margin,
            a.dimmer * (0.44 if lower else 1.0),
            a.contrast,
        )
        slots, model = redistribute(data, model, 9 + lower)
        template[slots] = model
    if extra is not None:
        base["supplement"] = np.array(digest(a.scan))
    target = data.out / (a.name + ".npz")
    from .gate import attach

    z = attach(data, base, template)
    draft = target.with_suffix(".partial.npz")
    np.savez_compressed(draft, **z)
    draft.replace(target)
    print("saved", target.name, "bytes", target.stat().st_size, "active", z["mask"].sum(), flush=True)


if __name__ == "__main__":
    run()

# SPDX-License-Identifier: MIT
"""Admit a development prefix, register the upper face and measure visible dental bands."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from ..geometry import project


def signature(*tables):
    h = hashlib.sha256()
    for table in tables:
        a = np.ascontiguousarray(table)
        if a.dtype.kind not in "bifu":
            raise ValueError("Expected numeric data")
        h.update(repr((a.shape, a.dtype.str)).encode("ascii"))
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _prefix(path, key, shape, stop, kind):
    """Read only the first rows of a C-order NumPy member, even if the rest is invalid."""
    with ZipFile(path) as z, z.open(key + ".npy") as f:
        fmt = np.lib.format
        version = fmt.read_magic(f)
        header = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}.get(version)
        if header is None:
            raise ValueError("Unsupported measurement format")
        size, fortran, dtype = header(f)
        if size != shape or fortran or dtype.kind != kind or not 0 < stop <= size[0]:
            raise ValueError(f"Invalid shape, ordering or type for {key}")
        count = stop * int(np.prod(size[1:]))
        return np.frombuffer(f.read(count * dtype.itemsize), dtype, count).reshape((stop, *size[1:]))


def boundary(folder, count, requested):
    """Honor an explicitly declared reserve. Otherwise default to an even split."""
    manifest = Path(folder) / "scope.json"
    limit = count // 2
    if manifest.is_file():
        spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(spec, dict):
            raise ValueError("Expected a reserve manifest object")
        match = re.fullmatch(r"0\.\.(\d+) development, (\d+)\.\.(\d+) reserve", str(spec.get("partition")))
        if not match:
            raise ValueError("Expected a disjoint development and reserve partition")
        last, limit, end = map(int, match.groups())
        if last + 1 != limit or end + 1 != count:
            raise ValueError("Inconsistent reserve boundary")
    stop = limit if requested is None else requested
    if not isinstance(stop, int) or not 12 <= stop <= limit < count:
        raise ValueError("Development prefix overlaps the reserve or lacks support")
    return stop


def faceplane(p):
    v = p[:, 263] - p[:, 33]
    a = np.linalg.norm(v, axis=1)
    if np.any(a < 16.0):
        raise ValueError("Degenerate eye landmarks")
    x = v / a[:, None]
    t = np.stack([x, x[:, ::-1] * [-1.0, 1.0]], axis=2) * (100.0 / a[:, None, None])
    center = (p[:, 33] + p[:, 263]) * 0.5
    return (p - center[:, None]) @ t, t, center, a


def _poses(p):
    uv = faceplane(p)[0]
    x, y = uv.transpose(2, 0, 1)
    gap = (y[:, [14, 87, 317]] - y[:, [13, 82, 312]]).mean(1)
    width = x[:, 291] - x[:, 61]
    eye = y[:, [145, 374]].mean(1) - y[:, [159, 386]].mean(1)
    lo = np.flatnonzero((gap < np.percentile(gap, 16) + 0.75) & (eye > 0.75 * np.percentile(eye, 90)))[:16]
    stable = (gap > 0.956 * np.percentile(gap, 94)) & (width > 0.9 * np.percentile(width, 70))
    hi = np.flatnonzero(stable & (eye < np.percentile(eye, 35) + 1.0))
    if min(len(lo), len(hi)) < 6 or np.intersect1d(lo, hi).size:
        raise ValueError("Expected separate, well-supported neutral and expressive holds")
    return gap, lo, hi


def _pnp(X, xy, s, K, initial=None, prior=None, cut=3.0):
    X, xy, s, K = [np.ascontiguousarray(v, dtype="d") for v in (X, xy, s, K)]
    if initial is None:
        ok, R, t = cv.solvePnP(X, xy, K, None, flags=cv.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("Unregistered")
        p = np.r_[R.ravel(), t.ravel()]
    else:
        p = np.r_[cv.Rodrigues(initial[:3, :3])[0].ravel(), initial[:3, 3]]
    for _ in range(18):
        uv, jac = cv.projectPoints(X, p[:3], p[3:], K, None)
        err = uv[:, 0] - xy
        weight = 1.0 / (np.maximum(s, 0.95) ** 1.25 * np.sqrt(1.0 + (err**2).sum(1) / cut**2))
        d = np.sqrt(weight).repeat(2)
        A = jac[:, :6] * d[:, None]
        b = -err.ravel() * d
        if prior is not None:
            A = np.r_[A, np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0 / prior[1]]])]
            b = np.r_[b, [(prior[0] - p[5]) / prior[1]]]
        step = np.linalg.lstsq(A, b, rcond=None)[0]
        p += step
        if np.linalg.norm(step) < 1.0e-7:
            break
    W = np.eye(4)
    W[:3, :3] = cv.Rodrigues(p[:3])[0]
    W[:3, 3] = p[3:]
    return W


def _register(V, masks, m, gap, lo, hi, lm, xy, sd, K):
    X = V[lm].astype("d")
    G = lambda k: masks[k][lm]
    skin = G("skin_exterior")
    upper = G("upper_teeth_and_gums")
    lower = G("lower_teeth_and_gums")
    forehead = G("forehead_region")
    temples = G("left_temple_region") | G("right_temple_region")
    rigid = forehead | temples | G("ears")
    uv0 = np.median(xy[lo], axis=0)
    sd0 = np.median(sd[lo], axis=0)
    _, T, c, span = faceplane(m)
    front = (uv0 - c[lo].mean(0)) @ T[lo].mean(0)
    hard = skin & ((front[:, 1] < -32) | (np.abs(front[:, 0]) > 56) & (front[:, 1] < 28))
    nose = G("nose_region")
    root = nose & (front[:, 1] < 16)
    stable = (rigid | hard | root) & (sd0 < 0.12 * np.median(span[lo]))
    valid = skin & (front[:, 1] < 57) & (sd0 < 0.035 * np.median(span[lo]))
    if valid.sum() < 8 or stable.sum() < 8:
        raise ValueError("Insufficient stable anchors")
    W0 = _pnp(X[valid], uv0[valid], sd0[valid], K)
    bias = uv0 - project(X, W0, K)
    # A wet smile exposes the upper arch but neutral lips occlude it.
    # Never use an invisible neutral arch estimate as tooth identity.
    bias[upper | lower] = 0.0
    scale = np.median(span[lo]) / 100.0
    cut = scale * 1.3
    ws = []
    matched = []
    for i in range(len(m)):
        enabled = (gap[i] > 8.0) & upper & (sd[i] < 0.025 * span[i])
        mask = (stable & (sd[i] < 0.15 * span[i])) | enabled
        w = sd[i].clip(1.0, 0.155 * span[i]).copy()
        w[enabled] *= 0.93
        if mask.sum() < 8:
            raise ValueError("Unregistered training view")
        W = _pnp(X[mask], (xy[i] - bias)[mask], w[mask], K, W0, (W0[2, 3], 44.0), cut)
        ws.append(W)
        residual = (xy[i] - uv0) - (project(X, W, K) - project(X, W0, K))
        residual[upper | lower] = (xy[i] - project(X, W, K))[upper | lower]
        matched.append(residual)
    ws = np.stack(ws)
    res = np.stack(matched)

    return {
        "lm": lm,
        "W": ws,
        "W0": W0,
        "K": K,
        "scale": scale,
        "shift": res,
        "neutral": lo,
        "peak": hi,
        "xy": xy,
        "sd": sd,
        "front": front,
        "rigid": stable,
        "mp": m,
    }


def bands(image, p):
    _, a, c, d = faceplane(p[None].astype("d"))
    span = float(d[0])
    step = 0.35
    b = (p[13] + p[14]) * 0.5
    u = (np.arange(25) - 12) * 0.50
    v = np.arange(-42.0, 42.0, step)
    uv = np.stack(np.meshgrid(u, v), 2)
    xy = uv @ np.linalg.inv(a[0]) + b
    rgb = cv.remap(image.astype("f"), xy[:, :, 0].astype("f"), xy[:, :, 1].astype("f"), cv.INTER_LINEAR)
    r, g, h = rgb.transpose(2, 1, 0).astype("d")
    # Maxillary and mandibular incisors are separated by a dark cavity or red tongue.
    # Locate both contiguous bright, low-red ridges independently, peak by peak.
    contrast = g - 0.72 * np.maximum(r - g, 0) - 0.18 * np.maximum(g - h, 0)
    out = []
    for line in contrast:
        ridge = line > np.maximum(
            102.0, np.percentile(line, 75) + 0.34 * (np.percentile(line, 94) - np.percentile(line, 75))
        )
        a0 = np.r_[False, ridge, False].astype(int)
        idx = np.flatnonzero(np.diff(a0))
        runs = idx.reshape(-1, 2)
        long = runs[np.diff(runs, axis=1)[:, 0] * step > 1.7]
        hi = [(i, j) for i, j in long if v[i] < -5 and v[min(j, len(v) - 1)] < 1.0]
        lo = [(i, j) for i, j in long if v[i] > 2 and v[min(j, len(v) - 1)] < 34]
        if not hi or not lo:
            continue
        a0, a1 = max(hi, key=lambda x: x[1] - x[0])
        b0, b1 = max(lo, key=lambda x: x[1] - x[0])
        out.append(v[[a0, a1, b0, b1]])
    rows = np.stack(out) if out else np.zeros((0, 4))
    if len(rows) < 5:
        return np.full(7, np.nan)
    a, b, c, d = np.median(rows, axis=0)
    return np.array([d - a, b - a, c - b, d - c, len(rows), span, b])


def _robust(x):
    if len(x) < 2:
        raise ValueError("Insufficient keyframes for an expression hold")
    d = np.linalg.norm(x - np.median(x, axis=0), axis=1)
    return np.average(x, axis=0, weights=1.0 / (0.3 + d))


def observe(folder, stop, neutral, groups):
    path = Path(folder)
    raw = np.load(path / "raw.npy", mmap_mode="r", allow_pickle=False)
    if raw.dtype != np.uint8 or raw.shape[1:] != (960, 720, 3):
        raise ValueError("Expected 720 by 960 RGB uint8 exposures")
    count = len(raw)
    stop = boundary(path, count, stop)
    raw = raw[:stop]
    p = _prefix(path / "tracked.npz", "xy", (count, 478, 2), stop, "f").astype("d")
    labels = path / "glr.npz"
    with np.load(labels, allow_pickle=False) as f:
        lm = f["lm"]
    if (
        lm.shape != (729,)
        or lm.dtype.kind not in "iu"
        or len(np.unique(lm)) != len(lm)
        or lm.min() < 0
        or lm.max() >= len(neutral)
    ):
        raise ValueError("Invalid landmark topology")
    xy = _prefix(labels, "xy", (count, len(lm), 2), stop, "f").astype("d")
    sd = _prefix(labels, "sigma", (count, len(lm)), stop, "f").astype("d")
    if not _prefix(labels, "ok", (count,), stop, "b").all() or (sd < 0).any():
        raise ValueError("Invalid admitted landmark confidence")
    predictions = path / "gmr.npz"
    with np.load(predictions, allow_pickle=False) as f:
        rows = f["keyframes"]
        K = f["K"]
        if K.dtype.kind != "f":
            raise ValueError("Invalid camera encoding")
        K = K.astype("d")
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or not len(rows)
        or rows[0] < 0
        or rows[-1] >= count
        or np.any(rows[1:] <= rows[:-1])
    ):
        raise ValueError("Expected ordered keyframe indices")
    ids = rows[rows < stop]
    if len(ids) < 4:
        raise ValueError("Insufficient admitted GMR observations")
    exp = _prefix(predictions, "gmr", (len(rows), 383), len(ids), "f")
    if K.shape != (3, 3) or np.min(np.diag(K)) <= 0 or not np.allclose(K[2], [0.0, 0.0, 1.0]):
        raise ValueError("Invalid camera intrinsics")
    if not all(np.isfinite(a).all() for a in (p, xy, sd, K, exp)):
        raise ValueError("Nonfinite admitted measurement")
    gap, low, high = _poses(p)
    obs = _register(neutral, groups, p, gap, low, high, lm, xy, sd, K)
    obs["seed"] = _robust(exp[np.isin(ids, high)]) - _robust(exp[np.isin(ids, low)])
    optical = np.stack([bands(raw[i], p[i]) for i in high])
    enough = np.isfinite(optical).all(1) & (optical[:, 4] >= 5)
    if enough.sum() < max(5, len(high) // 2):
        raise ValueError("Insufficient direct exposure of both arches")
    # Preserve the precision of the original six-significant-digit band measurements.
    obs["enamel"] = np.char.mod("%.6g", np.column_stack((high[enough], optical[enough]))).astype("d")
    obs["source_signature"] = signature(raw, p, lm, xy, sd, ids, exp, K)
    return obs, raw

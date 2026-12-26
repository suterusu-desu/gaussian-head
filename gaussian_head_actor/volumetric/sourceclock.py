"""Rebuild the raw 24 Hz camera clock without changing the measured samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class Shot:
    name: str
    row: np.ndarray
    check: np.ndarray
    e: np.ndarray
    g: np.ndarray
    W: np.ndarray
    K: np.ndarray
    torso: np.ndarray | None

    def __len__(self):
        return len(self.row)


def interpolate(times, values, count, *, poses=False):
    """Interpolate only within one shot. Preserve recorded values bit-for-bit."""
    times = np.asarray(times)
    values = np.asarray(values)
    if (times.ndim != 1 or times.dtype.kind not in "iu" or len(times) < 2 or len(times) != len(values)
            or min(times) < 0 or max(times) >= count or np.any(times[1:] <= times[:-1])):
        raise ValueError("Expected distinct, ordered in-shot frame numbers")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite control or camera")
    at = np.arange(count).clip(times[0], times[-1])
    out = interp1d(times, values, axis=0, assume_sorted=True)(at).astype(values.dtype)
    if poses:
        rotation = values[:, :3, :3]
        if not np.allclose(np.linalg.det(rotation), 1, atol=0.001):
            raise ValueError("Degenerate camera orientation")
        out[:, :3, :3] = Slerp(times, Rotation.from_matrix(rotation))(at).as_matrix()
    out[times] = values
    return out


def _calibrated_study(capture, k, start, end):
    seq = capture.sequence
    frame = np.asarray(seq.meas[k]["frame"], dtype=int)
    if len(frame) != end - start:
        raise ValueError("Wrong number of held study measurements")
    row = np.full(240, -1, dtype=int)
    row[frame] = np.arange(start, end)
    check = np.zeros(240, dtype=bool)
    check[frame] = seq.check[start:end]

    def continuous(field):
        return interpolate(frame, field[start:end], len(row))

    # The three expression orbits also have independent SfM cameras outside
    # the fit arc. Preserve those angles rather than freezing a profile view.
    f = seq.fits[k]
    if k < 4:
        times = np.asarray(f["f"], dtype=int)
        camera = f["W"]
        good = np.isfinite(camera).all(axis=(1, 2)) & (camera[:, 2, 3] > 0)
        source = np.zeros((len(row), 4, 4), dtype=capture.W.dtype)
        source[times[good]] = camera[good]
        source[frame] = capture.W[start:end]
        anchors = np.union1d(times[good], frame)
        W = interpolate(anchors, source[anchors], len(row), poses=True)
    else:
        W = interpolate(frame, capture.W[start:end], len(row), poses=True)
    torso = None if capture.torso is None else continuous(capture.torso)
    return Shot(f"held-{k}", row, check, continuous(capture.e), continuous(capture.g),
                W, continuous(capture.K), torso)


def clock(capture):
    """Yield nine studies and two orbits. A row of -1 is a review estimate only."""
    seq = capture.sequence
    if len(seq.split.segments) != 5 or len(seq.ranges) != 9 or seq.split.neutral_count != 361:
        raise ValueError("Expected five performances, four held studies and two neutral orbits")
    for i, (start, end) in enumerate(seq.split.segments, 1):
        s = slice(start, end)
        torso = None if capture.torso is None else capture.torso[s]
        yield Shot(f"take-{i}", np.arange(start, end), seq.check[s], capture.e[s], capture.g[s],
                   capture.W[s], capture.K[s], torso)
    for k, (start, end) in enumerate(seq.ranges[5:], 1):
        yield _calibrated_study(capture, k, start, end)
    held = np.isin(np.arange(361), seq.split.neutral_check)
    for name, times, s in (("horizontal", np.arange(240), slice(0, 240)),
                           ("vertical", np.r_[0:240:2, 239], slice(240, 361))):
        row = np.full(240, -1, dtype=int)
        row[times] = seq.size + np.arange(361)[s]
        check = np.zeros(240, dtype=bool)
        check[times] = held[s]
        W = interpolate(times, seq.scene["W"][s], 240, poses=True)
        K = interpolate(times, seq.scene["K"][s], 240)
        yield Shot(name, row, check, np.zeros((240, 383), "f"), np.zeros((240, 2), "f"), W, K, None)


def full_intrinsics(W, hull, size=960, padding=0.075):
    """One lens and principal point for the entire shot. Never reframe an expression."""
    if size < 32 or not (0.0 <= padding < 0.4):
        raise ValueError("Invalid canvas")
    if hull.ndim != 2 or hull.shape[1] != 3 or not len(hull) or not np.isfinite(hull).all():
        raise ValueError("A finite three-dimensional support envelope is required")
    left, right = np.full(2, np.inf), np.full(2, -np.inf)
    for w in W:
        p = hull @ w[:3, :3].T + w[:3, 3]
        if (p[:, 2] < 1).any():
            raise ValueError("Support crosses the camera")
        uv = p[:, :2] / p[:, 2:]
        left = np.minimum(left, uv.min(0))
        right = np.maximum(right, uv.max(0))
    diameter = np.max(right - left)
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError("No projected support")
    f = size * (1.0 - 2 * padding) / diameter
    cx, cy = (size - (left + right) * f) * 0.5
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype="f")

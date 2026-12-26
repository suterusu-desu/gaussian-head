# SPDX-License-Identifier: MIT
"""Distinguish the moving upper wet lip from the free edge of the incisors.

An open smile can give two equally strong dark edges. Only one has a
continuous band of exposed enamel below it. The GNM contact grid proposes
the lip location and the original RGB exposure must support the correction.
"""

from pathlib import Path

import cv2 as cv
import numpy as np

from gaussian_head_actor.raw.wet_rim import lip_samples, margins
from gaussian_head_actor.volumetric.oral_field.sources import decode, smooth

from .prepare import inventory


def _exposure(rgb, wet):
    # All moving views use the original 720-pixel square camera. The samples
    # are in pixel-edge coordinates. Require the tooth return across the
    # middle of the visible arc, so a single specular streak cannot qualify.
    x, y = wet[0, 7:-7].T
    offsets = np.arange(-1, 7, dtype="f")[:, None]
    xx = np.broadcast_to(x - 0.5, (len(offsets), len(x))).astype("f")
    yy = (y + offsets - 0.5).astype("f")
    sample = cv.remap(rgb, xx, yy, cv.INTER_LINEAR)
    profile = np.median(sample.astype("f"), axis=1)
    red, green = profile[-3:, :2].mean(0)
    rise = green - profile[:3, 1].mean()
    return smooth((rise - 12.0) / 20.0) * smooth((47.0 - (red - green)) / 15.0)


def _measure(rgb, points, sigma, indices, previous):
    wet = margins(rgb, points, sigma, indices, 1.0)
    if wet is None:
        return None
    arc = wet[0]
    x = previous[0, :, 0]
    span = arc[-1, 0] - arc[0, 0]
    if x[7] < arc[0, 0] or x[-8] > arc[-1, 0]:
        return None
    old_gap, new_gap = (np.median(line[1, 8:-8, 1] - line[0, 8:-8, 1]) for line in (previous, wet))
    if min(old_gap, new_gap) <= 7.0:
        return None
    upper = np.interp(x, *arc.T)
    discrepancy = np.median((previous[0, :, 1] - upper)[8:-8])
    # Move only a falsely low upper lip. Preserve the trusted outer corners
    # where the projected inner arc can fold over itself in oblique poses.
    support = smooth(np.minimum(x - arc[0, 0], arc[-1, 0] - x) / (0.158 * span))
    correction = support * np.minimum(0.0, upper - previous[0, :, 1])
    evidence = _exposure(rgb, wet) * smooth((min(old_gap, new_gap) - 7.0) / 9.0)
    confidence = evidence * smooth((discrepancy - 2.65) / 2.5)
    return correction, float(confidence), float(discrepancy), float(np.median(arc[7:-7, 1]))


def _release(confidence, separation, height, linked):
    """Keep this frame's own GLR measurement as the last tooth disappears.

    Transfer support by at most one exposure. Never propagate the neighboring
    position or confidence through an unsupported interval.
    """
    continuity = linked * smooth((5.0 - np.abs(np.diff(height))) / 2.5)
    neighbor = np.zeros_like(confidence)
    neighbor[1:] = continuity * confidence[:-1]
    neighbor[:-1] = np.maximum(neighbor[:-1], continuity * confidence[1:])
    return np.maximum(confidence, neighbor * smooth((separation - 1.5) / 2.0))


def measure(cap, footage):
    """Return a private record with the original and replacement upper y samples."""
    seq = cap.sequence
    clips, _, hashes = inventory(Path(footage), cap)
    n = seq.dyn_size
    ids = np.flatnonzero(~seq.check[:n])
    lip = seq.observed["lip_xy"]
    valid = seq.glr["dyn_ok"]
    if valid.shape != (n,) or lip.shape != (seq.size, 2, 25, 2):
        raise ValueError("Expected GNM dynamic detections and 25-point wet margins")
    if not np.isfinite(lip[ids]).all() or np.any(np.diff(lip[ids, 0, :, 0]) <= 0):
        raise ValueError("Invalid upper lip coordinates")
    indices = lip_samples(seq.pts)
    if min(map(len, indices)) < 5:
        raise ValueError("Insufficient GNM wet-lip landmarks")
    eligible = ids[valid[ids].astype(bool) & ~seq.observed["lip_closed"][ids].astype(bool)]
    correction = np.zeros((n, 25), dtype="f")
    confidence, separation, height = np.zeros((3, n), dtype="f")
    active = np.zeros(n, dtype=bool)
    for i, rgb in decode(seq, eligible, clips, source_ids=hashes):
        result = _measure(rgb, seq.xy[i], seq.sigma[i], indices, lip[i])
        if result is None:
            continue
        correction[i], confidence[i], separation[i], height[i] = result
        active[i] = True
    take = seq.meas[0]["take"]
    frame = seq.meas[0]["frame"]
    linked = active[1:] & active[:-1] & (np.diff(take) == 0) & (np.diff(frame) == 1)
    weight = _release(confidence, separation, height, linked)
    delta = correction * weight[:, None]
    rows = np.flatnonzero(np.max(np.abs(delta), axis=1) > 0.01)
    if not np.isin(rows, eligible).all():
        raise ValueError("Ineligible upper lip measurement")
    prior = lip[rows, 0, :, 1]
    return {
        "rows": rows,
        "frame": frame[rows],
        "take": take[rows],
        "previous": prior,
        "upper": prior + delta[rows],
        "direct": confidence[rows],
        "weight": weight[rows],
        "source_sha256": np.asarray(hashes),
    }


def prepare(cap, footage, out):
    """Replace the current registration's in-memory targets, keeping the capture intact."""
    audit = measure(cap, footage)
    rows = audit["rows"]
    targets = cap.sequence.observed
    lips = targets["lip_xy"].copy()
    gaps = targets["lip_gap"].copy()
    lips[rows, 0, :, 1] = audit["upper"]
    gaps[rows] = np.median(lips[rows, 1, 8:-8, 1] - lips[rows, 0, 8:-8, 1], axis=1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "upper-rim.npz").open("xb") as record:
        np.savez(record, **audit)
    targets.update(lip_xy=lips, lip_gap=gaps)
    print("Updated moving upper lip targets on", len(rows), "training frames", flush=True)

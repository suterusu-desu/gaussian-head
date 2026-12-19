# SPDX-License-Identifier: MIT
"""Robust exposure and two-placement optical agreement on measured crown sections."""

import warnings

import numpy as np

from .common import array_hash


def median(x, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def ramp(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def train_only(book, d):
    keep = d["train"]
    yaw = d["yaw"]
    if (
        keep.dtype != np.bool_
        or keep.ndim != 1
        or not keep.any()
        or yaw.shape != keep.shape
        or np.any(keep & (d["angle"] | d["repeat"]))
        or np.any(keep & (np.abs(yaw) > 55.0))
    ):
        raise ValueError("Invalid admission")
    if (
        str(d["seal"]) != str(book["seal"])
        or d["scale"].shape != (len(yaw), len(book["index"]), 3)
        or d["rigid"].shape != d["scale"].shape
    ):
        raise ValueError("Incompatible addresses")
    if d["opening"].shape != (3,) or not np.isfinite(d["opening"]).all() or np.any(d["opening"] <= 0.0):
        raise ValueError("Missing physical opening")
    return {k: d[k][keep] for k in ("rigid", "scale", "rigid_clean", "scale_clean", "yaw")}


def each(d):
    i = d["train"]
    if np.any(i[180:]) or (i & d["angle"]).any():
        raise ValueError("Angular or temporal views reserved")
    angle = d["yaw"][i]
    sector = np.round(angle / 8.0).astype(int)
    view = d["rigid_clean"][i] & d["scale_clean"][i]
    # Require credible correspondence across dental placements even for
    # clear interior samples. A newly occluded surface is not evidence.
    shift = np.abs(d["rigid"][i].astype(float) - d["scale"][i]).mean(2)
    good = view & (shift < 20.0)
    rgb = d["scale"][i].astype(float)
    keys = np.unique(sector)
    colors = []
    for b in keys:
        k = sector == b
        colors.append(median(np.where(good[k, :, None], rgb[k], np.nan), 0))
    return {"sector": keys, "rgb": np.stack(colors), "view": good, "yaw": angle}


def matched(pair):
    first, second = [each(sensor) for sensor in pair]
    keys, i, j = np.intersect1d(first["sector"], second["sector"], return_indices=True)
    a, b = first["rgb"][i], second["rgb"][j]
    ok = np.isfinite(a[:, :, 0]) & np.isfinite(b[:, :, 0])
    x = np.where(ok[:, :, None], a, np.nan)
    y = np.where(ok[:, :, None], b, np.nan)
    return x, y, keys


def entrance(pair, tag):
    a, b, angle = matched(pair)
    factors = []
    for j, t in enumerate(angle):
        bias = []
        for tissue in (4, 1, 6):
            use = (tag == tissue) & np.isfinite(a[j, :, 0]) & np.isfinite(b[j, :, 0])
            if use.sum() < 20:
                continue
            bias.append(np.median(np.log((a[j, use] + 8.0) / (b[j, use] + 8.0)), 0))
        if len(bias) < 2:
            raise ValueError("Too few entrance controls")
        factors.append(np.median(bias, 0))
    if len(factors) < 3:
        raise ValueError("No common entrance reference")
    correction = np.exp(np.array(factors)).clip(0.84, 1.16)
    print("entrance gains", np.c_[angle * 8.0, correction].round(3), flush=True)
    return angle * 8.0, correction


def correct(model, d):
    bins, gain = model
    return np.stack([np.interp(d["yaw"], bins, x) for x in gain.T], axis=1)


def aperture(d, depth):
    # Half-width, half-height and distance to a rectangular aperture.
    h, _j, w = d["opening"]
    z = depth + 0.09
    return 4.0 * np.arctan2(0.25 * h * w, z * np.sqrt(z**2 + 0.25 * (h * h + w * w)))


def observe(book, d, gain, reference):
    a = train_only(book, d)
    yaw = a["yaw"]
    visibility = a["rigid_clean"] & a["scale_clean"]
    error = np.abs(a["scale"].astype("f") - a["rigid"]).mean(2)
    suitable = visibility & (error <= 20.0)
    # Exposure compensation only uses entrance controls. For geometry, compare
    # the solid angle at one common aperture in display-encoded units.
    irr = (aperture(reference, book["depth"]) / aperture(d, book["depth"])) ** (1.0 / 2.2)
    chroma = correct(gain, a) if gain is not None else np.ones((len(yaw), 3))
    rgb = (a["scale"].astype("f") * irr[None, :, None] * chroma[:, None, :]).clip(0, 255)
    sector = np.round(yaw / 8.0).astype(int)
    samples = {}
    for k in np.unique(sector):
        mask = sector == k
        good = suitable[mask]
        samples[int(k)] = median(np.where(good[:, :, None], rgb[mask], np.nan), 0)
    bins = np.stack(list(samples.values()))
    total = np.isfinite(bins[:, :, 0]).sum(0)
    spread = np.where(suitable, yaw[:, None], -360.0).max(0) - np.where(suitable, yaw[:, None], 360.0).min(0)
    mad = median(np.abs(bins - median(bins, 0)[None]), 0).mean(1)
    valid = (total >= 3) & (spread >= 15.0) & (mad < 24.0)
    return samples, valid, median(bins, 0), mad


def fit(book, pair, model):
    a, b = pair
    ref = {"opening": np.maximum(a["opening"], b["opening"])}
    first, ok1, _center1, _err1 = observe(book, a, None, ref)
    second, ok2, _center2, _err2 = observe(book, b, model, ref)
    # The same azimuth sector from two sensors gets one vote, both must be
    # credible on their own before a second one can replace a local reading.
    votes = []
    differences = []
    for k in sorted(set(first) | set(second)):
        cols = []
        if k in first:
            cols.append(np.where(ok1[:, None], first[k], np.nan))
        if k in second:
            cols.append(np.where(ok2[:, None], second[k], np.nan))
        if k in first and k in second:
            differences.append(np.abs(first[k] - second[k]).mean(1))
        votes.append(median(np.stack(cols), 0))
    votes = np.stack(votes)
    shift = median(np.stack(differences), 0)
    color = median(votes, 0)
    mad = median(abs(votes - color[None]), 0).mean(1)
    count = np.isfinite(votes[:, :, 0]).sum(0)
    comparable = np.isfinite(shift)
    inconsistent = comparable & (shift > 30.0)
    valid = (ok1 | ok2) & (count >= 3) & (mad <= 24.0) & ~inconsistent
    i = np.flatnonzero(valid)
    if len(i) < 16:
        raise ValueError("Too little repeatable material")
    conf = 1.0 / np.sqrt(1.0 + (mad[i] / 18.0) ** 2 + (np.nan_to_num(shift[i], nan=10.0) / 30.0) ** 2)
    conf *= 0.8 + 0.2 * ramp((count[i] - 3.0) / 2.0)
    digest = array_hash(a["signature"], b["signature"], *model, book["index"][i], color[i], conf)
    if not np.any(ok1 & ok2 & comparable):
        raise ValueError("No common dual-camera material")
    print(
        "crown",
        "single coverage",
        int(ok1.sum()),
        int(ok2.sum()),
        "both",
        int((ok1 & ok2).sum()),
        "overlap rejection",
        int(((ok1 | ok2) & inconsistent).sum()),
        "final",
        len(i),
        "joint delta",
        np.percentile(shift[ok1 & ok2 & comparable], [10, 50, 90]).round(2),
        flush=True,
    )
    return {
        "seal": book["seal"],
        "index": book["index"][i],
        "strength": conf.astype("f"),
        "opening": ref["opening"],
        "target": (color[i] / 255.0).astype("f"),
        "evidence": digest,
    }

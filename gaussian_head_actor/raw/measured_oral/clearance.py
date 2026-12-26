# SPDX-License-Identifier: MIT
"""Disambiguate the upper edge of a near-contact scan with open training views."""

import numpy as np
from scipy import ndimage

from gaussian_head_actor.volumetric.oral_field.sources import smooth
from gaussian_head_actor.volumetric.train.capture import RegisteredCapture

from . import exposure, prepare


def measure(frame, chart, origin, height, depth):
    step = 0.125
    shift = np.arange(-5.5, 4.501, step, dtype="f")
    pts = np.broadcast_to(chart["xyz"][0], (len(shift), len(chart["x"]), 3)).copy()
    pts[:, :, 1] = chart["margin"][None, :] + shift[:, None]
    pts += depth * chart["normal"][None]
    pts[:, :, 1] += height
    rgb, look = exposure.sample(frame, pts, origin, False)
    p = exposure.enamel(rgb)
    g = rgb[..., 1]
    slope = -ndimage.gaussian_filter(g, (0.19 / step, 0.87), order=(1, 0)) / step
    inds = np.arange(len(shift))

    def offset(v, i):
        return v[np.clip(inds + i, 0, len(shift) - 1)]

    inside = np.stack([offset(p, -k) for k in (3, 6, 10, 14)]).mean(0)
    below = np.stack([offset(p, k) for k in (3, 5, 8, 10)]).mean(0)
    dark = np.stack([offset(g, k) for k in (3, 5, 8, 10)]).mean(0)
    facing = chart["normal"] @ look
    cost = np.clip(slope, 0.0, 2.0) * inside * (1.0 - below) * smooth((0.53 - dark) / 0.38)
    cost *= np.exp(-0.5 * (shift[:, None] / 3.4) ** 2)
    idx = np.argmax(cost, axis=0)
    idx = np.clip(idx, 1, len(shift) - 2)
    col = np.arange(len(idx))
    gain = smooth((facing - 0.22) / 0.5)
    visible = smooth((np.max(chart["uniform"], axis=0) - 0.5) / 0.32) * gain
    valid = (idx >= 2) & (idx <= len(shift) - 3)
    score = cost[idx, col] * visible * valid
    return shift[idx], score, look


def consensus(x, weight, y, group, look):
    # Subtract common registration error per view using the incisors.
    # Evidence is pooled per take so a hold cannot outvote a passing jaw.
    central = abs(x) < 7.0
    precise = weight > 0.11
    visible = precise[:, central]
    valid = visible.sum(1) >= 10
    med = np.ma.median(np.ma.array(y[:, central], mask=~visible), axis=1).filled(np.nan)
    err = y - med[:, None]
    out = []
    support = []
    angles = []
    for k in np.unique(group[valid]):
        rows = valid & (group == k)
        angles.append(np.median(np.arctan2(look[rows, 0], look[rows, 2])))
        obs = np.ma.array(err[rows], mask=~precise[rows])
        count = precise[rows].sum(0)
        evidence = np.ma.median(obs, axis=0).filled(np.nan)
        spread = np.ma.median(abs(obs - evidence), axis=0).filled(np.inf)
        reliable = (count >= 2) & (spread < 0.85)
        out.append(np.where(reliable, evidence, np.nan))
        support.append(np.where(reliable, count, 0))
    if len(out) < 2:
        return np.zeros_like(x)
    values = np.stack(out)
    count = np.stack(support)
    viewing = np.ma.array(np.broadcast_to(np.asarray(angles)[:, None], count.shape), mask=count < 2)
    aperture = np.ma.ptp(viewing, axis=0).filled(0.0)
    reliable = ((count >= 2).sum(0) >= 2) & (count.sum(0) >= 9) & (aperture > 0.14)
    weights = np.zeros_like(x)
    target = np.zeros_like(x)
    if not reliable.any():
        return target
    lo, hi = np.nanpercentile(values[:, reliable], [25, 75], axis=0)
    trim = np.clip(-hi, 0.0, 3.5)
    # With two takes an interpolated quartile can still move the edge if
    # only one reports an intrusion. Require separate affirmative evidence.
    agreement = (values[:, reliable] < -0.2).sum(0) >= 2
    target[reliable] = agreement * trim * smooth((trim - 0.3) / 0.55)
    weights[reliable] = smooth((1.3 - hi + lo) / 0.5)
    step = float(x[1] - x[0])
    sigma = 0.255 / step
    average = ndimage.gaussian_filter1d(weights * target, sigma) / np.maximum(
        0.64, ndimage.gaussian_filter1d(weights, sigma)
    )
    correction = -np.maximum(average, 0.0)
    return correction


def primary(chart, correction):
    y, p, r = (chart[k] for k in ("y", "uniform", "margin"))
    step = float(y[1] - y[0])
    # A second island beneath an observed dark interval can be lower
    # enamel. Only retire it near a discrepancy confirmed by open views.
    broad = ndimage.uniform_filter1d(p, max(3, round(1.10 / step)), axis=0)
    before = np.maximum.accumulate(broad, axis=0)
    after = np.maximum.accumulate(broad[::-1], axis=0)[::-1]
    possible = (
        (before > 0.55)
        & (p < 0.23)
        & (after > 0.40)
        & (y[:, None] < r[None] + 0.15)
        & (y[:, None] > r[None] - 5.0)
    )
    # Require a contiguous dark interval instead of summing isolated dips.
    separation = ndimage.minimum_filter1d(
        possible, size=max(2, int(np.ceil(0.40 / step))), axis=0, mode="constant"
    ).any(0)
    witnesses = ndimage.maximum_filter1d(-correction, 7)
    split = separation & (witnesses > 0.45)
    end = y[np.argmax(possible, axis=0)] - 0.05
    residual = np.where(split, np.maximum(0, r + correction - end), 0.0)
    residual = ndimage.gaussian_filter1d(ndimage.maximum_filter1d(residual, 3), 0.22 / step)
    return correction - residual


def refine(args, layout, chart, table, height, depth):
    """Retain the stereo edge wherever independent measurements are insufficient."""
    open_rows = (
        (table["kind"] == 0) & (table["inc"] > 3.5) & (table["gap"] > 11.0) & (table["top"] < -1.5)
    )
    ids = table["row"][open_rows].astype(np.int64)
    shift = np.zeros_like(chart["x"])
    if len(ids):
        cap = RegisteredCapture.from_json(args.capture)
        survey = prepare.Survey(cap, args.footage, layout)
        samples = []
        for frame in survey.samples(ids):
            delta, weight, look = measure(frame, chart, layout["inc0"], height, depth)
            samples.append((frame["row"], frame["group"], delta, weight, look))
        if len(samples) != len(ids):
            raise ValueError("Missing independent arch observations")
        rows, group, y, w, direction = (np.asarray(v) for v in zip(*samples, strict=True))
        if not np.array_equal(np.sort(rows), np.sort(ids)):
            raise ValueError("Incomplete independent arch observations")
        shift = primary(chart, consensus(chart["x"], w, y, group, direction))
    np.savez_compressed(args.output / "clearance.npz", rows=ids, x=chart["x"], shift=shift)
    print(
        "Open upper margin", len(ids), "views", int((shift < -0.3).sum()), "supported columns", flush=True
    )
    return dict(chart, margin=chart["margin"] + shift)

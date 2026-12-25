"""Reshape a registered facial groom using native photographic line support.

The input is a bound neutral archive from fibers on the same mesh indexing.
Capture units are millimetres. Growth signs, shaft radii and curvature remain
authoring priors. All strands pass through the full posed clearance pipeline.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._support.strand_bridge import frame
from .fibers import run, spaced, trace_view
from .projection import Rays, project, ramp, sample
from .rig import Registration
from .surface import unit


def read_control(path, vertices, tri):
    """Re-seat existing roots on the current L2 hosts without changing indexing."""
    with np.load(path, allow_pickle=False) as a:
        data = {
            k: a[k]
            for k in (
                "group",
                "host",
                "bary",
                "colors",
                "source",
                "support",
                "ridge_extent_mm",
            )
        }
        count = len(data["group"])
        if not np.array_equal(a["offsets"], np.arange(count + 1) * 7):
            raise ValueError("Expected seven points per control fiber")
        p = a["points"].reshape(count, 7, 3).astype(float)
        data["radii"] = a["radii"].reshape(count, 7).astype(float)
    if (
        count == 0
        or data["host"].dtype.kind not in "iu"
        or data["host"].shape != (count,)
        or data["bary"].shape != (count, 3)
        or data["colors"].shape != (count, 3)
        or any(
            a.shape[0] != count or not np.isfinite(a).all()
            for key, a in data.items()
            if key != "group"
        )
        or (data["radii"] <= 0).any()
        or data["host"].min() < 0
        or data["host"].max() >= len(tri)
        or not np.allclose(data["bary"].sum(1), 1)
        or np.min(data["bary"]) < -1e-5
    ):
        raise ValueError("Invalid control attachments")
    roots = np.einsum("ij,ijk->ik", data["bary"], vertices[tri[data["host"]]])
    if (
        not np.isfinite(p).all()
        or np.max(np.linalg.norm(roots - p[:, 0], axis=1)) > 1.0
    ):
        raise ValueError("Control is not registered on this surface")
    data["points"] = roots[:, None] + (p - p[:, :1])
    return data


def arc_length(arc):
    return np.linalg.norm(np.diff(arc, axis=1), axis=2).sum(1)


def normalized(arc, length):
    old = arc_length(arc)
    if (old < 1e-8).any() or (length <= 0).any():
        raise ValueError("Degenerate fiber")
    return arc * (length / old)[:, None, None]


def tangent(guide, normal):
    return unit(guide - (guide * normal).sum(1, keepdims=True) * normal)


def front_samples(s, reg, image, rays, region, budget, rng):
    """Probe the visible skin with area-weighted samples in one small region."""
    tri = s.tri
    pool = np.flatnonzero(region[tri].all(1))
    a, b, c = s.vertices[tri[pool]].transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    host = rng.choice(pool, budget, p=areas / areas.sum())
    bary = rng.dirichlet(np.ones(3), size=budget)
    faces = s.vertices[tri[host]]
    p = np.einsum("ij,ijk->ik", bary, faces)
    axes = frame(faces)
    idx, conf, color, d, c, ridge, extent = trace_view(reg, image, p, axes, rays)
    return p[idx], host[idx], bary[idx], axes[idx, 2], conf, color, d, c, ridge, extent


def pack(kind, p, host, bary, arc, radius, taper, colors, score, extent):
    return {
        "group": np.full(len(p), kind),
        "host": host,
        "bary": bary,
        "points": p[:, None] + arc,
        "radii": radius[:, None] * taper,
        "colors": colors,
        "support": score,
        "ridge_extent_mm": extent,
        "source": np.zeros(len(p), dtype=int),
    }


def brow_axis(x, y, score):
    """Smooth center per side, estimated independently from observed dark shafts."""
    centers = np.arange(10, 48, 2)
    w = np.exp(-0.5 * ((x[:, None] - centers) / 2.6) ** 2) * score[:, None]
    support = w.sum(0) > 1e-6
    if np.count_nonzero(support) < 4:
        raise ValueError("Insufficient connected brow evidence")
    w = w[:, support]
    return np.interp(x, centers[support], (w * y[:, None]).sum(0) / w.sum(0))


def brows(samples, center, rng):
    p, h, b, n, conf, rgb, d, coherence, ridge, extent = samples
    x = p[:, 0] - center
    side = np.sign(x)
    dx = abs(x)
    y = p[:, 1]
    level = rgb.mean(1)
    # Local achromatic darkness suppresses the warm medial orbital trough.
    dark = ramp((110 - level) / 78) * ramp(
        (61 - (rgb[:, 0].astype(float) - rgb[:, 2])) / 39
    )
    ridge = ridge * ramp((194 - level) / 80)
    band = ramp((-y - 5.0) / 2.5) * ramp((y + 18) / 3)
    middle = np.zeros(len(y))
    for sign in [-1, 1]:
        k = side == sign
        middle[k] = brow_axis(
            dx[k], y[k], (conf * band * (0.8 * dark**2 + 0.2 * ridge))[k]
        )
    # Reject fringe crossing the outer third. Direct ridge samples from
    # scalp hair otherwise pull the tail upward over the temple.
    middle = np.maximum(middle, -11.8 + 1.8 * ramp((dx - 34) / 11))
    rel = y - middle
    head = ramp((16 - dx) / 9)
    tail = ramp((dx - 34) / 12)
    # Stray roots near the nose need strong continuous light/dark ridges.
    # The limits open up gradually on either side of the measured arch.
    strength = conf * np.maximum(ridge, dark * (0.22 + 0.65 * coherence))
    envelope = (
        ramp((dx - 5) / 5)
        * ramp((46 - dx) / 6)
        * np.exp(-0.5 * ((rel - 0.45 * head) / (2.62 + 0.3 * head - 0.48 * tail)) ** 2)
    )
    probability = strength * envelope
    # Soft transitions allow shorter, finer, more upstanding medial hairs.
    eligible = np.flatnonzero((probability > 0.047) & (abs(rel) < 6.9))
    priority = probability[eligible] ** 0.7 * rng.uniform(0.35, 1.5, len(eligible))
    gap = 0.62 - 0.125 * dark[eligible] + 0.22 * tail[eligible] - 0.075 * head[eligible]
    valid = spaced(p[eligible], priority, gap)
    selected = eligible[valid & (priority > rng.uniform(0.09, 0.47, len(priority)))]
    # Require nearby evidence so isolated shadow marks cannot grow a shaft.
    count = cKDTree(p[selected]).query_ball_point(p[selected], 1.65, return_length=True)
    selected = selected[count >= 4]
    (
        p,
        h,
        b,
        n,
        d,
        coherence,
        side,
        dx,
        head,
        tail,
        rel,
        dark,
        strength,
        extent,
        rgb,
    ) = (
        a[selected]
        for a in (
            p,
            h,
            b,
            n,
            d,
            coherence,
            side,
            dx,
            head,
            tail,
            rel,
            dark,
            strength,
            extent,
            rgb,
        )
    )
    if not (side < 0).any() or not (side > 0).any():
        raise ValueError("Missing connected brow support")
    # Pull lower-root hairs up and upper-root hairs down. The temporal bank
    # sweeps outward, with a gradual reduction of elevation in the head.
    rise = -0.2 - 0.93 * head + 0.58 * tail - 0.145 * rel
    guide = tangent(
        np.column_stack((side * (1 - 0.45 * head), rise, np.zeros(len(p)))), n
    )
    d *= np.where((d * guide).sum(1) < 0, -1, 1)[:, None]
    agreement = np.sum(d * guide, axis=1)
    mix = (0.66 * coherence * ramp((agreement - 0.15) / 0.62) * (1 - 0.5 * tail))[
        :, None
    ]
    flow = unit((1 - mix) * guide + mix * d)
    normal_to_flow = np.cross(n, flow)
    t = np.linspace(0, 1, 7)[None, :, None]
    # Curvature flattens the inner fan toward the temple near the tips.
    bend = side * (-0.30 * head - 0.13 * rel / 3) + rng.normal(0, 0.12, len(p))
    lift = rng.uniform(0.32, 0.49, len(p))
    arc = (
        flow[:, None] * t
        + normal_to_flow[:, None] * bend[:, None, None] * (t * t - 0.23 * t)
        + n[:, None] * lift[:, None, None] * (t - 0.475 * t * t)
    )
    edge = np.maximum(0.8 * head + 0.45 * tail, ramp((abs(rel) - 2.7) / 3.1))
    length = rng.uniform(4.4, 8.6, len(p)) * (1 - 0.28 * head - 0.10 * tail)
    radius = (
        (0.047 + 0.005 * dark) * rng.uniform(0.76, 1.16, len(p)) * (1 - 0.31 * edge)
    )
    tint = np.clip(
        rgb.astype(float) / np.maximum(rgb.mean(1, keepdims=True), 1), 0.7, 1.4
    )
    colors = (0.003 + 0.002 * (1 - dark) + 0.002 * edge)[:, None] * (0.6 + 0.4 * tint)
    colors *= rng.lognormal(0, 0.24, (len(p), 1))
    return pack(
        "brow",
        p,
        h,
        b,
        normalized(arc, length),
        radius,
        1 - 0.92 * t[..., 0] ** 1.3,
        colors,
        strength,
        extent,
    )


def spot_contrast(image, pix, rgb):
    # Measure two-sided darkness around clipped shafts too short to be
    # coherent ridges. A broad crease alone has a weak opposite side.
    around = np.stack(
        [
            sample(image, pix + delta).mean(1)
            for delta in [
                (3, 0),
                (-3, 0),
                (0, 3),
                (0, -3),
                (2, 2),
                (-2, -2),
                (2, -2),
                (-2, 2),
            ]
        ]
    )
    return np.percentile(around, 30, axis=0) - rgb.mean(1)


def whiskers(samples, center, mouth_y, reg, image, rng):
    p, h, b, n, conf, rgb, d, coherence, ridge, extent = samples
    dx = abs(p[:, 0] - center)
    dy = p[:, 1] - mouth_y
    pix = (
        sample(reg["xy"], project(p, reg["W"], reg["K"])[0])
        * len(image)
        / len(reg["xy"])
    )
    contrast = spot_contrast(image, pix, rgb)
    spot = ramp((contrast - 1.1) / 10)
    # The philtrum stays open. The moustache tapers near the cheek.
    profile = (
        ramp((dx - 0.7) / 7)
        * ramp((34 - dx) / 10)
        * ramp((-dy - 1.0) / 5)
        * ramp((dy + 22) / 6)
    )
    support = conf * np.maximum(0.96 * spot, ridge) * ramp((rgb.mean(1) - 44) / 54)
    score = support * profile
    use = np.flatnonzero(score > 0.025)
    priority = score[use] ** 0.68 * rng.uniform(0.4, 1.35, len(use))
    selected = use[
        spaced(p[use], priority, 0.47) & (priority > rng.uniform(0.06, 0.29, len(use)))
    ]
    if not len(selected):
        raise ValueError("Missing upper lip support")
    p, h, b, n, d, coherence, extent, spot, support, profile = (
        a[selected] for a in (p, h, b, n, d, coherence, extent, spot, support, profile)
    )
    guide = tangent(
        np.column_stack(
            (
                np.sign(p[:, 0] - center) * -0.18 + rng.normal(0, 0.37, len(p)),
                np.ones(len(p)),
                np.zeros(len(p)),
            )
        ),
        n,
    )
    d *= np.where((guide * d).sum(1) < 0, -1, 1)[:, None]
    mix = 0.79 * coherence[:, None]
    flow = unit((1 - mix) * guide + mix * d)
    t = np.linspace(0, 1, 7)[None, :, None]
    arc = flow[:, None] * t + n[:, None] * rng.uniform(0.69, 1.32, (len(p), 1, 1)) * (
        t - 0.15 * t * t
    )
    length = np.clip(0.21 + 0.51 * extent + 0.08 * (1 - spot), 0.245, 0.70)
    radius = rng.uniform(0.041, 0.056, len(p)) * (0.76 + 0.24 * profile)
    colors = rng.uniform(0.010, 0.023, (len(p), 1)) * np.array([[1.12, 0.97, 0.91]])
    # Clipped stubble ends are blunt unlike brow and eyelash tips.
    return pack(
        "stubble",
        p,
        h,
        b,
        normalized(arc, length),
        radius,
        1 - 0.35 * t[..., 0] ** 1.5,
        colors,
        support,
        extent,
    )


def fan_lashes(data, center, rng):
    """Vary sweep and curl in neighboring groups, preserving real rim anchors."""
    points = data["points"]
    t = np.linspace(0, 1, 7)[None, :]
    for side in (-1, 1):
        x = (points[:, 0, 0] - center) * side
        for row in ("upper", "lower"):
            k = (data["group"] == row) & (x > 0)
            if k.sum() < 2 or np.ptp(x[k]) < 1e-6:
                raise ValueError("Missing lash bank")
            u = (x[k] - x[k].min()) / np.ptp(x[k])
            upper = row == "upper"
            arc = points[k] - points[k, :1]
            length = arc_length(arc)
            flick = np.interp(u, np.linspace(0, 1, 26), rng.normal(0, 0.085, 26))
            curl = np.interp(u, np.linspace(0, 1, 19), rng.normal(0, 0.06, 19))
            # Mildly correlated direction, with longer temporal tips.
            arc[:, :, 0] += (
                side
                * length[:, None]
                * (
                    (flick + 0.08 * u)[:, None] * t
                    + rng.normal(0.025, 0.08 if upper else 0.12, (len(u), 1)) * t * t
                )
            )
            arc[:, :, 1] += length[:, None] * (
                (curl[:, None] + (0.08 if upper else -0.08)) * t
                + (-0.08 if upper else 0.10) * t * t
            )
            stretch = rng.uniform(0.87, 1.21, len(u)) * (
                1 + 0.23 * ramp((u - 0.5) / 0.5)
            )
            points[k] = points[k, :1] + normalized(arc, length * stretch)
            radius = data["radii"][k, :1] * (1.15 if upper else 1.26)
            data["radii"][k] = radius * (1 - 0.91 * t**1.45)
            data["colors"][k] *= rng.uniform(0.63, 1.19, (len(u), 1))


def feather(data, vertices, tri, center, mouth_y, rng, reg, image):
    """Soften the exposed arch and the transition to sparse cheek stubble.

    Work on the finished cohort so seeded lash shapes and follicle positions
    do not change. Reduce the diameter of exposed brow roots before bending
    shafts in the tangent plane. Keep clipped central whiskers blunt.
    """
    brow = data["group"] == "brow"
    p = data["points"][brow]
    x, y, _ = p[:, 0].T
    normal = frame(vertices[tri[data["host"][brow]]])[:, 2]
    arc = p - p[:, :1]
    length = arc_length(arc)
    across = unit(np.cross(normal, arc[:, -1]))
    t = np.linspace(0, 1, 7)[None, :]
    # The exposed upper shafts are finer at emergence and more translucent.
    # Taper the sparse temporal tail without truncating its contour.
    dx = abs(x - center)
    top = ramp((-y - 12.75) / 2.85)
    tail = ramp((dx - 34.0) / 10.0)
    edge = np.maximum(top, 0.76 * tail)
    swing = rng.normal(0, 0.07 + 0.18 * edge)
    curve = rng.normal(0, 0.24 + 0.25 * edge)
    arc += (
        across[:, None, :]
        * length[:, None, None]
        * (swing[:, None] * t + curve[:, None] * t * (1 - t))[..., None]
    )
    p = p[:, :1] + normalized(
        arc, length * (1 + edge * rng.uniform(-0.24, 0.09, len(p)))
    )
    data["points"][brow] = p
    width = 1 - edge[:, None] * (0.21 + 0.32 * (1 - t) ** 3 + 0.18 * t)
    data["radii"][brow] *= width * rng.uniform(0.9, 1.1, (len(p), 1))
    data["colors"][brow] *= (1 + edge * rng.uniform(0.6, 1.8, len(p)))[:, None]
    p = data["points"][:, 0]
    dx = abs(p[:, 0] - center)
    dy = p[:, 1] - mouth_y
    beard = (data["group"] == "stubble") & (dy < 0) & (dx < 34)
    # Interpolate between the shaved border and the denser pigmented area.
    # Favor observed spot contrast over a uniform synthetic beard outline.
    observed = ramp((data["support"][beard] - 0.07) / 0.58)
    strength = observed * ramp((32 - dx[beard]) / 13) * ramp((dy[beard] + 22) / 8)
    strength *= ramp((dx[beard] - 1.0) / 6)
    # Bright skin has more absolute luminance contrast. Balance support
    # using relative contrast against the local low-frequency photograph.
    pixels = (
        sample(reg["xy"], project(p[beard], reg["W"], reg["K"])[0])
        * len(image)
        / len(reg["xy"])
    )
    light = np.mean(
        [
            sample(image, pixels + offset).mean(1)
            for offset in ((-8, 0), (8, 0), (0, -8), (0, 8))
        ],
        axis=0,
    )
    brightness = ramp((light - 113.0) / 74.0)
    scale = (0.51 + 0.71 * strength) * rng.uniform(0.82, 1.12, len(strength))
    scale *= 1.12 - 0.205 * brightness
    data["radii"][beard] *= scale[:, None]
    data["colors"][beard] *= (1.75 - 0.99 * strength)[:, None]
    p = data["points"][beard]
    extent = rng.uniform(0.82, 1.14, len(p)) * (0.85 + 0.2 * strength)
    data["points"][beard] = p[:, :1] + (p - p[:, :1]) * extent[:, None, None]
    # Vary small neighborhoods together. Let brighter low-confidence
    # patches drop more of their marginal roots while retaining strong ones.
    seeds = rng.choice(len(p), max(len(p) // 24, 1), replace=False)
    gap = np.exp(-0.5 * (cKDTree(p[seeds, 0]).query(p[:, 0])[0] / 1.4) ** 2)
    reject = rng.random(len(p)) < (0.016 + 0.25 * gap) * (0.38 + brightness) * (
        1 - 0.6 * strength
    )
    keep = np.ones(len(beard), bool)
    keep[beard] = ~reject
    return {k: a[keep] for k, a in data.items()}


def trim_chin(data, center, mouth_y, span, reg, image, rays):
    """Use registered local contrast to space weak growth under the lip.

    Preserve out-of-view follicles and strongly supported spots. Work after
    all random authoring so the cut cannot perturb the adjacent lash banks.
    """
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Invalid neutral mouth width")
    p = data["points"][:, 0]
    dx = abs(p[:, 0] - center) / span
    dy = (p[:, 1] - mouth_y) / span
    zone = (
        ramp((0.88 - dy) / 0.21) * ramp((0.56 - dx) / 0.21) * ramp((dy - 0.08) / 0.21)
    )
    ids = np.flatnonzero((data["group"] == "stubble") & (zone > 0))
    if not len(ids):
        return data
    xy, z, toward = project(p[ids], reg["W"], reg["K"])
    confidence = sample(reg["confidence"], xy)
    pix = sample(reg["xy"], xy) * len(image) / len(reg["xy"])
    valid = (z > 0) & (confidence > 0.4)
    valid &= ((pix > 4) & (pix < np.asarray(image.shape[1::-1]) - 4)).all(1)
    if not valid.any():
        return data
    valid[valid] = rays.exposed(p[ids[valid]], toward[valid])
    if not valid.any():
        return data
    ids, pix = ids[valid], pix[valid]
    contrast = spot_contrast(image, pix, sample(image, pix))
    strength = 0.70 * ramp((contrast - 1) / 9) + 0.30 * ramp(
        (data["support"][ids] - 0.1) / 0.5
    )
    fade = zone[ids] * ramp((confidence[valid] - 0.4) / 0.4)
    gap = (0.32 + 0.50 * (1 - 0.70 * strength)) * fade
    keep = np.ones(len(p), bool)
    keep[ids] = spaced(p[ids], strength, gap) | (strength >= 0.70)
    width = 1 - 0.35 * fade * (1 - ramp(strength / 0.70))
    data["radii"][ids] *= width[:, None]
    return {k: a[keep] for k, a in data.items()}


def fine_shafts(data):
    """Short clipped stubble and fine upper lashes, before posed clearance.

    Preserve the wet-line attachments, arch and sparser lower lashes.
    The taper leaves more diameter at the upper lid than at mid-shaft.
    """
    upper = data["group"] == "upper"
    data["radii"][upper] *= [0.80, 0.71, 0.62, 0.60, 0.60, 0.60, 0.60]
    whisker = data["group"] == "stubble"
    contrast = ramp((data["support"][whisker] - 0.12) / 0.68)
    data["radii"][whisker] *= (0.46 + 0.14 * contrast)[:, None]
    points = data["points"][whisker]
    arc = points - points[:, :1]
    length = (0.70 + 0.12 * contrast)[:, None, None]
    data["points"][whisker] = points[:, :1] + arc * length


def finish(
    s, registration, seed, *, control, soften=False, trim_stubble=False, fine=False
):
    base = read_control(control, s.vertices, s.tri)
    rng = np.random.default_rng(seed)
    v = s.vertices
    g = s.group
    lips = v[(g("upper_lip") > 0.5) | (g("lower_lip") > 0.5)]
    center, mouth_y, _ = np.median(lips, axis=0)
    front = json.loads(
        (registration / "registration.json").read_text(encoding="utf-8")
    )["front"]
    im = cv2.imread(front["source"])
    if im is None:
        raise ValueError("Missing registered portrait")
    image = im[:, :, ::-1]
    with np.load(registration / "front.npz", allow_pickle=False) as file:
        reg = dict(file)
    rays = Rays(v, s.tri)
    x, y, z = v.T
    dx = abs(x - center)
    exterior = g("skin_exterior") > 0.9
    arch = exterior & (y > -20) & (y < -4) & (z < -58) & (dx > 4) & (dx < 50)
    moustache = (
        exterior
        & (g("nose_region") < 0.15)
        & (g("upper_lip") < 0.13)
        & (dx < 35)
        & (y > mouth_y - 23)
        & (y < mouth_y - 1)
        & (z < -60)
    )
    brow = brows(front_samples(s, reg, image, rays, arch, 59000, rng), center, rng)
    beard = whiskers(
        front_samples(s, reg, image, rays, moustache, 65000, rng),
        center,
        mouth_y,
        reg,
        image,
        rng,
    )
    fan_lashes(base, center, rng)
    p = base["points"][:, 0]
    whisker = base["group"] == "stubble"
    subnasal = (abs(p[:, 0] - center) < 31) & (p[:, 1] < mouth_y)
    duplicate = cKDTree(beard["points"][:, 0]).query(p)[0] < 0.43
    keep = (base["group"] != "brow") & ~(whisker & (subnasal | duplicate))
    base["radii"][whisker] *= np.linspace(1.07, 1.55, 7)
    base["colors"][whisker] *= 0.79
    data = {k: np.concatenate([base[k][keep], brow[k], beard[k]]) for k in base}
    if soften:
        data = feather(data, v, s.tri, center, mouth_y, rng, reg, image)
    if trim_stubble:
        span = np.ptp(np.quantile(lips[:, 0], [0.02, 0.98]))
        data = trim_chin(data, center, mouth_y, span, reg, image, rays)
    if fine:
        fine_shafts(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("surface", "registration", "control", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=589)
    parser.add_argument("--trim-stubble", action="store_true")
    parser.add_argument("--fine-shafts", action="store_true")
    parser.add_argument(
        "--feather",
        action="store_true",
        help="Soften exposed arch roots and stubble margins",
    )
    parser.add_argument(
        "--subject",
        type=Path,
        help="Fitted subject NPZ with R and t for the additional skull-axis lash constraint",
    )
    parser.add_argument(
        "--all-stations",
        action="store_true",
        help="Constrain roots and all lash stations at each sampled closure",
    )
    args = parser.parse_args()
    cranial = None
    if args.subject:
        with np.load(args.subject, allow_pickle=False) as subject:
            cranial = Registration(subject["R"], subject["t"]).upright_axes[:, 2]
    cv2.setNumThreads(2)
    run(
        args.surface,
        args.registration,
        args.output,
        args.seed,
        make_strands=partial(
            finish,
            control=args.control,
            soften=args.feather,
            trim_stubble=args.trim_stubble,
            fine=args.fine_shafts,
        ),
        cranial=cranial,
        all_stations=args.all_stations,
    )


if __name__ == "__main__":
    main()

"""Registered short facial strands on a two-step Catmull-Clark GNM head.

Capture millimetres, +Y down, anterior -Z. A photo selects each shaft's
support and pigment. Ridge orientation is unsigned. Anatomical growth and
taper are authoring priors, not estimates of hidden follicle geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ._support.strand_bridge import Surface as Nearest
from ._support.strand_bridge import frame, transport
from ._support.strand_bridge import Probe, check
from .projection import Rays, project, ramp, sample
from .rig_contact import cycle, graph
from .surface import Surface, unit


def line_field(gray):
    """Dark line response and local unsigned ridge flow, in native pixels."""
    gray = np.asarray(gray, np.float32)
    close = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    gx = cv2.Sobel(gray, -1, 1, 0)
    gy = cv2.Sobel(gray, -1, 0, 1)

    def smooth(a):
        return cv2.GaussianBlur(a, (0, 0), 1.65)

    xx = smooth(gx * gx - gy * gy)
    xy = smooth(2 * gx * gy)
    energy = smooth(gx * gx + gy * gy)
    return np.dstack((close - gray, -xx, -xy, energy))


def trace_view(reg, rgb, xyz, axes, rays):
    """Pull a native photo direction back through flow and pinhole to the skin."""
    W, K = reg["W"], reg["K"]
    xy, z, toward = project(xyz, W, K)
    weight = sample(reg["confidence"], xy) * ramp(
        ((axes[:, 2] * toward).sum(1) - 0.22) / 0.45
    )
    use = np.flatnonzero((z > 0) & (weight > 0.04))
    use = use[rays.exposed(xyz[use], toward[use])]
    mapped = reg["xy"]
    scale = len(rgb) / len(mapped)

    def target(p):
        return sample(mapped, project(p, W, K)[0]) * scale

    p = xyz[use]
    pixels = target(p)
    # Evaluate the Jacobian of both the pinhole and the registered warp.
    jac = np.stack(
        [
            (target(p + 0.25 * a) - target(p - 0.25 * a)) * 2
            for a in axes[use, :2].transpose(1, 0, 2)
        ],
        -1,
    )
    good = np.linalg.svd(jac, compute_uv=False)[:, 1] > 2
    use, pixels, jac = use[good], pixels[good], jac[good]
    if not len(use):
        raise ValueError("No trusted visible photo samples")
    h, w = rgb.shape[:2]
    x0, y0 = np.maximum(np.floor(pixels.min(0)).astype(int) - 18, 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(0)).astype(int) + 18, (w, h))
    crop = rgb[y0:y1, x0:x1]
    pixels = pixels - (x0, y0)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype("f")
    line = line_field(gray)
    ridge, xx, xy, energy = sample(line, pixels).T
    coherence = np.hypot(xx, xy) / np.maximum(energy, 1.0)
    angle = 0.5 * np.arctan2(xy, xx)
    d = np.column_stack((np.cos(angle), np.sin(angle)))
    # Reject single dark pores and one-sided anatomical step edges.
    end = np.minimum(
        sample(line[..., 0], pixels + 2 * d), sample(line[..., 0], pixels - 2 * d)
    )
    perp = np.column_stack((-d[:, 1], d[:, 0]))
    level = sample(gray, pixels)
    deficit = (
        np.minimum(sample(gray, pixels + 2.5 * perp), sample(gray, pixels - 2.5 * perp))
        - level
    )
    strength = ramp((ridge - 4) / 17) * ramp((end - 1.5) / 9) * ramp((deficit - 2) / 12)
    strength *= ramp((coherence - 0.35) / 0.5)
    # For short whiskers only, measure the continuous dark line in both
    # directions. The inverse 2x2 projection supplies local mm per pixel.
    span = np.ones(len(d))
    for sign in (-1, 1):
        alive = np.ones(len(d), bool)
        for step in range(1, 9):
            at = pixels + sign * step * d
            contrast = np.minimum(
                sample(gray, at + 2.5 * perp), sample(gray, at - 2.5 * perp)
            ) - sample(gray, at)
            alive &= contrast > np.maximum(2.0, 0.4 * deficit)
            alive &= sample(line[..., 0], at) > np.maximum(3.0, 0.45 * ridge)
            span += alive
    tangent = np.linalg.solve(jac, d[..., None])[..., 0]
    extent = span * np.linalg.norm(tangent, axis=1)
    direction = unit(np.einsum("ni,nij->nj", tangent, axes[use, :2]))
    return (
        use,
        weight[use],
        sample(crop, pixels),
        direction,
        coherence,
        strength,
        extent,
    )


def skin_candidates(s, rng):
    """Area samples on exterior brow, subnasal, chin and jaw hosts."""
    tri = s.tri
    v = s.vertices
    g = s.group
    upper = g("upper_lip") > 0.5
    lower = g("lower_lip") > 0.5
    center, mouth_y, _ = np.median(v[upper | lower], axis=0)
    x, y, z = v.T
    dx = abs(x - center)
    dy = y - mouth_y
    brow = (
        g("left_brow_region") + g("right_brow_region") + g("middle_brow_region")
    ) > 0.15
    brow &= (
        (y > -19.5 + 4 * ramp((dx - 32) / 10))
        & (dx > 5)
        & (dx < 48)
        & (y < -4.5 - 0.11 * np.maximum(dx - 32, 0))
        & (z < -64)
    )
    lower_face = (dy > -22) & (dy < 54) & (dx < 69) & (z < -32)
    exclude = np.maximum.reduce(
        [g(k) for k in ("upper_lip", "lower_lip", "nose_region", "ears")]
    )
    lower_face &= (exclude < 0.13) & ((dy > 12) | (dx > 24) | (dy < -6))
    exterior = g("skin_exterior") > 0.9
    selected, bary = [], []
    for zone, budget in [(brow, 42000), (lower_face, 300000)]:
        pool = np.flatnonzero((zone & exterior)[tri].all(1))
        a, b, c = v[tri[pool]].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        selected.append(rng.choice(pool, budget, p=area / area.sum()))
        b = rng.dirichlet(np.ones(3), size=budget)
        bary.append(b)
    host, bar = np.concatenate(selected), np.vstack(bary)
    p = np.einsum("ni,nij->nj", bar, v[tri[host]])
    kind = np.where(p[:, 1] < 0, "brow", "stubble")
    return p, host, bar, kind, center


def lash_candidates(s, rng):
    """Recover the original control loop and rebind onto the actual L2 strip."""
    v, tri = s.vertices, s.tri
    quads = s.quads.reshape(-1, 4, 4, 4)[:, :, 0, 0]
    n = int(quads.max()) + 1
    adj = graph(quads, n)
    lids = s.group("eyelid_keepabove") > 0.1
    pool = np.flatnonzero(lids[tri].any(1) & (s.group("skin")[tri].min(1) > 0.5))
    nearest = Nearest(v, tri[pool])
    socket = s.group("eye_sockets") > 0.5
    sets = []
    for side in ("left", "right"):
        mask = (s.group(side) > 0.5) & (s.group("eyelid_shrinkwrap") > 0.5)
        rim = cycle(adj, v, mask[:n])
        outer = []
        for i in rim:
            j = adj[i].indices
            outside = j[~socket[j]]
            if not len(outside):
                raise ValueError("Missing exterior lid row")
            outer.append(outside[np.argmin(v[outside, 2])])
        outer = np.asarray(outer)
        # The cycle starts at screen-right, with the lower sheet first.
        split = np.argmin(v[rim, 0])
        for upper, count in ((True, 174), (False, 79)):
            idx = (
                np.arange(split, len(rim) + 1) % len(rim)
                if upper
                else np.arange(split, -1, -1)
            )
            if side == "right":
                idx = idx[::-1]
            a, b = v[rim[idx]], v[outer[idx]]
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
            t = (
                0.08
                + 0.87 * (np.arange(count) + rng.uniform(0.12, 0.88, count)) / count
            )

            def along(path, t=t, arc=arc):
                return np.column_stack([np.interp(t * arc[-1], arc, c) for c in path.T])

            width = rng.uniform(0.91, 1.34, (count, 1))
            j, p, weights = nearest.nearest(along(a) * (1 - width) + along(b) * width)
            sets.append(
                (p, pool[j], weights, np.full(count, "upper" if upper else "lower"), t)
            )
    return tuple(np.concatenate(vals) for vals in zip(*sets))


def spaced(points, priority, spacing):
    """Thin oversampled ridges in 3D, retaining strong photographic support."""
    order = np.argsort(-priority, kind="stable")
    tree = cKDTree(points)
    chosen = np.zeros(len(points), bool)
    taken = np.zeros_like(chosen)
    spacing = np.broadcast_to(spacing, (len(points),))
    for i in order:
        if not taken[i]:
            chosen[i] = True
            taken[tree.query_ball_point(points[i], spacing[i])] = True
    return chosen


def author(s, registration, seed, *, lashes=lash_candidates):
    rng = np.random.default_rng(seed)
    p, host, bary, kind, center = skin_candidates(s, rng)
    lp, lh, lb, lk, lt = lashes(s, rng)
    p, host, bary = np.vstack((p, lp)), np.r_[host, lh], np.vstack((bary, lb))
    kind, along = np.r_[kind, lk], np.r_[np.zeros(len(kind)), lt]
    axes = frame(s.vertices[s.tri[host]])
    rays = Rays(s.vertices, s.tri)
    brow, whisker = kind == "brow", kind == "stubble"
    upper, lash = kind == "upper", (kind == "upper") | (kind == "lower")
    score, coherence, extent, darkness = np.zeros((4, len(p)))
    direction, rgb = np.zeros((2, len(p), 3))
    source = np.full(len(p), -1, int)
    records = json.loads(
        (registration / "registration.json").read_text(encoding="utf-8")
    )
    keys = ["front", "front-left", "front-right"]
    for index, key in enumerate(keys):
        image = cv2.imread(records[key]["source"])
        if image is None:
            raise ValueError("Missing portrait")
        with np.load(registration / (key + ".npz"), allow_pickle=False) as reg:
            i, confidence, color, d, c, ridge, span = trace_view(
                reg, image[:, :, ::-1], p, axes, rays
            )
        light = color.mean(1)
        # Dark, near-neutral brow pigment rather than warm orbital shadows.
        dark = ramp((102 - light) / 66) * ramp(
            (61 - (color[:, 0].astype(float) - color[:, 2])) / 40
        )
        dark[brow[i]] *= (
            ramp((18.0 + p[i, 1]) / 3.0) * ramp((47.0 - np.abs(p[i, 0] - center)) / 4.0)
        )[brow[i]]
        value = confidence * np.where(
            brow[i],
            np.maximum(dark * (0.3 + 0.7 * c), ridge * ramp((178 - light) / 68)),
            np.where(whisker[i], ridge * ramp((light - 48) / 65), 0.2 + 0.8 * dark),
        )
        pick = value > score[i]
        j = i[pick]
        score[j], coherence[j] = value[pick], c[pick]
        extent[j] = span[pick]
        darkness[j] = dark[pick]
        rgb[j], direction[j], source[j] = color[pick], d[pick], index

    # Preserve both tarsal rows where individual lashes occlude one another.
    # Interpolate the nearest supported contact rather than sampling the globe.
    for row in (upper, kind == "lower"):
        for side in (p[:, 0] > center, p[:, 0] <= center):
            zone = row & side
            known = np.flatnonzero(zone & (score > 0.015))
            if len(known) < 2:
                raise ValueError("Insufficient lash support")
            ids = np.flatnonzero(zone & (score <= 0.015))
            dist, near = cKDTree(p[known]).query(p[ids])
            source[ids] = -1
            rgb[ids] = rgb[known[near]]
            score[ids] = score[known[near]] * np.exp(-dist / 3)
    keep = lash & (score > 0.004)
    for region, minimum, gap, cap in [
        (brow, 0.20, 0.52, 1250),
        (whisker, 0.042, 0.32, 3000),
    ]:
        idx = np.flatnonzero(region & (score > minimum))
        quality = score[idx] ** 0.7 * rng.uniform(0.2, 1.6, len(idx))
        if region is brow:
            dx = np.abs(p[idx, 0] - center)
            core = darkness[idx] * ramp((dx - 9) / 7) * ramp((46 - dx) / 12)
            quality *= 0.83 + 0.28 * np.sqrt(core)
            gap = gap - 0.19 * core
        valid = spaced(p[idx], quality, gap)
        use = np.flatnonzero(valid)
        keep[idx[use[np.argsort(-quality[use])[:cap]]]] = True

    (
        p,
        host,
        bary,
        kind,
        along,
        axes,
        score,
        coherence,
        direction,
        rgb,
        source,
        extent,
    ) = (
        x[keep]
        for x in (
            p,
            host,
            bary,
            kind,
            along,
            axes,
            score,
            coherence,
            direction,
            rgb,
            source,
            extent,
        )
    )
    brow, whisker, upper, lash = (a[keep] for a in (brow, whisker, upper, lash))
    n = axes[:, 2]
    side = np.sign(p[:, 0] - center)
    dx = np.abs(p[:, 0] - center)
    guide = np.column_stack(
        (
            side * np.where(brow, 0.43 + 0.50 * ramp((dx - 10) / 12), 0.30),
            np.where(brow, np.clip((dx - 30) / 23, -0.95, 0.64), 1.0),
            np.zeros(len(p)),
        )
    )
    guide = unit(guide - (guide * n).sum(1)[:, None] * n)
    direction *= np.where((direction * guide).sum(1) < 0, -1.0, 1.0)[:, None]
    mix = np.clip(coherence, 0.13, np.where(brow, 0.83, 0.46))[:, None]
    flow = unit(guide * (1 - mix) + direction * mix)
    length = np.where(brow, rng.uniform(3.9, 8.1, len(p)), np.clip(extent, 0.28, 0.86))
    # Thin the photographed medial, caudal and isolated wisps. Dense
    # eyebrow shafts are longer than fine hairs above and between the brows.
    edge = 1 - ramp((dx - 7) / 10) * ramp((46 - dx) / 7) * ramp((-p[:, 1] - 5.0) / 3.0)
    length[brow] *= (1.04 - 0.52 * edge)[brow]
    length[whisker] = np.clip(0.90 * length[whisker], 0.24, 0.74)
    t = np.linspace(0, 1, 7)[None, :, None]
    lift = np.where(brow, 0.43, 0.63)[:, None, None]
    arc = flow[:, None] * t + n[:, None] * lift * (t - 0.47 * t * t)
    radius = np.where(brow, 0.052, 0.033) * rng.uniform(0.81, 1.18, len(p))
    radius[brow] *= (1 - 0.32 * edge)[brow]
    # Softly arch brow shafts. Break the silhouette with finer wisps at
    # supported edge locations, preserving each ridge-derived launch axis.
    bend = np.cross(n, flow)
    curve = rng.normal(0.0, 0.20, len(p)) + 0.11 * side
    arc[brow] += bend[brow, None] * (t * t - t) * curve[brow, None, None]
    # An anterior shaft with a gently curling tip. Fan laterally, never through
    # the opposing margin. Use the actual upper and lower host normals.
    flare = side * (
        -0.25
        + 1.23 * along
        + 0.21 * np.sin(27 * np.pi * along)
        + rng.normal(0, 0.14, len(p))
    )
    rise = np.where(upper, -1.0, 1.0)
    forward = unit(
        np.column_stack((flare, rise * np.where(upper, 0.17, 0.55), -np.ones(len(p))))
    )
    curl = np.column_stack(
        (0.1 * side, rise * np.where(upper, 0.33, 0.44), np.zeros(len(p)))
    )
    lash_arc = (
        t * forward[:, None]
        + t * t * curl[:, None]
        + (0.55 * t - 0.35 * t * t) * n[:, None]
    )
    # Short lower lashes fan down from the tear line. The temporal upper
    # group sweeps outwards along the canthus rather than straight up.
    lash_arc[..., 1] += (
        t[..., 0]
        * (rng.normal(0, 0.10, len(p)) + upper * 0.72 * ramp((along - 0.58) / 0.4))[
            :, None
        ]
    )
    lash_arc[..., 0] += (t * t)[..., 0] * rng.normal(0.0, 0.12, len(p))[:, None]
    arc[lash] = lash_arc[lash]
    length[lash] = (
        (1.6 + np.where(upper, 5.1, 2.1) * np.sin(np.pi * along) ** 0.65)
        * rng.uniform(0.77, 1.13, len(p))
    )[lash]
    radius[lash] = (np.where(upper, 0.053, 0.032) * rng.uniform(0.77, 1.12, len(p)))[
        lash
    ]
    arc = (
        arc
        * length[:, None, None]
        / np.linalg.norm(np.diff(arc, axis=1), axis=2).sum(1)[:, None, None]
    )
    points = p[:, None] + arc
    radii = radius[:, None] * (1 - 0.91 * t[..., 0] ** 0.95)
    # Observed subpixel samples include bright skin. Bound the foreground
    # pigment separately, retaining local tint in linear RGB.
    pigment = np.clip((rgb / 255 + 0.055) / 1.055, 0.01, 1) ** 2.4
    colors = np.clip(
        pigment * (0.023 / np.maximum(0.023, pigment.mean(1)))[:, None], 0.003, 0.054
    )
    # Reduce visible-skin spill in subpixel fibers. A dark tinted shaft
    # remains distinct from the red skin and is lit by its own BSDF.
    tint = colors.mean(1, keepdims=True)
    colors = 0.29 * colors + 0.71 * tint
    colors *= np.where(brow, 0.19, np.where(upper, 0.19, np.where(lash, 0.23, 1.25)))[
        :, None
    ]
    colors[brow] *= 1 + 2 * edge[brow, None]
    return {
        "points": points,
        "radii": radii,
        "host": host,
        "bary": bary,
        "group": kind,
        "colors": colors,
        "support": score,
        "source": source,
        "ridge_extent_mm": extent,
    }


def posed_points(data, rest, vertices, tri):
    """Transport roots exactly. Follow the blink with a paired lid hinge.

    A wetline triangle can roll backwards as it wraps over the cornea. The
    shaft exits at the tarsal margin, so its elevation follows the actual
    change in aperture rather than that local inversion of the tangent.
    """
    if vertices.shape != rest.shape or not np.isfinite(vertices).all():
        raise ValueError("Pose is not registered to the host")
    h, bary, group = data["host"], data["bary"], data["group"]
    bind = np.column_stack((bary[:, 1:], np.zeros(len(bary))))
    ref = data["points"]
    p = transport(ref, h, bind, rest, vertices, tri)
    for side in (
        ref[:, 0, 0] > np.mean(ref[group == "upper", 0, 0]),
        ref[:, 0, 0] <= np.mean(ref[group == "upper", 0, 0]),
    ):
        upper, lower = side & (group == "upper"), side & (group == "lower")
        if not upper.any() or not lower.any():
            raise ValueError("Unpaired lid rows")

        def opening(points, lower=lower, upper=upper):
            return np.median(points[lower, 0, 1]) - np.median(points[upper, 0, 1])

        closure = np.clip(1 - opening(p) / max(opening(ref), 1.0), -0.15, 1)
        pitch = 0.93 * (1 - (1 - max(closure, 0)) ** 4)
        for rows, angle in ((upper, pitch), (lower, 0.08 * closure)):
            arc = ref[rows] - ref[rows, :1]
            y, z = arc[..., 1], arc[..., 2]
            if rows is upper and closure > 0:
                # If the root rolls forward over the cornea, solve the minimum
                # pitch keeping the tip behind the neutral anterior plane.
                dz = p[rows, 0, 2] - ref[rows, 0, 2]
                reach = np.maximum(np.hypot(y[:, -1], z[:, -1]), 1e-6)
                limit = np.arccos(np.clip((dz - z[:, -1] - 0.005) / reach, -1, 1))
                limit -= np.arctan2(y[:, -1], -z[:, -1])
                angle = np.maximum(angle, ramp(closure / 0.16) * limit)[:, None]
            c, s = np.cos(angle), np.sin(angle)
            rotated = np.stack((arc[..., 0], y * c - z * s, z * c + y * s), axis=2)
            p[rows] = p[rows, :1] + rotated
    return p


def retreat_lashes(samples, groups, *, cranial=None, all_stations=False):
    """Constrain lash tips or all stations in camera and optional skull depth.

    Pitch about capture X through the attached root preserves each segment.
    A combined closure must also satisfy the corresponding open control.
    All corrected strands still undergo the full contact and seating checks.
    """
    axes = np.array([[0.0, 0.0, 1.0]])
    if cranial is not None:
        cranial = np.asarray(cranial, dtype=float)
        if (
            cranial.shape != (3,)
            or not np.isclose(np.linalg.norm(cranial), 1)
            or cranial[2] <= 0
        ):
            raise ValueError("Expected a unit cranial posterior axis facing camera +Z")
        axes = np.vstack((axes, cranial))
    lash = np.flatnonzero((groups == "upper") | (groups == "lower"))
    phase = np.arctan2(axes[:, 1], axes[:, 2])
    scale = np.hypot(axes[:, 1], axes[:, 2])

    # A curved shaft can advance at its penultimate point while the root
    # and tip both recede. Solve one rigid pitch from all offending points.
    # Keep tip-only arithmetic for replay of older sets.
    stations = slice(1, None) if all_stations else slice(-1, None)

    def depth(name):
        points = samples[name][lash]
        if cranial is None:
            return points[..., 2:3]
        return points @ axes.T

    def constrain(name, previous):
        before = depth(name)
        if all_stations and np.any(before[:, 0] <= previous[:, 0]):
            raise ValueError("Attached root does not recede with the lid")
        target = previous[:, stations].copy()
        # Allow for float32 storage near 100 mm. Keep the original tip
        # allowance and a smaller positive margin at intermediate stations.
        target[:, :-1] += 0.0001
        target[:, -1] += 0.002
        failed = before[:, stations] < target
        failure = failed.any(axis=(1, 2))
        if not failure.any():
            return
        ids = lash[failure]
        points = samples[name]
        # Preserve single-axis transport arithmetic for existing archives.
        # Solve tilted polar angles in float64 before writing float32 tips.
        root = points[ids, :1]
        if cranial is not None:
            root = root.astype(float)
        arc = points[ids] - root
        y, z = arc[..., 1], arc[..., 2]
        # Root and lateral tip offset are invariant. In the YZ plane,
        # the contribution on each axis is -reach*cos(angle + phase).
        reach = np.hypot(y[:, stations], z[:, stations])[..., None]
        if cranial is None:
            needed = target[failure] - root[..., 2:3]
        else:
            needed = target[failure] - root @ axes.T - arc[:, stations, :1] * axes[:, 0]
            reach = reach * scale
        if np.any(needed > reach) or np.any(reach <= 0):
            raise ValueError("Lash hinge cannot reach previous tip depth")
        lower = np.arccos(np.clip(-needed / reach, -1, 1))
        if cranial is not None:
            lower -= phase
        bounds = lower - np.arctan2(y[:, stations], -z[:, stations])[..., None]
        # Passing points on a different part of the cosine curve must not
        # force a jump. Verify them again after applying the common pitch.
        if all_stations:
            bounds = np.where(failed[failure], bounds, -np.inf)
        pitch = bounds.max(axis=(1, 2))
        c, s = np.cos(pitch[:, None]), np.sin(pitch[:, None])
        corrected = root + np.stack((arc[..., 0], y * c - z * s, z * c + y * s), axis=2)
        if cranial is not None and not np.all(
            corrected[:, stations] @ axes.T >= target[failure] - 1e-8
        ):
            raise ValueError("Lash hinge cannot satisfy both posterior limits")
        points[ids] = corrected
        if not np.all(depth(name)[:, stations] > previous[:, stations]):
            raise ValueError("No posterior travel after conversion to output precision")

    previous = depth("neutral")
    for name in ("blink25", "blink50", "blink75", "blink"):
        if name in samples:
            constrain(name, previous)
            previous = depth(name)
    for closed, opened in (("gaze_blink", "gaze"), ("tongue_blink", "tongue_out")):
        if closed in samples:
            baseline = depth("neutral")
            if opened in samples:
                baseline = np.maximum(baseline, depth(opened))
            constrain(closed, baseline)


def archive(data, points, keep):
    p = points[keep]
    out = {k: a[keep] for k, a in data.items() if k != "points"}
    out["points"] = p.reshape(-1, 3).astype("f4")
    out["offsets"] = np.arange(len(p) + 1, dtype="i4") * p.shape[1]
    out["radii"] = out["radii"].reshape(-1).astype("f4")
    out["colors"] = out["colors"].astype("f4")
    return out


def contact_intervals(probe, vertices, tri, non_skin, points, radii, *, reject=None):
    """Require a single contiguous support interval at each follicle.

    Inputs in metres. Check even shafts shorter than the stock seated sweep's
    0.5 mm allowance and use no root exemption against internal anatomy.
    """
    edges = np.stack((points[:, :-1], points[:, 1:]), axis=2).reshape(-1, 2, 3)
    widths = np.stack((radii[:, :-1], radii[:, 1:]), axis=2).reshape(-1, 2)
    _, reentry, stations = probe.seat_contacts(
        vertices, tri, edges, widths, intervals=True
    )
    stops = stations[:, 0].reshape(len(points), -1)
    returned = ((stops[:, :-1] < 1) & (stops[:, 1:] >= 0)).any(1)
    returned |= reentry.reshape(stops.shape).any(1)
    detached = stops[:, 0] < 0
    buried = stops[:, -1] >= 1
    internal = probe.query(vertices, tri[non_skin], points, radii, seated=False).any(1)
    if reject is not None:
        reject |= returned | detached | buried | internal
    support = (
        np.maximum(0, stops) * np.linalg.norm(np.diff(points, axis=1), axis=2)
    ).sum(1)
    return {
        "shaft_returns": int(returned.sum()),
        "detached": int(detached.sum()),
        "buried": int(buried.sum()),
        "internal_contacts": int(internal.sum()),
        "max_seat_mm": float(1000 * support.max()),
    }


def run(
    surface,
    registration,
    output,
    seed=589,
    *,
    make_strands=author,
    cranial=None,
    all_stations=False,
    pose_files=None,
):
    output.mkdir(parents=True, exist_ok=True)
    s = Surface.load(surface / "neutral.npz")
    tri = s.tri
    data = make_strands(s, registration, seed)
    probe = Probe(output / "cache")
    poses = {"neutral": s.vertices}

    def digest(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    hashes = {"neutral": digest(surface / "neutral.npz")}
    if pose_files is None:
        pose_files = (surface / "poses").glob("*.npz")
    for path in sorted(pose_files, key=lambda p: p.stem):
        if path.stem != "neutral":
            with np.load(path, allow_pickle=False) as f:
                poses[path.stem] = f["vertices"]
                hashes[path.stem] = digest(path)
    samples = {
        name: posed_points(data, s.vertices, v, tri) for name, v in poses.items()
    }
    retreat_lashes(samples, data["group"], cranial=cranial, all_stations=all_stations)
    keep = np.ones(len(data["points"]), bool)
    report = {}
    non_skin = np.tile(s.quad_udim_tiles, 2) != 1001
    # Intersect support across the entire pose set. No per-frame additions,
    # deletions or slipping along the margin.
    for name, v in poses.items():
        p = samples[name]
        bad, stats = check(
            probe,
            p * 0.001,
            data["radii"].astype("f4") * 0.001,
            data["host"],
            v * 0.001,
            tri,
        )
        keep &= ~bad.any(1)
        # A short lash may return to the lid within the general follicle
        # allowance. Intersect the stricter interval test over all samples
        # before exporting in a single, invariant curve order.
        failed = np.zeros_like(keep)
        seating = contact_intervals(
            probe,
            v * 0.001,
            tri,
            non_skin,
            p.astype("f4") * 0.001,
            data["radii"].astype("f4") * 0.001,
            reject=failed,
        )
        keep &= ~failed
        report[name] = {
            "candidate": stats,
            "candidate_seat": seating,
            "surface_sha256": hashes[name],
        }
        print(name, stats, "retained", int(keep.sum()), flush=True)
    groups = {}
    for key in ("upper", "lower", "brow", "stubble"):
        mask = keep & (data["group"] == key)
        if not mask.any():
            raise ValueError("Missing clear " + key + " strands")
        length = np.linalg.norm(np.diff(data["points"][mask], axis=1), axis=2).sum(1)
        groups[key] = {
            "count": int(mask.sum()),
            "length_mm": np.percentile(length, [0, 50, 100]).tolist(),
            "root_radius_mm": np.percentile(
                data["radii"][mask, 0], [0, 50, 100]
            ).tolist(),
            "direct": int((data["source"][mask] >= 0).sum()),
            "support": np.percentile(data["support"][mask], [0, 50, 100]).tolist(),
        }
    print(groups, flush=True)
    bundles = {}
    for name, v in poses.items():
        p = samples[name]
        final = archive(data, p, keep)
        q = final["points"].reshape(-1, p.shape[1], 3)
        r = final["radii"].reshape(q.shape[:2])
        _, stats = check(probe, q * 0.001, r * 0.001, final["host"], v * 0.001, tri)
        seat = contact_intervals(probe, v * 0.001, tri, non_skin, q * 0.001, r * 0.001)
        if any(
            seat[k]
            for k in ("shaft_returns", "detached", "buried", "internal_contacts")
        ):
            raise ValueError(f"{name} follicle contact failed: {seat}")
        stats.update(seat)
        if stats["affected_strands"]:
            raise ValueError("Contact after export")
        upper = final["group"] == "upper"
        dy = q[upper, -1, 1] - data["points"][keep][upper, -1, 1]
        dz = q[upper, -1, 2] - data["points"][keep][upper, -1, 2]
        report[name].update(
            final=stats,
            upper_tip_down_mm=np.percentile(dy, [0, 50, 100]).tolist(),
            upper_tip_posterior_mm=np.percentile(dz, [0, 50, 100]).tolist(),
        )
        bundles[name] = final
    for name, final in bundles.items():
        tmp = output / (name + ".tmp")
        with tmp.open("wb") as file:
            np.savez(file, **final)
        tmp.replace(output / (name + ".npz"))
    (output / "clearance.json").write_text(
        json.dumps(
            {
                "groups": groups,
                "poses": report,
                "seed": seed,
                "sources": ["front", "front-left", "front-right"],
                "interpolated_source": -1,
                "all_stations": all_stations,
                "cranial_axis": None
                if cranial is None
                else np.asarray(cranial).tolist(),
            },
            allow_nan=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("surface", "registration", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--seed", type=int, default=589)
    cv2.setNumThreads(4)
    run(**vars(parser.parse_args()))

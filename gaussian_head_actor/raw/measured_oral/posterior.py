# SPDX-License-Identifier: MIT
"""Resolve an under-covered lateral crown from independent open and held views."""

import numpy as np
from scipy import ndimage as nd

from gaussian_head_actor.volumetric.oral_field import stereo
from gaussian_head_actor.volumetric.oral_field.sources import smooth

from . import carrier, exposure


def observations(survey, chart, table, depth):
    # Open jaws separate the two arches. Angular holds supply incident rays
    # where a front-facing observation may be almost tangent to the tooth.
    direct = (
        (table["kind"] == 0)
        & (table["up_count"] > 50)
        & (table["up_spread"] < 1.80)
        & (table["gap"] > 15.0)
        & (table["width"] > 39.0)
        & (table["up_lum"] > 0.51)
    )
    ids = np.unique(np.r_[chart["rows"], table["row"][direct].astype(int)])
    result = []
    for frame in survey.samples(ids):
        row = table[table["row"] == frame["row"]]
        if len(row) != 1:
            raise ValueError("Missing or repeated registered crown exposure")
        held = frame["kind"] != 0
        shift = 0.0 if held else float(row["up_delta"][0])
        gain = np.array([float(row[f"up_{channel}"][0]) for channel in "rgb"])
        if abs(shift) > 3.25 or gain.min() < 0.52:
            continue
        points = chart["xyz"].copy()
        if not held:
            points += depth * chart["normal"][None]
        points[:, :, 1] += shift
        rgb, look = exposure.sample(frame, points, survey.layout["inc0"], False)
        result.append((frame["row"], held, rgb, gain, look, chart["normal"] @ look))
    if not result:
        raise ValueError("No exposed lateral crown views")
    names = ("rows", "held", "rgb", "gain", "look", "incidence")
    return {k: np.asarray(v) for k, v in zip(names, zip(*result, strict=True), strict=True)}


def score(rgb):
    # Dim crevices retain chroma even below the usual enamel threshold.
    r, g, b = np.moveaxis(rgb, -1, 0)
    chroma = (
        smooth((0.23 - r + g) / 0.062) * smooth((0.23 - g + b) / 0.07) * smooth((g - b + 0.099) / 0.102)
    )
    return smooth((g - 0.15) / 0.16) * smooth((r - 0.20) / 0.18) * chroma


def margins(chart, data):
    held, look = data["held"], data["look"]
    x, y = chart["x"], chart["y"]
    normalized = data["rgb"] / data["gain"].clip(0.70, 1.30)[:, None, None, :]
    yaw = np.degrees(np.arctan2(look[:, 0], look[:, 2]))

    def mean(mask):
        if mask.sum() < 7:
            raise ValueError("Need seven open and held observations at each oblique angle")
        return np.median(normalized[mask], 0)

    def oblique(mask):
        return np.where(x[None, :, None] > 0.0, mean(mask & (yaw < -14)), mean(mask & (yaw > 14)))

    front = mean(~held & (abs(yaw) < 8))
    side = oblique(~held)
    witness = nd.maximum_filter(score(oblique(held)), (3, 11))
    near, far = score(front), score(side)
    support = np.minimum(near, far) * (0.30 + 0.70 * witness)
    rgb = 0.62 * side + 0.38 * front
    prob = 0.65 * far + 0.35 * near
    margin = stereo.boundary(chart, False, prob, rgb[:, :, 1], chart["margin"])

    def edge(c):
        gradient = nd.gaussian_filter1d(c[:, :, 1], 0.22 / (y[1] - y[0]), order=1, axis=0)
        return nd.maximum_filter1d(smooth((-gradient - 0.008) / 0.077), 5, axis=0)

    arc = nd.maximum_filter1d(edge(side) * edge(front), 3, axis=1)
    confidence = arc.max(0) * witness.max(0)
    shift = smooth((abs(x) - 10.0) / 3.8) * confidence * np.clip(margin - chart["margin"], -1.55, 1.75)
    return {
        "front": front,
        "side": side,
        "rgb": rgb,
        "prob": prob,
        "support": support,
        "confidence": confidence,
        "shift": shift,
    }


def uncovered(chart, support):
    """Require a spatially extended deficit on that side before touching it."""
    x = chart["x"]
    h = chart["margin"][None] - chart["y"][:, None]
    failure = (support > 0.65) & (chart["uniform"] < 0.25) & (h > 0.20) & (h < 4.5)
    strength = np.zeros(len(x))
    for sign in (-1, 1):
        zone = (sign * x > 6) & (sign * x < 19)
        area = np.count_nonzero(zone & (h > 0.2) & (h < 4.5))
        if not area:
            raise ValueError("Missing lateral chart coverage")
        density = np.count_nonzero(failure[:, zone]) / area
        strength[sign * x > 0] = smooth((density - 0.025) / 0.08)
    return strength * smooth((abs(x) - 7.6) / 3.6)


def correct(chart, evidence):
    x, y = chart["x"], chart["y"]
    depth = float(y[1] - y[0])
    original, pigment = chart["uniform"], chart["albedo"]
    lateral = uncovered(chart, evidence["support"])
    gate = smooth((abs(x) - 8.3) / 3.8)
    sparse = smooth((0.84 - nd.gaussian_filter(original, (0.9, 1.6))) / 0.42)
    band = (chart["margin"] + evidence["shift"])[None] - y[:, None]
    apron = smooth((band + 0.52) / 0.50) * smooth((8.3 - band) / 1.4)
    strong = nd.maximum_filter1d(evidence["support"] * gate * apron, 3, axis=1)
    prob = evidence["prob"]
    strong *= smooth((prob - 0.02) / 0.19)
    weight = np.maximum(
        gate * sparse * smooth((strong - 0.015) / 0.25), gate * apron * smooth((prob - 0.15) / 0.4) * 0.8
    )
    # Suppress a below-cusp shadow only at a witnessed edge.
    mean = evidence["rgb"]
    peak = nd.maximum_filter1d(mean, 4, axis=0)
    dark = smooth((peak[:, :, 1] - mean[:, :, 1] - 0.05) / 0.12) * smooth((1.6 - band) / 1.6)
    mean = mean + 0.68 * (peak - mean) * dark[:, :, None]
    sample = (pigment + (mean - pigment) * weight[:, :, None]).astype("f")
    color = (pigment + lateral[None, :, None] * (sample - pigment)).astype("f")
    opacity = (original + lateral[None] * np.maximum(0.0, strong - original)).astype("f")
    margin = (chart["margin"] + lateral * evidence["shift"]).astype("f")
    # Push a bounded notch inward along the stereo normal. Reject folds.
    local = nd.maximum_filter1d(margin, round(3.8 / depth)) - margin
    notch = nd.gaussian_filter1d(np.clip(local - 0.29, 0, 1.4), 0.26 / depth)
    intensity = nd.gaussian_filter1d(evidence["confidence"] * lateral * notch, 0.17 / depth)
    band = margin[None] - y[:, None]
    guard = smooth((band + 0.38) / 0.44) * smooth((7.9 - band) / 1.13)
    support = evidence["support"]
    support = np.maximum(support, 0.54 * nd.maximum_filter1d(support, 3, axis=1)) * guard * lateral
    front, side = evidence["front"], evidence["side"]
    source = 0.53 * (0.57 * side + 0.43 * front) + 0.47 * np.maximum(side, front)
    peak = nd.maximum_filter1d(source, 5, axis=0)
    fade = smooth((2.35 - band) / 2.5) * smooth(((peak - source)[:, :, 1] - 0.026) / 0.10)
    clean = source + 0.74 * (peak - source) * fade[:, :, None]
    weight = np.maximum(smooth((support - 0.02) / 0.26), lateral * guard * prob * 0.84)
    move = nd.gaussian_filter1d(np.clip(0.51 * intensity, 0, 0.52), 0.21 / depth)
    points = chart["xyz"] + chart["normal"][None] * move[None, :, None]
    if np.min(np.diff(points[0, :, 0])) < 0.06:
        points = chart["xyz"] + 0.54 * chart["normal"][None] * move[None, :, None]
    if np.min(np.diff(points[0, :, 0])) <= 0.025:
        raise ValueError("Folded upper crown chart")
    return dict(
        chart,
        xyz=points,
        margin=(margin - 0.22 * intensity).astype("f"),
        albedo=(color + (clean - color) * weight[:, :, None]).astype("f"),
        uniform=np.maximum(opacity, support).astype("f"),
    )


def reinforce(chart, evidence, data):
    result = correct(chart, evidence)
    held = data["held"]
    direct = data["rgb"][held].astype("f") / data["gain"][held, None, None].astype("f")
    dose = smooth((data["incidence"][held][:, None, :] - 0.43) / 0.57) ** 3
    r, g, b = np.moveaxis(direct, -1, 0)
    pigment = (
        smooth((g - 0.116) / 0.172)
        * smooth((r - 0.17) / 0.19)
        * smooth((0.248 - r + g) / 0.102)
        * smooth((g - b + 0.13) / 0.11)
    )
    level = smooth(((pigment * dose).sum(0) - 1.15) / 2.7)

    def color(floor, quantile):
        weight = dose * (floor + (1.0 - floor) * pigment)
        return np.stack(
            [
                stereo.weighted_quantile(c.astype("f"), weight.astype("f"), quantile)
                for c in np.moveaxis(direct, -1, 0)
            ],
            2,
        )

    # A held ray alone cannot establish a distal tooth. Require neighboring
    # corroboration by independently open performances in both sectors.
    support = evidence["support"]
    nearby = nd.maximum_filter(support, (3, 7))
    coverage = np.maximum(support, level * smooth((nearby - 0.26) / 0.36))
    height = result["margin"][None] - chart["y"][:, None]
    change = abs(result["uniform"] - chart["uniform"]).max(0)
    region = nd.maximum_filter1d(smooth((change - 0.16) / 0.37), 19)
    lateral = smooth((abs(chart["x"]) - 12.1) / 4.0) * region
    focus = lateral[None] * smooth((height + 0.35) / 0.49) * smooth((8.2 - height) / 1.31)
    sup = focus * coverage
    old = result["albedo"]
    pigment_rgb = 0.55 * color(0.26, 0.90) + 0.45 * color(0.12, 0.78)
    blend = np.where((pigment_rgb[:, :, 1] > old[:, :, 1])[:, :, None], pigment_rgb, old)
    weight = smooth((sup - 0.08) / 0.37) * level * focus
    result["albedo"] = (old + (0.79 * blend + 0.21 * old - old) * weight[:, :, None]).astype("f")
    result["uniform"] = np.maximum(result["uniform"], sup).astype("f")
    return result


def geometry(chart, origin, step, height, depth):
    q = carrier.resample(chart, step)
    edge = nd.gaussian_filter1d(np.clip((q["uniform"] > 0.45).sum(0) / 9.0, 0.0, 1.0), 1.35)
    taper = np.zeros(len(q["x"]))
    for sign in (-1, 1):
        x = q["x"] * sign
        reliable = (x > 20.0) & (edge > 0.6)
        if np.any(reliable):
            room = np.clip(x[reliable].max() - 20.0, 0.0, 0.57)
            taper += sign * room * smooth((x - 17.0) / 2.65)
    # Only the material rolloff changes. The stereo positions remain fixed.
    sites = carrier.geometry(dict(q, x=q["x"] - taper), origin, False, height, depth)
    changed = np.interp(sites[:, 0] - origin[0], q["x"], abs(taper))
    return sites[(changed < 0.01) | (sites[:, 12] > 0.15)]

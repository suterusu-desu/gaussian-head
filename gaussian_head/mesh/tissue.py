"""Metric tissue masks and bounded relief for unpolarized portrait evidence."""

import numpy as np
from scipy.spatial import cKDTree

from ._support.dermis import spectral_gain, vermilion
from .projection import ramp
from .relief import neighborhood, relax
from .surface import unit


def lid_fields(surface):
    """Use distance to the two actual aperture rims, independent of gaze direction."""
    g = surface.group
    v = surface.vertices
    ring = g("eyelid_shrinkwrap") > 0.65
    skin = g("skin") > 0.5
    centers = [np.mean(v[ring & (g(side) > 0.5)], axis=0) for side in ("left", "right")]
    tear = np.zeros(len(v), "f4")
    medial = tear.copy()
    distance = np.ones_like(tear)
    lower = np.zeros_like(tear)
    mouth = v[g("upper_lip") > 0.5].mean(0)
    for i, side in enumerate(("left", "right")):
        half = g(side) > 0.5
        rim = v[ring & half]
        if not len(rim) or not np.isfinite(centers).all():
            raise ValueError("Missing bilateral lid markers")
        towards = unit(centers[1 - i] - centers[i])
        lat = (rim - centers[i]) @ towards
        width = np.ptp(lat)
        if not 12 < width < 60:
            raise ValueError("Invalid aperture width")
        corner = np.median(rim[lat >= lat.max() - 0.036 * width], axis=0)
        ids = np.flatnonzero(
            skin & half & (np.linalg.norm(v - centers[i], axis=1) < width)
        )
        gap = cKDTree(rim).query(v[ids])[0] / width
        distance[ids] = gap
        down = mouth - np.mean(centers, axis=0)
        down = unit(down - (down @ towards) * towards)
        elevation = (v[ids] - centers[i]) @ down / width
        lower[ids] = ramp((elevation + 0.02) / 0.17)
        d = v[ids] - corner
        x = d @ towards
        transverse = d - x[:, None] * towards
        # Extend towards the nasal fold and fade short of the sclera.
        nasal = np.exp(
            -(((x - 0.03 * width) / (0.115 * width)) ** 2)
            - np.sum(transverse**2, axis=1) / (0.179 * width) ** 2
        )
        medial[ids] = nasal
        tear[ids] = ramp((0.095 - gap) / 0.068) * (0.85 + 0.15 * nasal)
    return tear, medial, distance, lower


def _lip_distance(points, upper, lower, vermilion_weight, exterior):
    """Neutral lip contact and roll support in the actor's own proportions.

    The separation between lips is measured once on the closed bind. Repeating
    this operation on moving geometry would make the pigment swim as the jaw
    opens. Positions are in 3D so the mask stays continuous across UV cuts.
    """
    n = len(points)
    masks = (upper, lower, vermilion_weight, exterior)
    if (
        points.shape != (n, 3)
        or not np.isfinite(points).all()
        or any(x.shape != (n,) or not np.isfinite(x).all() for x in masks)
    ):
        raise ValueError("Expected finite lip positions and tissue weights")
    edge = (upper > 0.6) & (exterior > 0.69)
    strength = np.clip(lower * vermilion_weight * exterior, 0, 1)
    samples = (lower > 0.5) & (vermilion_weight > 0.5) & (exterior > 0.69)
    if not edge.any() or not samples.any():
        raise ValueError("No exterior support on both lip banks")
    gap = np.zeros(n)
    use = strength > 0
    gap[use] = cKDTree(points[edge]).query(points[use])[0]
    height = np.percentile(gap[samples], 99)
    if height <= 1e-8 or not np.isfinite(height):
        raise ValueError("Collapsed lower vermilion")
    return strength, gap / height, height


def lower_bank(points, upper, lower, vermilion_weight, exterior):
    """Neutral support for the contact and the reflective part of the lower lip."""
    strength, t, _ = _lip_distance(points, upper, lower, vermilion_weight, exterior)
    contact = strength * ramp((0.293 - t) / 0.144)
    roll = strength * ramp((t - 0.145) / 0.156) * ramp((0.844 - t) / 0.348)
    return contact.astype("f4"), roll.astype("f4")


def lip_film(surface, fields):
    """Separate the moving saliva film from pigment and from collision geometry.

    Distance along the lower bank controls the surface slope. Its sign changes
    halfway across the roll. The bind stores a shallow height profile in mm
    for the shader, independent of the pose, light, UV islands and camera.
    """
    group = surface.group
    outer = group("skin_exterior")
    lip = fields["lip"]
    strength, t, height = _lip_distance(
        surface.vertices, group("upper_lip"), group("lower_lip"), lip, outer
    )
    body = strength * ramp((t - 0.164) / 0.155) * ramp((0.822 - t) / 0.249)
    seam = strength * ramp((0.291 - t) / 0.136)
    profile = (
        0.045 * height * strength * (ramp((t - 0.202) / 0.492) - 0.5) * ramp(t / 0.146)
    )
    values = dict(fields)
    values["albedo"] = (
        fields["albedo"]
        * (1 + strength[:, None] * [0.147, -0.074, -0.066])
        * (1 - seam[:, None] * [0, 0.108, 0.129])
    ).astype("f4")
    values["specular"] = np.clip(
        fields["specular"] + 0.12 * body - 0.15 * seam, 0, 1
    ).astype("f4")
    values["roughness"] = np.clip(
        fields["roughness"] - 0.015 * body + 0.045 * seam, 0, 1
    ).astype("f4")
    layer = np.column_stack(
        [
            profile,
            0.095 * body - 0.268 * lip * outer,
            0.102 * body - 0.19 * seam,
            -0.021 * body,
        ]
    )
    if not np.isfinite(layer).all() or np.any(layer[group("skin") < 0.5]):
        raise ValueError("Invalid lip film support")
    return values, layer.astype("f4")


def tear_support(points, poles, skin):
    """Use the two wet-shell pole pairs to define inferior and nasal directions."""
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or poles.shape != (2, 2, 3)
        or skin.shape != (len(points),)
        or not all(np.isfinite(v).all() for v in (points, poles, skin))
    ):
        raise ValueError("Invalid tear film domain")
    centers = poles.mean(1)
    axis = poles[:, 1] - poles[:, 0]
    diameter = np.linalg.norm(axis, axis=1)
    if (
        np.any(diameter <= 0)
        or np.linalg.norm(centers[1] - centers[0]) <= diameter.sum() / 2
    ):
        raise ValueError("Invalid eye poles")
    side = np.linalg.norm(points[:, None] - centers, axis=2).argmin(1)
    radial = (points - centers[side]) * (2 / diameter[side, None])
    down = axis / diameter[:, None]
    medial = unit(centers[::-1] - centers)
    depth = np.sum(radial * down[side], axis=1)
    toward = np.sum(radial * medial[side], axis=1)
    lower = ramp((depth + 0.015) / 0.17)
    nasal = ramp((toward - 0.60) / 0.22) * ramp((0.36 - abs(depth)) / 0.21)
    local = (skin > 0.99) & (np.linalg.norm(radial, axis=1) < 2.0)
    return centers[side], np.maximum(lower, nasal) * local, nasal * local


def calibrated_response(fields, calibration, skin):
    """Resolve optional bound skin-response edits after the base tissue model.

    Keep the disjoint wet eye, dental and tongue responses unchanged. A gain
    of zero is useful for isolating texture bands during lighting tests.
    """
    result = dict(fields)
    if "pigment_log" in calibration:
        pigment = np.asarray(calibration["pigment_log"])
        if (
            pigment.shape != (len(skin), 3)
            or pigment.dtype.kind != "f"
            or not np.isfinite(pigment).all()
            or np.any(np.abs(pigment) > 1.5)
            or np.any(pigment[~skin] != 0)
        ):
            raise ValueError("Invalid registered pigment calibration")
        result["albedo"] = np.clip(fields["albedo"] * np.exp(pigment), 0, 1).astype(
            fields["albedo"].dtype
        )
    for channel, mode in (
        ("grain", "gain"),
        ("wrinkle", "gain"),
        ("furrow", "gain"),
        ("specular", "delta"),
        ("roughness", "delta"),
        ("wet", "delta"),
    ):
        key = channel + "_" + mode
        if key not in calibration:
            continue
        value = np.asarray(calibration[key])
        gain = mode == "gain"
        lo, hi = (0, 2) if gain else (-1, 1)
        if (
            value.shape != skin.shape
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
            or np.any((value < lo) | (value > hi))
            or np.any(value[~skin] != float(gain))
        ):
            raise ValueError(f"Invalid registered skin response: {key}")
        if channel == "furrow":
            # This band is added after the normal and wrinkle gains. Keep
            # pigment and the fitted macro profile independent of its slope.
            result[channel] = value.astype("f4")
            continue
        source = fields[channel]
        result[channel] = (
            source * value if gain else np.clip(source + value, 0, 1)
        ).astype(source.dtype)
    return result


def tissue_fields(surface, original, *, regional=False):
    """Reconcile observed variation with prior ranges in diffuse, oil and wet tissue."""
    g = surface.group
    adj = neighborhood(surface)
    out = dict(original)
    skin = g("skin") > 0.5
    lip = original["lip"]
    oil = original["oil"]
    wet, corner, distance, lower_lid = lid_fields(surface)
    wet = np.maximum(wet, ramp(corner * 1.5))
    outer = g("skin_exterior")
    eye = np.maximum(g("eyelid_keepabove"), g("eye_sockets"))
    albedo = original["albedo"].copy()
    # Self-occlusion at the alar rim is already integrated by the path tracer.
    # Continue robust nearby pigment across the uncertain, very dark bed.
    nose = relax(g("nose_region"), adj, 4)
    if regional:
        # Carry the recovered pore band over the alar sidewalls as well.
        soft = ramp((relax(nose, adj, 120) - 0.08) / 0.50)
        out["nose"] = outer * np.maximum(nose, soft)
        # Distance to the nearest rim in fractions of the aperture width.
        # Retain the primary geometric fold, attenuate its photometric echo.
        out["orbital"] = outer * ramp((0.49 - distance) / 0.24) * (1 - 0.75 * lower_lid)
    frontal = outer * (1 - g("mouth_sock"))
    reliable = (
        frontal * ramp((albedo[:, 0] - 0.21) / 0.20) * ramp(original["support"] / 0.76)
    )
    near = relax(albedo * reliable[:, None], adj, 86)
    mass = relax(reliable, adj, 86)
    washed = near / np.maximum(1e-6, mass[:, None])
    trust = ramp(mass / 0.28) * nose * frontal
    weight = trust * (0.32 + 0.63 * ramp((0.43 - albedo[:, 0]) / 0.18))
    albedo += (washed - albedo) * weight[:, None]
    # Recover a small amount of red variation lost to coarse angular blending.
    # This is deliberately a low-strength, thin pigment prior.
    lower = g("lower_lip")
    contact, roll = lower_bank(surface.vertices, g("upper_lip"), lower, lip, outer)
    pigment = np.median(albedo[(lip > 0.70) & (frontal > 0.9)], axis=0)
    if not np.isfinite(pigment).all():
        raise ValueError("No exterior vermilion samples")
    coat = np.maximum(pigment * [1.04, 1.14, 1.22], [0.22, 0.090, 0.095])
    use = skin & (lip > 0.01)
    albedo[use] = vermilion(albedo[use], coat, 0.19 * lip[use])
    # Reduce the excess red of dark, shadowed tissue. The measured lip
    # coverage is continuous across the vermilion border and open poses.
    albedo += albedo * lip[:, None] * [-0.051, 0.064, 0.062]
    # The lower bank has a redder, more translucent appearance. Restore a
    # fraction of the energy lost to self-occlusion at the inner contact.
    albedo += albedo * (lower * outer * lip)[:, None] * [0.18, 0.040, 0.065]
    albedo *= 1 + 0.13 * contact[:, None]
    # The meniscus and medial conjunctiva share the moving skin topology.
    # No free-floating tear strip, camera-dependent paint or separate decal.
    tint = np.array([0.48, 0.156, 0.125])
    blend = np.maximum(wet * 0.35, ramp(corner * 1.8) * 0.75)
    albedo += (tint - albedo) * blend[:, None]
    # Global calibration of cheek hue and density, applied identically for all lights.
    albedo[skin] *= [0.985, 0.995, 0.902]
    # Blend the dry cheek and sebum response in local surface coordinates.
    # Keep the broad lobe underneath the thin saliva and tear-film coats.
    temple = relax(np.maximum(g("forehead_region"), g("middle_brow_region")), adj, 12)

    def region(name):
        return np.maximum(g("left_" + name + "_region"), g("right_" + name + "_region"))

    cheek = np.maximum(region("cheek"), region("zygomatic"))
    infra = np.maximum(region("infraorbital"), region("orbital"))
    # The infraorbital group extends well down the cheek. Preserve the fold
    # under the lashes and limit texture gain only beyond the orbital rim.
    peri = infra * (1 - ramp((distance - 0.62) / 0.27))
    matte = relax(np.maximum(cheek, infra) * (1 - peri), adj, 6) * (1 - lip)
    lower_face = relax(np.maximum(cheek, g("chin_region")), adj, 6) * (1 - lip)
    sebum = np.clip(oil + 0.20 * temple, 0, 1)
    rough = 0.545 - 0.166 * sebum - 0.055 * eye + 0.022 * nose + 0.039 * lower_face
    if regional:
        rough += 0.030 * nose * sebum
    rough += (0.363 - 0.064 * lower - rough) * lip
    # At the smooth, largely unobserved lip contact the normal map provides
    # little angular spread. A separate broad lobe avoids a mirror-like seam.
    rough += 0.28 * contact - 0.030 * roll
    rough += (0.125 - rough) * wet
    specular = (
        0.32
        + 0.18 * sebum
        + 0.14 * lip
        + 0.12 * roll
        - 0.22 * contact
        + 0.19 * wet
        - 0.032 * nose
        - 0.036 * lower_face
    )
    saliva = np.clip(lip * (0.25 + 0.66 * lower) - 0.78 * contact + 0.072 * roll, 0, 1)
    out["albedo"] = albedo
    out["lip_roll"] = roll
    for key, data in (
        ("roughness", rough),
        ("specular", specular),
        ("wet", np.maximum(wet, saliva)),
    ):
        out[key] = np.where(skin, data, original[key]).astype("f4")
    # Keep the normal texture low at wet margins and geometric occlusion edges.
    grain = 1 + 0.28 * lip + 0.52 * temple - 0.04 * nose - 0.15 * lower_face
    out["grain"] = (1 - 0.83 * wet) * grain * outer
    # Leave beard and stubble density alone. Concentrate larger slopes on
    # exposed forehead, periorbital skin, cheek and vermilion.
    area = np.maximum.reduce(
        [1.50 * temple, 0.88 * cheek, infra + 0.23 * peri, 1.10 * lip, 0.62 * nose]
    )
    out["cheek"] = matte
    out["wrinkle"] = outer * (1 - 0.74 * wet) * relax(area, adj, 3)
    return calibrated_response(out, original, skin)


def spectral_direction():
    """Use spectral dermis optics to estimate the direction of chromatic change.

    Remove most of the shared attenuation. The base exposure is already solved.
    This is a pigment basis, not a measurement of vascular concentration.
    """
    delta = np.log(spectral_gain(0.65, blood=0.022))
    delta -= 0.82 * np.dot(delta, [0.27, 0.63, 0.10])
    return (delta / (delta[0] - delta[1])).astype("f4")


def pore_signal(band, gain):
    """Shallow recesses, positive relief and small roughness shifts, in mm.

    The sign of unpolarized high-pass contrast is a prior, not a depth probe.
    Smoothly limit extremal responses to avoid flattened tips and false ridges.
    """
    h = band * gain * 0.185
    bound = np.where(h < 0, 0.047, 0.028)
    return (bound * np.tanh(h / bound)).astype("f4")


def oral_surface(points, enamel, tile):
    """Small authored relief in rest mm. No claim of measured papilla positions.

    A single continuous field in 3D avoids a change of phase at UV seams.
    The sampling pitch limits this to a wet, slightly irregular surface.
    Deeper anatomical relief is already part of the fitted solid.
    """
    from scipy.ndimage import map_coordinates

    if (
        tile not in (1006, 1007)
        or points.shape != (len(points), 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite oral positions")
    rng = np.random.default_rng(381)
    lattice = rng.standard_normal((56, 56, 56), dtype=np.float32)

    def band(step):
        return np.tanh(
            map_coordinates(lattice, points.T / step, mode="grid-wrap", order=1)
        )

    broad = band(1.13)
    grain = band(0.265)
    if tile == 1007:
        # The projected tongue samples are seen in a recessed cavity.
        # Restore an exposure allowance and modulate wetness separately.
        modulation = 0.079 * grain + 0.10 * broad
        color = np.exp(modulation[:, None]) * [1.31, 1.27, 1.29]
        return 0.025 * grain + 0.009 * broad, color, 0.045 * broad - 0.03 * grain
    if enamel.shape != (len(points),) or not np.all((enamel >= 0) & (enamel <= 1)):
        raise ValueError("Invalid crown weights")
    color = np.exp(((0.086 - 0.054 * enamel) * broad)[:, None])
    return (0.012 - 0.009 * enamel) * grain, color, 0.022 * broad - 0.014 * grain

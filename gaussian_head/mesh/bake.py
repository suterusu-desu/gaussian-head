"""Bake a single seam-safe surface, measured relief and material channels.

All heights are in millimetres. Displacement is a portable signed full field.
The normal map contains *only* slopes unresolved by level two. Do not apply
the full displacement a second time to an already displaced pose.
"""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from ._support.dermis import variance_roughness
from ._support.sculpt_math import tangent, uv_metric
from .marks import absorption
from .materials import encode
from .photos import Detail, lip_furrows, orientation, wrinkle_gain, wrinkle_height
from .projection import Rays, interpolate, project, ramp, sample, texels
from .surface import Surface, normals, split_quads
from .tissue import oral_surface, pore_signal, spectral_direction, tissue_fields

ACTIONS = ("blink", "smile", "frown", "brow", "jaw")


def signed(height):
    code = np.rint(height * 8192) + 32768
    if not np.isfinite(code).all() or code.min() < 0 or code.max() > 65535:
        raise ValueError("Height outside signed displacement range")
    return code.astype("u2")


def unsigned(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite texture")
    return np.rint(np.clip(values, 0, 1) * 65535).astype("u2")


def write(path, data):
    pixels = data[:, :, ::-1] if data.ndim == 3 else data
    if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"Cannot write {path}")


def padding(inside, radius):
    """Extend the closest valid texel into the mip gutter, never across seams."""
    if not inside.any():
        raise ValueError("Empty atlas")
    dist, labels = cv2.distanceTransformWithLabels(
        (~inside).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    dst = np.flatnonzero((~inside) & (dist <= radius))
    src = np.flatnonzero(inside)[labels.ravel()[dst] - 1]

    def extend(image):
        flat = image.reshape((image.shape[0] * image.shape[1], *image.shape[2:]))
        flat[dst] = flat[src]
        return image

    return extend


def photo_bank(
    surface, folder, keys, *, spectral=False, pigment=None, axes=None, regional=False
):
    if regional and (not spectral or pigment is None):
        raise ValueError("Regional detail requires tissue and registered pigment")
    xyz = surface.vertices.astype("f4")
    n = normals(xyz, surface.tri)
    rays = Rays(xyz, surface.tri)
    bank = []
    for key in keys:
        view = Detail(
            folder,
            key,
            spectral=spectral,
            relief=pigment is not None,
            regional=regional,
        )
        xy, z, d = project(xyz, view.W, view.K)
        facing = (n * d).sum(1)
        visible = (facing > 0.29) & (surface.group("skin_exterior") > 0.8) & (z > 0)
        use = np.flatnonzero(visible)
        visible[use] = rays.exposed(xyz[use], d[use])
        confidence = (
            visible * ramp((facing - 0.29) / 0.53) * sample(view.confidence, xy)
        )
        location = sample(view.xy, xy) * view.scale
        layers = [view.channels, view.pigment]
        if spectral:
            layers.append(view.redness)
        if pigment is not None:
            if not spectral:
                raise ValueError("Directional detail requires native skin evidence")
            y = np.maximum(pigment @ np.array([0.26, 0.64, 0.10]), 0.02)
            light = sample(view.log_luma, location) - np.log(y)
            skin = (surface.group("hockey_mask") > 0.5) & (
                surface.group("eyelid_keepabove") < 0.5
            )
            support = confidence * skin * sample(view.channels[:, :, 1], location)
            direction = orientation(n @ view.W[:3, :3].T, light, support)
            if axes is not None:
                axes[key] = {
                    "direction": direction.tolist(),
                    "skin": int((support > 0).sum()),
                }
            height = wrinkle_height(view.log_luma, direction)
            lip = (surface.group("lower_lip") > 0.5) & (
                surface.group("skin_exterior") > 0.9
            )
            lips = location[lip & (sample(view.confidence, xy) > 0.12)]
            layers.extend(
                [height, wrinkle_gain(height), lip_furrows(view.log_luma, lips)]
            )
        if regional:
            layers.append(view.spots)
        channels = np.dstack(layers)
        bank.append(
            (
                channels,
                np.column_stack((location, confidence)).astype("f4"),
                view.reliability,
            )
        )
        del view
    return bank


# Luminance is substantially more sensitive to incident light than the
# red/green ratio. Apply a conservative shrinkage to the diffuse terms only.
PIGMENT_GAIN = 0.50
REDNESS_GAIN = 0.68


class FineBands(NamedTuple):
    redness: np.ndarray
    contrast: np.ndarray
    confirmation: np.ndarray
    precise: np.ndarray
    facing: np.ndarray


class CheekBands(NamedTuple):
    support: np.ndarray
    chroma: np.ndarray
    high: np.ndarray


class _CheekAccumulator:
    """Separate repeatable chromatic detail from short directional contrast.

    A single high-scoring frame can supply a sharp geometric signal. Require
    another useful view for any gain, and agreement in sign for compact red
    variation. Keep running first and second extrema in bounded strip memory.
    """

    def __init__(self, template):
        self.score = np.zeros_like(template)
        self.weight = np.zeros_like(template)
        self.weight2 = np.zeros_like(template)
        self.red = np.zeros_like(template)
        self.middle = np.zeros_like(template)
        self.high = np.zeros_like(template)
        self.first = np.zeros((2, len(template)), "f4")
        self.second = np.zeros_like(self.first)

    def add(self, use, best, score, focus, observed):
        self.score[use] = np.maximum(self.score[use], np.minimum(best[use], score))
        self.weight[use] += score
        self.weight2[use] += score**2
        self.red[use] += score * observed[3]
        self.middle[use] += score**2 * (observed[3] - observed[7])
        self.high[use] += focus * (observed[0] - observed[2])
        signed = observed[7] * score * ramp((score - 0.30) / 0.40)
        for k, value in enumerate((signed, -signed)):
            top = self.first[k, use]
            self.second[k, use] = np.maximum(
                self.second[k, use], np.minimum(top, value)
            )
            self.first[k, use] = np.maximum(top, value)

    def finish(self, confidence, mass, trusted):
        red = self.red / np.maximum(self.weight, 1e-14)
        mid = self.middle / np.maximum(self.weight2, 1e-14)
        agreement = self.second[0] - self.second[1]
        return CheekBands(
            ramp((self.score - 0.30) / 0.40),
            confidence * (0.25 * (red - trusted) + 0.10 * mid + 0.17 * agreement),
            confidence * self.high / np.maximum(mass, 1e-14),
        )


def cheek_support(cheek, nose, orbital, lip, wet, second):
    """Limit the multi-view enhancement to the dry, exposed cheek."""
    return cheek * (1 - nose) * (1 - orbital) * (1 - lip) * (1 - wet) * second


def nasal_detail(fine):
    """Recover only compact chromatic spots where round-trip error is small.

    A pore can darken the diffuse term only if it is both redder and darker
    than its local surround. Surface height and pigment stay separate. The
    sign, gain and plausible depth of the recess are authoring priors.
    """
    red, contrast = fine.redness, fine.contrast
    joint = np.minimum(np.maximum(red, 0), np.maximum(-contrast, 0))
    variation = np.clip(2.20 * np.maximum(red, 0.14 * red), -0.024, 0.17)
    absorption = np.minimum(0.115, 1.90 * joint)
    height = (1.36 + 0.80 * (1 - fine.facing)) * contrast - 0.60 * joint
    return variation * fine.confirmation, absorption * fine.confirmation, height


class RegionalDetail(NamedTuple):
    absorption: np.ndarray
    chroma: np.ndarray
    high: np.ndarray
    dry: np.ndarray
    nasal_gate: np.ndarray
    nasal_band: np.ndarray


def regional_channels(observed, cheek, nose, orbital, lip, wet, support):
    """Identical regional corrections for held-view probes and the final bake."""
    fine, skin = observed[7:9]
    nasal_gate = nose * fine.precise
    spots, dark, pores = nasal_detail(fine)
    dry = cheek_support(cheek, nose, orbital, lip, wet, skin.support)
    return RegionalDetail(
        nasal_gate * support * dark,
        support * (nasal_gate * spots + dry * skin.chroma),
        0.70 * dry * skin.high * support,
        dry,
        nasal_gate,
        pores,
    )


def sensor_pigment(observed, wet, lip, support):
    """Resolve the high sensor band separately from unresolved slope.

    The weighted high pass has its low frequencies removed in the source
    camera. Favor the sharpest supported samples at pore scale. Require
    another good view to substantially change the mid band. Attenuate
    positive outliers from specular peaks and keep wet boundaries quiet.
    """
    fine, skin = observed[7:9]
    reliability = support * (1 - wet * 0.82) * (1 - lip * 0.47)
    precise = reliability * fine.precise
    shared = reliability * skin.support
    tone = 1.18 * precise * skin.high + 0.55 * shared * observed[2]
    # The dark tail includes small pigment spots and pores. Saturate both
    # tails smoothly to avoid a hard border at the clipping threshold.
    bound = np.where(tone < 0, 0.26, 0.115)
    dye = bound * np.tanh(tone / bound)
    red = 0.11 * shared * observed[3] + 0.30 * precise * fine.redness
    return dye, 0.088 * np.tanh(red / 0.088)


def photo_detail(bank, ids, bc, *, spectral=False, folds=False, regional=False):
    """Prefer one view for relief, taper near ties, average low pigment bands."""
    best = np.zeros(len(ids), "f4")
    residual = np.zeros_like(best)
    total = np.zeros_like(best)
    leading = np.zeros_like(best)
    tone = np.zeros_like(best)
    if regional:
        if not (spectral and folds):
            raise ValueError("Regional detail requires spectral and fold channels")
        spots, pores, support, anchor = (np.zeros_like(best) for _ in range(4))
        cheeks = _CheekAccumulator(best)
    if spectral:
        chroma, relief, mass = (np.zeros_like(best) for _ in range(3))
        if folds:
            fold = np.zeros((3, len(best)), "f4")
    source = np.zeros(len(ids), "u1")
    for k, (channels, lookup, trust) in enumerate(bank):
        q = interpolate(lookup, ids, bc)
        use = np.flatnonzero(q[:, 2] > 0)
        if not len(use):
            continue
        observed = sample(channels, q[use, :2]).T
        value, weight, pigment = observed[:3]
        score = weight * q[use, 2]
        total[use] += score * trust
        leading[use] = np.maximum(leading[use], score * trust)
        tone[use] += score * trust * pigment
        if spectral:
            chroma[use] += score * trust * observed[3]
            focus = score**9
            relief[use] += focus * value
            mass[use] += focus
            if folds:
                fold[:, use] += focus * observed[4:7]
            if regional:
                # Round-trip error dominates angular preference at pore scale.
                # A sharp tangential view alone cannot unlock these increments.
                precise = score**1.25 * trust**6
                anchor[use] = np.maximum(
                    anchor[use], score * ramp((trust - 0.60) / 0.40)
                )
                spots[use] += precise * observed[7]
                pores[use] += precise * value
                support[use] += precise
                cheeks.add(use, best, score, focus, observed)
        take = score > best[use]
        ix = use[take]
        residual[ix] = value[take]
        source[ix] = k + 1
        best[ix] = score[take]
    # The apparent edge of an oblique highlight can survive a high pass in
    # any one exposure. Reduce diffuse gain when no second camera supports
    # the patch, without gating the strongest view's geometric pore signal.
    confirmation = ramp((total - leading) / 0.27)
    gain = 0.34 + 0.66 * confirmation
    haze = tone / np.maximum(total, 1e-8) * ramp(best / 0.50) * gain
    if spectral:
        # Avoid discontinuities in the derived normal where two adjacent
        # camera confidences exchange rank. Keep the strongest-view index.
        mixed = relief / np.maximum(mass, 1e-14)
        color = chroma / np.maximum(total, 1e-8) * ramp(best / 0.57) * gain
        if folds:
            middle, local, grooves = fold / np.maximum(mass, 1e-14)
            confidence = ramp(best / 0.59)
            bands = (
                mixed * confidence,
                source,
                haze,
                color,
                middle * confidence,
                1 + (local - 1) * confidence,
                grooves * confidence,
            )
            if regional:
                scale = confidence / np.maximum(support, 1e-14)
                fine = FineBands(
                    spots * scale,
                    pores * scale,
                    gain,
                    ramp((anchor - 0.02) / 0.205),
                    ramp((leading - 0.60) / 0.35),
                )
                skin = cheeks.finish(confidence, mass, chroma / np.maximum(total, 1e-8))
                return (*bands, fine, skin)
            return bands
        return mixed * ramp(best / 0.59), source, haze, color
    return (
        residual * ramp(best / 0.59),
        source,
        haze,
    )


def slopes(height, metric, inside):
    fac = np.zeros((*height.shape, 3), "f4")
    fac[:, :, 2] = 1
    dy, dx = np.gradient(height)
    for i in range(0, len(height), 128):
        sl = slice(i, i + 128)
        mask = inside[sl]
        fac[sl][mask] = tangent(dx[sl][mask], dy[sl][mask], metric[sl][mask])
    return fac


def relief_fields(folder):
    result = []
    for name in ("neutral", *ACTIONS):
        with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
            result.extend((f["offset"], f["fine"]))
    return np.column_stack(result).astype("f4")


def _bake_strip(
    surface,
    tile,
    size,
    accelerator,
    metric,
    columns,
    heights,
    bank,
    eye,
    strength,
    span,
    pigment_mode,
    marks=(),
    sensor_detail=False,
):
    """Overlap the UV gutter and filter support, then retain only complete rows."""
    start, stop = span
    gutter = max(8, size // 192)
    halo = gutter + 16
    lo = max(0, start - halo)
    hi = min(size, stop + halo)
    keep = slice(start - lo, stop - lo)
    shape = (hi - lo, size)
    maps = np.zeros((*shape, 7), "f4")
    displacement = np.zeros((*shape, 1 + len(ACTIONS)), "f4")
    dynamic = np.zeros((*shape, 6), "f4") if tile == 1001 else None
    fine = np.zeros(shape, "f4")
    metric_map = np.zeros((*shape, 3), "f4")
    inside = np.zeros(shape, bool)
    winner = np.zeros(shape, "u1")
    for (y, x), ids, bc, index in texels(
        surface, tile, size, start=lo, stop=hi, accelerator=accelerator
    ):
        coords = y - lo, x
        inside[coords] = True
        metric_map[coords] = metric[index]
        values = interpolate(columns[:, :7], ids, bc)
        if eye is not None:
            xyz = interpolate(surface.vertices, ids, bc)
            if tile in (1003, 1005):
                values[:, :3] = eye.wet_white(xyz)
            else:
                values[:, :3] = eye.pigment(xyz, values[:, :3])
        maps[coords] = values
        if tile in (1006, 1007) and columns.shape[1] > 7:
            points = interpolate(surface.vertices, ids, bc)
            enamel = np.clip(interpolate(columns[:, 7], ids, bc), 0, 1)
            micro, ratio, roughness = oral_surface(points, enamel, tile)
            fine[coords] = micro
            displacement[coords[0], coords[1], 0] = micro
            maps[coords[0], coords[1], :3] *= ratio
            maps[coords[0], coords[1], 3] += roughness
        if tile == 1001:
            rows = interpolate(heights, ids, bc)
            spectral = columns.shape[1] > 7 and bool(bank)
            folds = spectral and columns.shape[1] >= 12
            regional = folds and columns.shape[1] >= 16
            observed = photo_detail(
                bank, ids, bc, spectral=spectral, folds=folds, regional=regional
            )
            band, selected, pigment = observed[:3]
            channel = band * values[:, 6] * strength
            # Native log contrast is not a physical height measurement.
            dye = (
                channel * 0.61
                if pigment_mode == "strongest"
                else PIGMENT_GAIN * pigment * values[:, 6]
            )
            if folds:
                zone, cheek, lower = interpolate(columns[:, 9:12], ids, bc).T
            if regional:
                nose, orbital, lip = interpolate(columns[:, 13:16], ids, bc).T
                detail = regional_channels(
                    observed, cheek, nose, orbital, lip, values[:, 5], values[:, 6]
                )
                dye -= detail.absorption
                if sensor_detail:
                    native, red = sensor_pigment(
                        observed, values[:, 5], lip, values[:, 6]
                    )
                    dye += native
                channel += detail.high * strength
            maps[coords[0], coords[1], :3] *= np.exp(dye)[:, None]
            if spectral:
                variation = observed[3] * values[:, 6] * REDNESS_GAIN
                if regional:
                    variation += detail.chroma
                    if sensor_detail:
                        variation += red
                maps[coords[0], coords[1], :3] *= np.exp(
                    variation[:, None] * spectral_direction()
                )
            winner[coords] = selected
            micro = np.clip(channel * 0.069, -0.017, 0.010)
            if columns.shape[1] > 7:
                grain = interpolate(columns[:, 7], ids, bc)
                if folds:
                    modulation = 1 + cheek * (observed[5] - 1)
                    grain *= modulation
                micro = pore_signal(channel, grain)
                if regional:
                    high = pore_signal(
                        detail.nasal_band * strength * values[:, 6], grain
                    )
                    micro += detail.nasal_gate * (high - micro)
                maps[coords[0], coords[1], 3] += 0.042 * np.tanh(-micro / 0.017)
                if folds:
                    fold = observed[4] * zone * modulation
                    if regional:
                        fold *= 1 - 0.55 * detail.dry
                    mid = (fold + observed[6] * lower) * values[:, 6]
                    micro += mid
                    if columns.shape[1] >= 13:
                        # Amplify the observed fine band once, before the
                        # physical slope and variance filters. Leave the
                        # fitted mesh and expression offsets unchanged.
                        roll = interpolate(columns[:, 12], ids, bc)
                        micro *= 1 + 1.32 * roll
                    if regional:
                        # Taper only static photo slopes before variance filtering.
                        # The oracle residual and animated folds remain intact.
                        micro *= 1 - 0.75 * orbital
                    maps[coords[0], coords[1], 3] -= 0.044 * zone
                if marks:
                    close = (columns[:, 8][ids] > 0).any(1)
                    points = interpolate(surface.vertices, ids[close], bc[close])
                    amount = absorption(points, marks)
                    maps[y[close] - lo, x[close], :3] *= np.exp(
                        -amount[:, None] * [1, 1.12, 1.08]
                    )
            fine[coords] = rows[:, 1] + micro
            delta = rows[:, ::2] + rows[:, 1::2]
            delta[:, 0] += micro
            displacement[coords] = delta
            dynamic[coords[0], coords[1], :5] = rows[:, 3::2]
    extend = padding(inside, gutter) if inside.any() else lambda image: image
    extend(maps)
    extend(fine)
    extend(displacement)
    n = slopes(fine, metric_map, inside)
    del metric_map
    extend(n)
    ao = 1 - np.clip((cv2.GaussianBlur(fine, (0, 0), 2.2) - fine) * 6, 0, 0.24)
    rough = variance_roughness(maps[:, :, 3], n[:, :, :2], 0.78).astype("f4")
    response = np.dstack((maps[:, :, 4], rough, ao))
    support = maps[keep, :, 6] * inside[keep]
    result = {
        "albedo": unsigned(encode(maps[keep, :, :3])),
        "response": unsigned(response[keep]),
        "normal": unsigned(n[keep] * 0.5 + 0.5),
        "wet": unsigned(maps[keep, :, 5]),
        "support": unsigned(support),
    }
    if tile == 1001:
        result["photo-index"] = winner[keep].copy()
        extend(dynamic)
        result["creases-A"] = signed(dynamic[keep, :, :3])
        result["creases-B"] = signed(dynamic[keep, :, 3:])
    for i, name in enumerate(("displacement", *ACTIONS)):
        result[name] = signed(displacement[keep, :, i])
    # Fixed-stride samples for summary percentiles; exact counts for coverage.
    use = inside[keep]
    take = use.ravel().copy()
    take[np.arange(len(take)) % 53 != 0] = False
    take = take.reshape(use.shape)
    stats = np.column_stack(
        (
            displacement[keep, :, 0][take],
            np.linalg.norm(n[keep, :, :2][take], axis=1),
            rough[keep][take],
        )
    )
    return (
        result,
        stats,
        int(use.sum()),
        int((support > 0.1).sum()),
        np.bincount(winner[keep][use], minlength=len(bank) + 1),
    )


def bake_tile(
    surface,
    fields,
    heights,
    tile,
    size,
    bank,
    folder,
    *,
    detail_strength=1.0,
    eye=None,
    strip_rows=512,
    pigment_mode="consensus",
    marks=(),
    sensor_detail=False,
):
    """Bound peak memory independently of tile height, including at 8K."""
    from tempfile import TemporaryDirectory

    from .projection import tile_accelerator

    use = surface.quad_udim_tiles == tile
    accelerator = tile_accelerator(surface, tile)
    metric = uv_metric(
        surface.vertices, accelerator[0], split_quads(surface.quad_uvs[use]), size
    )
    columns = np.column_stack(
        [fields[k] for k in ("albedo", "roughness", "specular", "wet", "support")]
    ).astype("f4")
    if tile in (1006, 1007) and "grain" in fields:
        columns = np.column_stack([columns, surface.group("teeth")]).astype("f4")
    if tile == 1001 and "grain" in fields:
        near = np.zeros(len(surface.vertices), bool)
        for mark in marks:
            distance = np.linalg.norm(surface.vertices - mark["xyz"], axis=1)
            near |= distance < 2 * mark["radius_mm"] + 4
        columns = np.column_stack([columns, fields["grain"], near]).astype("f4")
        if "wrinkle" in fields:
            columns = np.column_stack(
                [
                    columns,
                    fields["wrinkle"],
                    fields["cheek"],
                    fields["lip"]
                    * surface.group("lower_lip")
                    * fields.get("furrow", 1),
                    fields["lip_roll"] * fields.get("furrow", 1),
                ]
            ).astype("f4")
            if "orbital" in fields:
                columns = np.column_stack(
                    [columns, fields["nose"], fields["orbital"], fields["lip"]]
                ).astype("f4")
    stats = []
    counts = np.zeros(len(bank) + 1, dtype="int64")
    inside = observed = 0
    layout = {}
    with TemporaryDirectory(prefix="udim-", dir=folder) as tmp:
        for start in range(0, size, strip_rows):
            batch = _bake_strip(
                surface,
                tile,
                size,
                accelerator,
                metric,
                columns,
                heights,
                bank,
                eye,
                detail_strength,
                (start, min(start + strip_rows, size)),
                pigment_mode,
                marks,
                sensor_detail,
            )
            images, summary, n, v, c = batch
            inside += n
            observed += v
            counts += c
            stats.append(summary)
            for name, image in images.items():
                with (Path(tmp) / name).open("ab") as f:
                    image.tofile(f)
                layout[name] = ((size, *image.shape[1:]), image.dtype)
            del image, images, batch
        for name, (shape, dtype) in layout.items():
            pixels = np.memmap(Path(tmp) / name, mode="r", dtype=dtype, shape=shape)
            try:
                write(folder / f"{name}.{tile}.png", pixels)
            finally:
                del pixels
    sample_set = np.vstack(stats)
    if not len(sample_set):
        raise ValueError("Empty UV domain")
    report = {
        "size": size,
        "texels": inside,
        "observed_texels": observed,
        "detail_sources": counts.tolist(),
        "percentile_samples": len(sample_set),
        "relief_mm_p01_p50_p99": np.percentile(sample_set[:, 0], [1, 50, 99]).tolist(),
        "slope_p50_p95": np.percentile(sample_set[:, 1], [50, 95]).tolist(),
        "roughness_p05_p50_p95": np.percentile(sample_set[:, 2], [5, 50, 95]).tolist(),
    }
    print(tile, report, flush=True)
    return report


def bake(
    surface,
    fields,
    relief,
    out,
    skin_size=4096,
    registration=None,
    views=("front", "front-left", "front-right", "left", "right"),
    detail_strength=1.0,
    pigment_mode="consensus",
    tissue=False,
    marks=None,
    regional_detail=False,
    surface_film=False,
    sensor_detail=False,
):
    if (
        skin_size not in (512, 1024, 2048, 4096, 8192)
        or not 0 <= detail_strength <= 2
        or pigment_mode not in {"consensus", "strongest"}
        or len(views) > 16
        or any(not v.replace("-", "").isalnum() for v in views)
    ):
        raise ValueError("Invalid bake size, views or strength")
    if regional_detail and (
        not tissue
        or registration is None
        or pigment_mode != "consensus"
        or len(views) < 2
        or len(set(views)) != len(views)
    ):
        raise ValueError(
            "Regional detail requires tissue, consensus and distinct registered views"
        )
    if sensor_detail and not regional_detail:
        raise ValueError("Sensor detail requires regional skin detail")
    if surface_film and (not tissue or registration is None):
        raise ValueError("Surface film requires the registered tissue pass")
    if not surface_film and (out / "film.npz").exists():
        raise ValueError("Use an empty destination for an atlas without film")
    out.mkdir(exist_ok=True, parents=True)
    s = Surface.load(surface)
    heights = relief_fields(relief)
    with np.load(fields, allow_pickle=False) as data:
        maps = dict(data)
    if marks and not tissue:
        raise ValueError("Pigment features require the tissue pass")
    if tissue:
        maps = tissue_fields(s, maps, regional=regional_detail)
    detected = json.loads(marks.read_text(encoding="utf8"))["marks"] if marks else []
    manifest = {
        "units": "mm",
        "encoding": "(code - 32768) / 8192",
        "tangent": "+U,+V,+N; unresolved residual only",
        "response": ["specular IOR level", "roughness", "micro AO"],
        "creases-A": ["blink", "smile", "frown"],
        "creases-B": ["brow", "jaw", "unused"],
        "details": list(views) if registration else [],
        "detail_strength": detail_strength,
        "pigment_mode": pigment_mode,
        "consensus_log_intensity_gain": PIGMENT_GAIN if registration else 0.0,
        "redness_log_ratio_gain": REDNESS_GAIN if tissue and registration else 0.0,
        "tissue": tissue,
        "regional_detail": regional_detail,
        "lip_profile": "neutral-contact-and-roll" if tissue else None,
        "oral_detail": "authored rest-space microrelief" if tissue else None,
        "pigment_features": len(detected),
        "tiles": {},
    }
    if sensor_detail:
        manifest["sensor_detail"] = "registered high pass and repeated mid band"
    if "furrow" in maps:
        manifest["furrow_gain"] = "bound to lower bank and roll"
    manifest["photometric_directions"] = {}
    if surface_film:
        from .provenance import digest
        from .surface import wet_markers
        from .tissue import lip_film, tear_support

        maps, profile = lip_film(s, maps)
        poles = np.stack([wet_markers(s.vertices, s.tile, k)[:2] for k in (1003, 1005)])
        center, support, medial = tear_support(s.vertices, poles, s.group("skin"))
        np.savez_compressed(
            out / "film.npz",
            profile=profile,
            center=center.astype("f4"),
            support=support.astype("f4"),
            medial=medial.astype("f4"),
        )
        manifest["surface_film"] = {
            "sha256": digest(out / "film.npz"),
            "neutral_sha256": digest(surface),
            "profile": [
                "slope_height_mm",
                "normal_strength",
                "coat_weight",
                "coat_roughness",
            ],
            "sclera_density_exponent": 1.95,
        }
    eyes = {}
    if registration:
        from .iris import eye_charts

        eyes = eye_charts(s, maps, registration, regional=regional_detail)
        for eye in eyes.values():
            eye.surface_film = surface_film
        manifest["eyes"] = {k: v.evidence for k, v in eyes.items()}
        manifest["sclera_coat"] = True
        eyes.update({k + 1: v for k, v in eyes.items()})
    for tile in range(1001, 1008):
        size = (
            skin_size
            if tile == 1001
            else min(skin_size, 2048 if tile == 1006 else 1024)
        )
        bank = (
            photo_bank(
                s,
                registration,
                views,
                spectral=tissue,
                pigment=maps["albedo"] if tissue else None,
                axes=manifest["photometric_directions"],
                regional=regional_detail,
            )
            if tile == 1001 and registration
            else []
        )
        manifest["tiles"][tile] = bake_tile(
            s,
            maps,
            heights,
            tile,
            size,
            bank,
            out,
            detail_strength=detail_strength,
            eye=eyes.get(tile),
            pigment_mode=pigment_mode,
            marks=detected,
            sensor_detail=sensor_detail,
        )
        del bank
    (out / "atlas.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surface", "fields", "relief", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--skin-size", type=int, default=4096)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--tissue", action="store_true")
    parser.add_argument("--regional-detail", action="store_true")
    parser.add_argument("--surface-film", action="store_true")
    parser.add_argument("--sensor-detail", action="store_true")
    parser.add_argument("--marks", type=Path)
    parser.add_argument("--views", nargs="+", default=argparse.SUPPRESS)
    parser.add_argument("--detail-strength", type=float, default=1)
    parser.add_argument(
        "--pigment-mode", choices=("consensus", "strongest"), default="consensus"
    )
    cv2.setNumThreads(4)
    bake(**vars(parser.parse_args()))

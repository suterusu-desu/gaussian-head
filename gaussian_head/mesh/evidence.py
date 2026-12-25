"""Independent donor and withheld photographic detail diagnostics.

Both comparisons are deliberately observational. Registered mesh donors can
disagree in scale or shape. A photographic holdout is excluded from the
fine-band lookup only; the 3DGS has already seen its source orbit.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .photos import Detail
from .projection import Rays, interpolate, ramp
from .surface import Surface, normals, unit


def normal_distance(vertices, direction, donor, limit=25.0):
    """Nearest signed hit in either normal direction. A miss stays missing."""
    if not 0 < limit < 1000 or not np.allclose(
        np.linalg.norm(direction, axis=1), 1.0, atol=0.001
    ):
        raise ValueError("Expected unit normals and a positive search radius")
    values = []
    for sign in (1.0, -1.0):
        hit, _, distance = donor.cast(vertices, direction * sign)
        values.append(
            np.where((hit >= 0) & (distance <= limit), sign * distance, np.inf)
        )
    result = np.where(abs(values[0]) < abs(values[1]), values[0], values[1])
    return np.where(np.isfinite(result), result, np.nan)


def compare_donor(surface, path):
    # The existing wrap uses pupil-centred actor millimetres with +Y up,
    # +Z forward. No alignment is re-optimized against the evaluated result.
    v = surface.vertices
    p = (v - v[surface.group("pupils") > 0.5].mean(0)) * [1, -1, -1]
    normal = normals(p, surface.tri)
    with np.load(path, allow_pickle=False) as data:
        points, tri = data["xyz"], data["tri"]
    rays = Rays(points, tri)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    groups = {}
    for key in (
        "ears",
        "nose_region",
        "left_cheek_region",
        "right_cheek_region",
        "forehead_region",
        "left_temple_region",
        "right_temple_region",
        "skin_exterior",
    ):
        m = (surface.group(key) > 0.5) & (surface.group("skin_exterior") > 0.5)
        delta = normal_distance(p[m], normal[m], rays)
        finite = np.isfinite(delta)
        groups[key] = {
            "samples": int(m.sum()),
            "hits": int(finite.sum()),
            "signed_mm_p10_p50_p90": np.percentile(delta[finite], [10, 50, 90]).tolist()
            if finite.any()
            else None,
            "absolute_mm_median": float(np.median(abs(delta[finite])))
            if finite.any()
            else None,
        }
    return {
        "path": str(path.resolve()),
        "sha256": sha,
        "triangles": len(tri),
        "groups": groups,
    }


def patch_samples(surface, subdivisions=6):
    """Uniform interior lattice over the two visible cheek patches."""
    cheek = np.maximum(
        surface.group("left_cheek_region"), surface.group("right_cheek_region")
    )
    mask = (cheek > 0.40) & (surface.group("skin_exterior") > 0.98)
    tri = surface.tri
    tri = tri[mask[tri].all(1)]
    i, j = np.tril_indices(subdivisions)
    b = np.column_stack((i - j, j, subdivisions - 1 - i))
    b = (b + 1 / 3) / subdivisions
    bc = np.tile(b, (len(tri), 1))
    indices = np.repeat(tri, len(b), axis=0)
    points = interpolate(surface.vertices, indices, bc)
    n = unit(interpolate(normals(surface.vertices, surface.tri), indices, bc))
    return points, n, indices, bc


def band_stats(prediction, target, weight):
    if (
        prediction.shape != target.shape
        or weight.shape != target.shape
        or np.any(weight < 0)
        or not np.isfinite([prediction, target, weight]).all()
        or weight.sum() <= 0
    ):
        raise ValueError("Invalid support for held band")
    norm = weight / weight.sum()

    def average(x):
        return float(norm @ x)

    def rms(x):
        return max(0, average(x * x)) ** 0.5

    p = prediction - average(prediction)
    t = target - average(target)
    return {
        "rmse": rms(prediction - target),
        "contrast": rms(p),
        "target_contrast": rms(t),
        "correlation": average(p * t) / max(1e-12, rms(p) * rms(t)),
    }


def holdout(surface, registration, fields, strength, *, regional=False):
    from .bake import (
        PIGMENT_GAIN,
        REDNESS_GAIN,
        photo_bank,
        photo_detail,
        regional_channels,
    )
    from .tissue import tissue_fields

    points, n, ids, bc = patch_samples(surface)
    rays = Rays(surface.vertices, surface.tri)
    with np.load(fields, allow_pickle=False) as z:
        mask = interpolate(z["support"], ids, bc)
        if regional:
            maps = tissue_fields(surface, dict(z), regional=True)
            masks = [
                interpolate(maps[key], ids, bc)
                for key in ("cheek", "nose", "orbital", "lip", "wet", "support")
            ]
    names = ("front", "front-left", "front-right", "left", "right")
    bands = np.zeros((len(names), len(points)), "f4")
    weights = np.zeros_like(bands)
    chroma = np.zeros_like(bands)
    for i, name in enumerate(names):
        photo = Detail(registration, name, spectral=True)
        use, signal, w, redness = photo.observe(points, n, rays)
        bands[i, use] = signal
        weights[i, use] = w
        chroma[i, use] = redness
        del photo
    results = {}
    bank = photo_bank(
        surface,
        registration,
        names,
        spectral=True,
        pigment=maps["albedo"] if regional else None,
        regional=regional,
    )
    for name in names:
        hold = names.index(name)
        confidence = weights[hold]
        score = weights.copy()
        score[hold] = 0
        best = score.argmax(0)
        cols = np.arange(len(best))
        chosen = score[best, cols]
        valid = (confidence > 0.30) & (chosen > 0.30) & (mask > 0.7)
        if valid.sum() < 100:
            raise ValueError(f"Inadequate two-view cheek support for {name}")
        scale = mask * ramp(chosen / 0.59)
        predicted = (bands[best, cols] * scale)[valid]
        weight = confidence[valid] * chosen[valid]
        target = bands[hold, valid]
        remaining = [p for i, p in enumerate(bank) if i != hold]
        exact, _, filtered = photo_detail(remaining, ids[valid], bc[valid])
        observed = photo_detail(
            remaining,
            ids[valid],
            bc[valid],
            spectral=True,
            folds=regional,
            regional=regional,
        )
        tint = observed[3]
        color = chroma[hold, valid]
        results[name] = {
            "count": int(valid.sum()),
            "sample_count": len(points),
            "cameras": {k: int((best[valid] == i).sum()) for i, k in enumerate(names)},
            "no_native": band_stats(np.zeros_like(predicted), target, weight),
            "unit_gain": band_stats(predicted * 0.61, target, weight),
            "chosen_gain": band_stats(predicted * 0.61 * strength, target, weight),
            "bake_strongest": band_stats(
                exact * 0.61 * strength * mask[valid], target, weight
            ),
            "unscaled_consensus": band_stats(filtered * mask[valid], target, weight),
            "bake_consensus": band_stats(
                PIGMENT_GAIN * filtered * mask[valid], target, weight
            ),
            "no_redness": band_stats(np.zeros_like(color), color, weight),
            "bake_redness": band_stats(
                REDNESS_GAIN * tint * mask[valid], color, weight
            ),
        }
        if regional:
            detail = regional_channels(observed, *(data[valid] for data in masks))
            results[name].update(
                regional_consensus=band_stats(
                    PIGMENT_GAIN * filtered * mask[valid] - detail.absorption,
                    target,
                    weight,
                ),
                regional_redness=band_stats(
                    tint * mask[valid] * REDNESS_GAIN + detail.chroma, color, weight
                ),
                enhanced_samples=int((detail.dry > 0).sum()),
            )
    return {
        "regional_detail": regional,
        "scope": (
            "Each view excluded from its own detail prediction only. Fixed fit, "
            "registration and support. Log intensity and log R/G bands at common "
            "barycentric samples before shading. The achromatic and red components "
            "are tested separately. No claim of independent validation."
        ),
        "strongest_log_band_gain": 0.61 * strength,
        "consensus_log_intensity_gain": PIGMENT_GAIN,
        "redness_log_ratio_gain": REDNESS_GAIN,
        "results": results,
    }


def gradient_test(irradiance, luma):
    """OLS with intercept. A constant exposure cannot affect the result."""
    x, y = np.asarray(irradiance, float), np.asarray(luma, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or len(x) < 32
        or not np.isfinite([x, y]).all()
        or np.any(y <= 0)
        or x.std() < 1e-6
    ):
        raise ValueError("Invalid lighting regression")
    x = x - x.mean()
    y = np.log(y)
    y -= y.mean()
    slope = (x @ y) / (x @ x)
    return {
        "slope": float(slope),
        "log_rms": float(y.std()),
        "correlation": float(slope * x.std() / y.std()) if y.std() > 1e-8 else None,
    }


def retained_light(surface, fields, observations, atlas):
    """Trace the actual encoded albedo through to pre-bake material measurements.

    This is a sensitivity check against the same broad fitted lighting basis.
    It cannot identify coincident pigment variation or the true source light.
    Average multiple seam samples per vertex instead of weighting them twice.
    """
    from .deform import digest
    from .materials import LUMA, linear
    from .projection import sample

    with (
        np.load(fields, allow_pickle=False) as f,
        np.load(observations, allow_pickle=False) as o,
    ):
        allowed = (f["support"] > 0.9) & (o["mass"] > 1.3) & (surface.tile == 1001)
        for key in ("lip", "brow", "lid", "lash"):
            allowed &= o[key] < 0.1
        raw = o["observed"] @ LUMA
        base = f["albedo"] @ LUMA
        lighting = f["illumination"]
    path = atlas / "albedo.1001.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if (
        image is None
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint16
    ):
        raise ValueError("Expected RGB16 skin atlas")
    hits = allowed[surface.quads]
    ids = surface.quads[hits]
    xy = surface.quad_uvs[hits].copy()
    xy[:, 1] = 1 - xy[:, 1]
    measured = sample(image, xy * image.shape[1::-1])[:, ::-1]
    values = linear(measured.astype("f4") / 65535) @ LUMA
    n = len(surface.vertices)
    final = np.bincount(ids, weights=values, minlength=n) / np.maximum(
        1, np.bincount(ids, minlength=n)
    )
    if not np.all(final[allowed] > 0):
        raise ValueError("Missing pigment samples")
    result = {}
    for name in (
        "exterior",
        "left_cheek_region",
        "right_cheek_region",
        "nose_region",
        "forehead_region",
    ):
        mask = allowed if name == "exterior" else allowed & (surface.group(name) > 0.5)
        if not mask.sum() >= 32:
            result[name] = {"samples": int(mask.sum())}
            continue
        x = lighting[mask]
        channel = final[mask]
        before = gradient_test(x, raw[mask])
        after = gradient_test(x, channel)
        seeded = gradient_test(x, channel * np.exp(0.25 * x))
        if abs((seeded["slope"] - after["slope"]) - 0.25) > 1e-5:
            raise ValueError("Lighting sensitivity control failed")
        result[name] = {
            "samples": int(mask.sum()),
            "source": before,
            "before_bake": gradient_test(x, base[mask]),
            "atlas": after,
            "control_plus_quarter_light": seeded,
        }
    return {
        "zones": result,
        "albedo_sha256": digest(path),
        "scope": "OLS of log luminance against fitted log irradiance at common supported vertices. "
        "Source is the robustly aggregated oracle signal. The control reinjects one quarter "
        "of the fitted directional term in memory. An internal diagnostic, not independent photometry.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surface", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--donors", nargs="+", type=Path)
    p.add_argument("--registration", type=Path)
    p.add_argument("--fields", type=Path)
    p.add_argument("--observations", type=Path)
    p.add_argument("--atlas", type=Path)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--regional-detail", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(2)
    surface = Surface.load(args.surface)
    args.output.mkdir(exist_ok=True, parents=True)

    def save(name, data):
        (args.output / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf8"
        )

    if args.donors:
        save(
            "donors", {path.stem: compare_donor(surface, path) for path in args.donors}
        )
    if args.regional_detail and not args.registration:
        p.error("--regional-detail requires --registration")
    if args.registration:
        if not args.fields:
            p.error("--registration requires --fields")
        save(
            "holdout",
            holdout(
                surface,
                args.registration,
                args.fields,
                args.strength,
                regional=args.regional_detail,
            ),
        )
    if args.atlas:
        if not args.fields or not args.observations:
            p.error("--atlas requires --fields and --observations")
        save(
            "illumination",
            retained_light(surface, args.fields, args.observations, args.atlas),
        )


if __name__ == "__main__":
    main()

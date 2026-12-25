"""Separate broad lighting, angular variation and measured chromatic structure.

The input is unpolarized. Absolute exposure and roughness are underdetermined.
Store support and prior use independently of the artist-facing maps.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .measure import load_samples
from .projection import ramp
from .relief import neighborhood, relax, weighted_median
from .surface import Surface, normals, unit

LUMA = np.array([0.2126, 0.7152, 0.0722], "f4")


def linear(x):
    rgb = np.clip(np.asarray(x, "f4"), 0, 1)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def encode(x):
    rgb = np.clip(np.asarray(x, "f4"), 0, 1)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


def illumination_fit(normal, points, rgb, weights):
    """Robust low-order log irradiance, fitted only on exposed skin patches."""
    if np.count_nonzero(weights > 0) < 32:
        raise ValueError("Too little visible skin to separate illumination")
    x, y, z = normal.T
    xyz = (points - np.average(points, axis=0, weights=weights)) / 100
    basis = np.column_stack(
        (
            np.ones(len(x)),
            x,
            y,
            z,
            x * y,
            y * z,
            z * x,
            x * x - y * y,
            3 * z * z - 1,
            xyz,
        )
    ).astype("f4")
    keep = weights > 0
    A = basis[keep].astype(float)
    # Prevent directional terms from running away in underrepresented views.
    ridge = np.diag(
        [0, 0.009, 0.009, 0.008, 0.025, 0.025, 0.025, 0.025, 0.025, 0.028, 0.028, 0.028]
    )
    ridge *= weights.sum()
    target = np.log(np.maximum(rgb[keep] @ LUMA, 0.005))
    w = weights[keep].copy()
    for _ in range(6):
        atw = A.T * w
        coeff = np.linalg.solve(atw @ A + ridge, atw @ target)
        err = target - A @ coeff
        w = weights[keep] / (1 + (err / 0.19) ** 2)
    fit = basis @ coeff
    reference = np.average(fit[keep], weights=w)
    return np.clip(fit - reference, -0.88, 0.78).astype("f4"), coeff


def observations(surface, directory):
    count = len(surface.vertices)
    data = load_samples(
        directory,
        count,
        ("view", "spread", "dc", "diffuse", "brow", "lash", "lip", "lid"),
    )
    visible = data["view"]
    # The reference renderer assigns pinna splats to its broad hair layer.
    # Re-admit only projected *ear* vertices with chromatic skin evidence.
    # Keep these observations separate from the depth confidence path.
    pinna = surface.group("ears") > 0.02
    colors = data["diffuse"][pinna]
    skin = ramp((colors[:, :, 0] - colors[:, :, 2] - 0.045) / 0.095) * ramp(
        (colors[:, :, 0] - 0.18) / 0.18
    )
    ear_weight = skin / (1 + (data["spread"][pinna] / 7) ** 2)
    visible[pinna] = np.maximum(visible[pinna], ear_weight)
    output = np.zeros((count, 3), "f4")
    sparkle = np.zeros(count, "f4")
    for start in range(0, count, 8192):
        region = slice(start, start + 8192)
        w = visible[region]
        dc = linear(data["dc"][region])
        diffuse = linear(data["diffuse"][region])
        color = 0.64 * dc + 0.36 * diffuse
        tone = np.log(np.maximum(color @ LUMA, 0.005))
        center = weighted_median(tone, w)
        residual = tone - center[:, None]
        # Downweight bright view-specific lobes more than diffuse variations.
        weight = w / (1 + (residual / np.where(residual > 0, 0.16, 0.28)) ** 2)
        output[region] = np.einsum("ij,ijc->ic", weight, color) / np.maximum(
            weight.sum(1)[:, None], 1e-6
        )
        upper = np.maximum((diffuse - dc) @ LUMA, 0)
        sparkle[region] = np.sqrt((upper**2 * w).sum(1) / np.maximum(w.sum(1), 1e-6))
    mass = visible.sum(1)
    masks = {
        k: (data[k] * visible).sum(1) / np.maximum(mass, 1e-6)
        for k in ("lip", "lid", "brow", "lash")
    }
    return {"observed": output, "mass": mass, "variation": sparkle, **masks}


def _blend(a, b, weight):
    return a + (b - a) * weight[..., None]


def skin_material(surface, obs):
    g = surface.group
    adj = neighborhood(surface)
    normal = unit(relax(normals(surface.vertices, surface.tri), adj, 20))
    source = obs["observed"]
    weight = ramp((obs["mass"] - 0.025) / 1.35)
    face = g("hockey_mask") > 0.35
    lip = relax(
        np.maximum(obs["lip"], np.maximum(g("upper_lip"), g("lower_lip")) * 0.75),
        adj,
        2,
    )
    eye = np.maximum(g("eyelid_keepabove"), g("eye_sockets"))
    brow = obs["brow"]
    lash = obs["lash"]
    nose = g("nose_region")
    ears = g("ears")
    fit = (
        weight
        * face
        * (1 - brow)
        * (1 - lip)
        * (1 - eye)
        * ramp((source[:, 0] - 0.14) / 0.13)
    )
    fit *= ramp((0.78 - source[:, 0]) / 0.16)
    shading, coeff = illumination_fit(normal, surface.vertices, source, fit)
    clean = source * np.exp(-shading[:, None])
    pool = fit > 0.55
    if not pool.any():
        raise ValueError("No unoccluded skin samples")
    reference = np.median(clean[pool], axis=0)
    reference_y = float(reference @ LUMA)
    # Exposure convention. The light level in a display-referred input is unknown.
    exposure = 0.255 / max(0.03, reference_y)
    reference *= exposure
    clean *= exposure
    # Local residual in log luminance. Reject the dark side of a deep crease
    # and low-chroma specular outliers without erasing moles and fine dye.
    tone = np.log(np.maximum(clean @ LUMA, 0.003) / 0.255)
    low = relax(tone * weight, adj, 44) / np.maximum(0.04, relax(weight, adj, 44))
    chroma = clean / np.maximum(0.009, (clean @ LUMA)[:, None])
    saturation = ramp((clean[:, 0] - clean[:, 2]) / 0.082)
    chroma = _blend(reference / 0.255, chroma, 0.82 * saturation + 0.13)
    chroma = np.clip(chroma, 0.32, 2.0)
    detail = np.clip(tone - low, -0.65, 0.27)
    darkness = np.maximum.reduce(
        [lip, eye * 0.54, brow * 0.42, lash * 0.6, ears * 0.26]
    )
    value = 0.22 * low + 0.62 * darkness * np.minimum(0, low)
    value = np.clip(value, -0.31 - 0.95 * darkness, 0.19)
    pigment = chroma * (0.255 * np.exp(value + detail * 0.89))[:, None]
    # Restore the skin under explicit filaments. No dark line for a lash shadow.
    pigment = _blend(
        pigment, reference, np.maximum(0.63 * brow, 0.58 * lash) * ramp(-tone / 0.6)
    )
    stable = ramp((source[:, 0] - 0.014) / 0.075)
    boundary = relax(weight, adj, 26)
    confidence = weight * stable * g("skin_exterior") * ramp(boundary / 0.61)
    # Suppress residual umbra directly under hair and overexposed ears. A
    # dark occluder is neither a follicle nor a dark skin pigment observation.
    keep = np.maximum.reduce([lip, eye, ears, nose, 0.8 * g("chin_region")])
    # Reject the boundary of a dark occluder together with the dark sample.
    # A soft maximum protects real isolated pigment inside well-observed skin.
    dropout = relax((1 - ramp((tone + 0.94) / 0.66)) * ramp(weight / 0.3), adj, 26)
    contested = np.maximum(
        1 - ramp((boundary - 0.36) / 0.53), ramp((dropout - 0.12) / 0.44)
    )
    confidence *= 1 - (1 - ramp((tone + 1.03) / 0.88)) * (1 - keep) * np.maximum(
        0.36, contested
    )
    confidence *= 1 - ramp((dropout - 0.17) / 0.39) * (1 - keep)
    confidence *= 1 - 0.94 * ramp((tone - 0.50) / 0.6) * (1 - eye) * (1 - lip)
    pigment = _blend(pigment, reference * [1.0, 0.93, 0.9], ears * 0.45)
    # Harmonic continuation is area-limited by semantic priors. Unseen areas
    # are explicitly marked by the native support channel in the bake.
    tissue = np.broadcast_to(reference, pigment.shape).copy()
    for channel, group in ((lip, lip > 0.6), (ears, ears > 0.6), (eye, eye > 0.7)):
        select = group & (weight > 0.6) & (source[:, 0] > 0.03)
        if select.any():
            tissue = _blend(tissue, np.median(pigment[select], axis=0), channel)
    albedo = _blend(tissue, pigment, confidence)
    for _ in range(20):
        albedo = _blend(0.97 * (adj @ albedo) + 0.03 * tissue, pigment, confidence)
    socket = np.maximum(g("eye_sockets"), g("mouth_sock"))
    albedo = _blend(albedo, reference * [0.41, 0.20, 0.22], socket)
    margin = np.maximum(g("eyelid_thickness"), g("eyelid_shrinkwrap"))
    meniscus = np.maximum(margin, np.clip(1.65 * relax(margin, adj, 5), 0, 1))
    albedo = _blend(albedo, reference * [0.98, 0.58, 0.68], 0.53 * meniscus)
    albedo = _blend(albedo, reference * [0.94, 0.62, 0.67], 0.19 * lip)
    oil = relax(ramp(obs["variation"] / 0.09) * weight, adj, 12)
    oil = np.clip(0.43 * oil + 0.48 * nose + 0.14 * g("forehead_region"), 0, 1)
    wet = np.maximum(0.67 * lip, meniscus)
    roughness = np.clip(
        0.485 - 0.126 * oil - 0.12 * lip - 0.065 * eye - 0.235 * meniscus, 0.10, 0.60
    )
    roughness = np.maximum(roughness, 0.355 * lip)
    specular = np.clip(0.34 + 0.13 * oil + 0.19 * wet + 0.06 * eye, 0.23, 0.65)
    return {
        "albedo": albedo.astype("f4"),
        "roughness": roughness.astype("f4"),
        "specular": specular.astype("f4"),
        "wet": wet.astype("f4"),
        "support": confidence.astype("f4"),
        "illumination": shading,
        "lip": lip,
        "oil": oil,
    }, {
        "irradiance_coefficients": coeff.tolist(),
        "exposure_multiplier": exposure,
        "measured_skin_rgb": reference.tolist(),
        "regression_samples": int(pool.sum()),
        "ear_samples": int(((ears > 0.5) & (confidence > 0.35)).sum()),
    }


def scattered(points, locations, values, confidence, radius, *, neighbors=8):
    """Interpolate distinct calibrated fields with spatial and confidence gates."""
    if not len(locations) or radius <= 0:
        raise ValueError("Empty calibrated pigment or invalid radius")
    tree = cKDTree(locations)
    distance, index = tree.query(points, k=min(neighbors, len(locations)), workers=3)
    if distance.ndim == 1:
        distance, index = distance[:, None], index[:, None]
    weight = (0.025 + confidence[index]) / (1 + (distance / radius) ** 2) ** 2
    value = np.einsum("ij,ijc->ic", weight, values[index]) / np.maximum(
        1e-12, weight.sum(1)[:, None]
    )
    return value, ramp(1 - distance[:, 0] / (4 * radius))


def internal_material(surface, fields, calibration):
    g = surface.group
    v = surface.vertices
    tiles = surface.tile
    part = calibration["part"]
    x = calibration["x"]
    color = linear(calibration["pigment"])
    support = calibration["weight"]
    iris = calibration["iris"]
    metrics = {}
    for tile in range(1002, 1008):
        sel = tiles == tile
        if not sel.any():
            raise ValueError(f"Missing optical or oral tile {tile}")
        if tile in (1003, 1005):
            # This sheet transmits and refracts. Pigment belongs to the interior.
            fields["albedo"][sel] = 1
            fields["specular"][sel] = 0.5
            fields["roughness"][sel] = 0.036 - 0.024 * g("corneas")[sel]
            fields["wet"][sel] = 1
            continue
        if tile in (1002, 1004):
            use = (part == 6) & (support > 0.025)
            # The data contain de-glinted iris and sclera measurements. Keep
            # separate kernels either side of the limbus, including on lid-covered UVs.
            dark = use & (iris > 0.65)
            white = use & (iris < 0.25)
            stroma, ic = scattered(v[sel], x[dark], color[dark], support[dark], 0.28)
            sclera, wc = scattered(v[sel], x[white], color[white], support[white], 0.65)
            sclera = _blend(np.median(color[white], axis=0), sclera, 0.73 * wc)
            sclera = np.clip(sclera, 0.19, 0.72)
            stroma = np.clip(stroma, 0.002, 0.07)
            pupil = g("pupils")[sel]
            ring = np.maximum(g("irises")[sel], pupil)
            ink = _blend(stroma, np.quantile(color[dark], 0.02, axis=0), pupil * 0.9)
            albedo = _blend(sclera, ink, ramp((ring - 0.025) / 0.40))
            valid = (1 - ring) * wc + ring * ic
            fields["roughness"][sel] = 0.39
            fields["specular"][sel] = 0
        elif tile == 1006:
            enamel = calibration["enamel"] & (support > 0.15)
            crown, ec = scattered(
                v[sel], x[enamel], color[enamel], support[enamel], 0.7
            )
            crown = _blend(np.median(color[enamel], axis=0), crown, 0.7 * ec)
            gums = ((part == 9) | (part == 10)) & ~calibration["enamel"]
            dc = linear(calibration["dc"])
            gums &= (dc[:, 0] > 0.12) & (dc[:, 0] > dc[:, 1] * 1.5)
            gingiva = (
                np.median(dc[gums], axis=0)
                if gums.any()
                else np.median(color[part == 11], axis=0)
            )
            blend = ramp((g("teeth")[sel] - 0.17) / 0.58)
            albedo = _blend(gingiva, crown, blend)
            valid = ec * blend
            fields["roughness"][sel] = 0.34 - 0.085 * blend
            fields["specular"][sel] = 0.48
            metrics["gingival_prior_samples"] = int(gums.sum())
        else:
            tissue = (part == 11) & (support > 0.18)
            wet, valid = scattered(
                v[sel], x[tissue], color[tissue], support[tissue], 0.85
            )
            albedo = _blend(np.median(color[tissue], axis=0), wet, 0.55 * valid)
            fields["roughness"][sel] = 0.29
            fields["specular"][sel] = 0.46
        metrics[str(tile)] = {
            "observed": int((valid > 0.15).sum()),
            "total": int(sel.sum()),
        }
        fields["albedo"][sel] = albedo
        fields["support"][sel] = valid
        fields["wet"][sel] = 0
    return metrics


def build(surface, samples, material, out):
    out.mkdir(parents=True, exist_ok=True)
    source = observations(surface, samples)
    np.savez(out / "observations.npz", **source)
    fields, metrics = skin_material(surface, source)
    with np.load(material, allow_pickle=False) as z:
        metrics["oral_ocular"] = internal_material(surface, fields, dict(z))
    if not all(np.isfinite(v).all() for v in fields.values()):
        raise ValueError("Nonfinite reflectance")
    np.savez(out / "fields.npz", **fields)
    (out / "materials.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
    )
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("surface", "samples", "material", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    build(Surface.load(args.surface), args.samples, args.material, args.out)

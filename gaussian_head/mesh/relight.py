"""Check a real two-light Cycles intervention in linear and display space."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .lighting import validate_lights
from .materials import LUMA
from .projection import Rays, interpolate
from .provenance import digest, verify_exposure
from .studio import camera_matrix
from .surface import Surface


def validate_pair(a, b):
    for key in (
        "view",
        "pose",
        "projection",
        "actor_to_world",
        "pixels",
        "crop",
        "samples",
        "seed",
        "denoise",
        "ev",
        "look",
        "scalp",
        "passes",
        "curves",
        "materials",
        "maps",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Key pair differs in {key}")
    if a["lighting"] != "left" or b["lighting"] != "right" or not a["passes"]:
        raise ValueError("Expected two separate key renders with passes")
    la, lb = (d["lights"] for d in (a, b))
    for key in (
        "source",
        "blend_sha256",
        "inputs_sha256",
        "neutral_sha256",
        "illumination",
        "camera_world",
        "camera_span",
        "transform",
        "frame",
    ):
        if not a.get(key) or a[key] != b.get(key):
            raise ValueError(f"Missing or different {key} in key pair")
    if len(a["illumination"]) != 1:
        raise ValueError("Expected one emitter")
    if (
        len(la) != 1
        or len(lb) != 1
        or set(la) != {"Reversed key"}
        or set(lb) != {"Reversed key"}
    ):
        raise ValueError("Additional light in reversal")
    x, y = la["Reversed key"], next(iter(lb.values()))
    if (
        x[0][1] >= 0
        or x[1] <= 0
        or x[1] != y[1]
        or not np.allclose(np.asarray(x[0]) * [1, -1, 1], y[0])
    ):
        raise ValueError("Lamp poses or energies disagree")


def read_passes(path):
    """Read Blender multipart EXR files, retaining scene-linear energy."""
    import OpenEXR

    data = {}
    with OpenEXR.File(str(path)) as file:
        for i, part in enumerate(file.parts):
            prefix = part.name().split(".", 1)[-1]
            if prefix not in {
                "Pigment",
                "Glossy Direct",
                "Glossy Color",
                "Diffuse Direct",
                "Response",
            }:
                continue
            channels = file.channels(i)
            pixels = next(iter(channels.values())).pixels
            if not np.isfinite(pixels).all():
                raise ValueError("Nonfinite Cycles pass")
            if prefix == "Pigment":
                data["pigment"] = pixels[:, :, :3].astype("f4")
            elif prefix == "Response":
                data["roughness"] = pixels.astype("f4")
            elif prefix == "Diffuse Direct":
                data["direct"] = pixels[:, :, :3].astype("f4") @ LUMA
            else:
                data[prefix] = pixels[:, :, :3].astype("f4")
    data["specular"] = (data.pop("Glossy Direct") * data.pop("Glossy Color")) @ LUMA
    rgb = cv2.imread(str(path.with_suffix(".png")))
    if rgb is None or rgb.shape[:2] != data["direct"].shape:
        raise ValueError("Native output missing or at a different resolution")
    data["display"] = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype("f4") / 255
    return data


def sensor_groups(surface, receipt, groups):
    """Orthographic centre samples on the exact posed topology, independent of light."""
    v = surface.vertices
    tri = surface.tri
    rays = Rays(v, tri)
    mask = np.column_stack([surface.group(k) for k in groups])
    width, height = receipt["pixels"]
    x0, y0, x1, y1 = receipt["crop"] or (0, 0, width, height)
    camera = receipt["projection"]
    to_actor = np.linalg.inv(
        np.reshape(receipt["actor_to_world"], (4, 4))
    ) @ camera_matrix(camera)
    direction = -to_actor[:3, 2] / np.linalg.norm(to_actor[:3, 2])
    if width != height:
        raise ValueError("Only square ortho sensors are supported")
    result = np.zeros((y1 - y0, x1 - x0, len(groups)), bool)
    for start in range(y0, y1, 64):
        y, x = np.mgrid[start : min(start + 64, y1), x0:x1]
        xy = (
            np.column_stack(
                ((x.ravel() + 0.5) / width - 0.5, 0.5 - (y.ravel() + 0.5) / height)
            )
            * camera["span"]
        )
        pos = xy @ to_actor[:3, :2].T + to_actor[:3, 3]
        ids, bc, _ = rays.cast(pos, np.broadcast_to(direction, pos.shape))
        g = interpolate(mask, tri[ids], bc) > 0.55
        g[ids < 0] = False
        result[start - y0 : start - y0 + len(x)] = g.reshape(*x.shape, len(groups))
    return {name: result[:, :, i] for i, name in enumerate(groups)}


def texture_band(display, size):
    """Display log contrast at a fixed fraction of the full sensor width."""
    tone = np.log(np.maximum(0.045, display))
    a = cv2.GaussianBlur(tone, (0, 0), 0.9 * size / 4096)
    b = cv2.GaussianBlur(tone, (0, 0), 6.0 * size / 4096)
    return a - b


def statistics(mask, values):
    if mask.sum() < 30:
        raise ValueError("Insufficient common cheek support")
    return {k: float(np.mean(v[mask])) for k, v in values.items()}


def measure(left, right, groups, size):
    on_skin = np.minimum(left["pigment"] @ LUMA, right["pigment"] @ LUMA) > 0.045
    cheeks = []
    result = {}
    for name, side in (
        ("right_cheek_region", "screen_left"),
        ("left_cheek_region", "screen_right"),
    ):
        ok = groups[name] & on_skin
        cheeks.append(ok)
        result[side] = {"samples": int(ok.sum())}
        for light, data in (("left", left), ("right", right)):
            fields = {
                k: data[k] for k in ("display", "direct", "specular", "roughness")
            }
            fields["pigment_luma"] = data["pigment"] @ LUMA
            result[side][light] = statistics(ok, fields)
    use = cheeks[0] | cheeks[1]
    pigment = abs(left["pigment"][use] - right["pigment"][use])
    response = abs(left["roughness"][use] - right["roughness"][use])

    def difference(key, light):
        return result["screen_left"][light][key] - result["screen_right"][light][key]

    report = {
        "regions": result,
        "pigment_mae": float(pigment.mean()),
        "pigment_p99": float(np.percentile(pigment, 99)),
        "roughness_mae": float(response.mean()),
        "display_cheek_band_rms": {},
        "scope": "Shared cheek projection. Light response and pigment invariance cannot certify the absence of baked light.",
    }
    for key in ("display", "direct", "specular"):
        values = [difference(key, lamp) for lamp in ("left", "right")]
        report[key] = {
            "left_minus_right": values,
            "reversed": bool(values[0] > 0 and values[1] < 0),
        }
    for name, view in (("left", left), ("right", right)):
        band = texture_band(view["display"], size)
        report["display_cheek_band_rms"][name] = float(np.sqrt(np.mean(band[use] ** 2)))
    # A signed log-ratio reveals a possible retained light gradient in the
    # unlit pigment. Anatomical variation and hair shadows can also correlate.
    signed = np.log((left["direct"][use] + 0.05) / (right["direct"][use] + 0.05))
    dye = np.log(np.maximum(left["pigment"][use] @ LUMA, 0.02))
    report["pigment_vs_key_log_ratio_correlation"] = (
        float(np.corrcoef(dye, signed)[0, 1])
        if dye.std() > 1e-6 and signed.std() > 1e-6
        else None
    )
    return report


def measure_direction(mask, left, right):
    """Where does specular energy move under a reflected lamp?

    Integrate with the same anatomical support. Report the signed first
    moment and both extreme tails. Pigment variation is an independent axis.
    """
    if mask.ndim != 2 or mask.sum() < 30:
        raise ValueError("Insufficient highlight samples")
    y, x = np.nonzero(mask)
    centers = []
    maps = []
    for image in (left, right):
        if image.shape != mask.shape or not np.isfinite(image[mask]).all():
            raise ValueError("Invalid highlight pass")
        w = np.maximum(image[mask].astype(float), 0)
        if w.sum() <= 0:
            raise ValueError("Dark highlight pass")
        centers.append([float(np.average(t + 0.5, weights=w)) for t in (x, y)])
        maps.append(w >= np.quantile(w, 0.99))
    return {
        "centroid_px": centers,
        "travel_px": centers[1][0] - centers[0][0],
        "top_percent_iou": float((maps[0] & maps[1]).sum() / (maps[0] | maps[1]).sum()),
    }


def publish(paths, data, groups, result, folder):
    """Preserve the native RGB exposures and label all derived pass views."""
    from PIL import Image

    from .materials import encode
    from .plates import WINDOWS, open_rgb, save_row

    shape = data[0]["display"].shape
    labels = [
        ("01   /   LEFT KEY", "Light from left", "38 W   /   Cycles"),
        ("02   /   RIGHT KEY", "Light from right", "38 W   /   Cycles"),
    ]
    active = groups["left_cheek_region"] | groups["right_cheek_region"]
    for f in data:
        active &= (f["pigment"] @ LUMA) > 0.045
    result["glossy_motion"] = measure_direction(active, *(d["specular"] for d in data))
    result["input_sha256"] = {
        q.name: digest(q)
        for p in paths
        for q in (p.with_suffix(s) for s in (".exr", ".png", ".json"))
    }
    photos = [open_rgb(path.with_suffix(".png"), shape[::-1]) for path in paths]
    rows = {"beauty": save_row(photos, labels, folder, "beauty", preview_width=960)}
    if shape == (4096, 4096):
        for part in ("cheek-nose", "eye-lids", "vermilion"):
            box = WINDOWS["front"][part]
            rows[part] = {
                "box": box,
                **save_row([p.crop(box) for p in photos], labels, folder, part),
            }
    del photos
    # Same visualization transfer on the two exposures. Native EXRs retain
    # radiances above display white and all non-skin light paths.
    for key, caption in (
        ("direct", "Diffuse direct"),
        ("specular", "Glossy direct"),
        ("pigment", "Pigment"),
        ("roughness", "Roughness"),
    ):
        energy = key in ("direct", "specular")
        scale = 1.0
        if energy:
            scale = float(max(np.quantile(d[key][active], 0.997) for d in data))
            if scale <= 0:
                raise ValueError("No key signal on skin")
        views = []
        for d in data:
            signal = d[key]
            if signal.ndim == 3:
                # Avoid a full-frame float allocation at portrait resolution.
                display = np.empty(signal.shape, "u1")
                for i in range(0, len(display), 128):
                    strip = slice(i, i + 128)
                    display[strip] = np.rint(255 * encode(signal[strip]))
            elif key == "roughness":
                display = np.rint(255 * np.clip(signal, 0, 1)).astype("u1")
            else:
                display = np.rint(255 * encode(signal / scale)).astype("u1")
            views.append(Image.fromarray(display).convert("RGB"))
        subtitle = (
            "Shared gain   /   sRGB"
            if energy
            else ("Linear gray" if key == "roughness" else "Albedo   /   sRGB")
        )
        names = [(head, caption, subtitle) for head, _, _ in labels]
        rows[key] = {"linear_white": scale, **save_row(views, names, folder, key)}
        del views
    return rows


def check(surface, folder, view, *, plates=None):
    from .plates import valid_camera

    paths = [folder / f"neutral-{view}-{k}" for k in ("left", "right")]
    receipts = [
        json.loads(p.with_suffix(".json").read_text(encoding="utf8")) for p in paths
    ]
    validate_pair(*receipts)
    if digest(Path(receipts[0]["source"])) != receipts[0]["blend_sha256"]:
        raise ValueError("The rendered scene has changed")
    if digest(surface) != receipts[0]["neutral_sha256"]:
        raise ValueError("Cheek masks must use the rendered neutral geometry")
    for receipt, light, path in zip(receipts, ("left", "right"), paths, strict=True):
        verify_exposure(path, receipt)
        valid_camera(receipt, view, "neutral", light)
        validate_lights(receipt)
        if (
            receipt["view"] != view
            or receipt["pose"] != "neutral"
            or receipt["active_keys"]
        ):
            raise ValueError("Incorrect key reversal shot")
    groups = sensor_groups(
        Surface.load(surface), receipts[0], ("left_cheek_region", "right_cheek_region")
    )
    size = receipts[0]["pixels"][0]
    left, right = (read_passes(path.with_suffix(".exr")) for path in paths)
    result = measure(left, right, groups, size)
    result["response_pass"] = passes_reversal(result)
    if plates:
        if view != "front" or receipts[0]["crop"]:
            raise ValueError("Expected complete front sensors for the pair")
        result["plates"] = publish(paths, (left, right), groups, result, plates)
    (folder / f"{view}-reversal.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "pigment_mae",
                    "display",
                    "direct",
                    "specular",
                    "display_cheek_band_rms",
                )
            }
        )
    )
    return result


def passes_reversal(result):
    """Gate direction and pigment stability, without asserting intrinsic recovery."""
    return (
        all(result[k]["reversed"] for k in ("display", "direct", "specular"))
        and result["pigment_mae"] <= 1e-4
        and result["roughness_mae"] <= 1e-4
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surface", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--view", default="front")
    parser.add_argument("--plates", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(3)
    report = check(args.surface, args.folder, args.view, plates=args.plates)
    if not report["response_pass"]:
        raise SystemExit("Key intervention did not pass, see the reversal report.")

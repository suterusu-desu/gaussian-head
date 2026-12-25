"""Pixel-preserving comparison plates and camera checks for a registered portrait."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ._support.plates_io import absolute, read
from ._support.plates_io import safe_name
from .lighting import validate_lights
from .provenance import digest, verify_exposure
from .studio import camera_matrix

VIEWS = (
    "front",
    "front-left",
    "front-right",
    "left",
    "right",
    "back-left",
    "back-right",
    "back",
    "top",
)
LABELS = (
    ("01   /   REFERENCE", "Reference Photo", "Original framing and light"),
    ("02   /   BASELINE", "Reference Baseline", "wrap-02 / skin-02 / hair-02-sulcus"),
    ("03   /   CANDIDATE", "GNM v4.0", "3DGS / Curvilinear Guide Mesh"),
)
# Windows in normalized camera coordinates expressed on the 4096 lattice.
WINDOWS = {
    "front": {
        "eye-lids": (1290, 1280, 2806, 2030),
        "inner-eye": (2112, 1450, 2712, 2000),
        "cheek-nose": (1460, 1770, 2840, 2420),
        "vermilion": (1560, 2260, 2536, 2780),
        "hairline": (1060, 375, 3036, 1540),
        "temple": (2370, 848, 3360, 1930),
    },
    "front-left": {"ear": (2410, 1260, 3580, 2570), "cheek": (700, 1840, 2340, 2450)},
    "front-right": {
        "temple": (570, 820, 1920, 2210),
        "cheek": (1756, 1840, 3396, 2450),
    },
    "left": {"ear": (1840, 1240, 3190, 2630)},
    "right": {"ear": (906, 1240, 2256, 2630)},
    "back": {"nape": (810, 1890, 3286, 3320)},
    "top": {"part": (920, 360, 3176, 2850)},
}


def reference_windows(base, view):
    """v2 studio 1152 x 910 crops plus the shot-specific native review areas."""
    centers = {
        "front": [
            ("forelock", 1320, 973),
            ("hairline", 2270, 1100),
            ("temple", 2990, 1660),
        ],
        "front-left": [("front-wave", 1580, 1240)],
        "front-right": [("front-wave", 2520, 1210)],
        "back-left": [("nape", 2340, 2750)],
        "back-right": [("nape", 1780, 2750)],
        "top": [("part", 2260, 2070)],
        "left": [("ear-left", 2520, 1930)],
        "right": [("ear-right", 1580, 1930)],
        "back": [("nape", 2010, 2770)],
    }
    cases = {
        "v2-" + part: (
            (x - 576, y - 455, x + 576, y + 455),
            f"{view}-{part}-native.png",
        )
        for part, x, y in centers[view]
    }
    for part, box in base.get("review_windows", {}).get(view, {}).items():
        name = "v2-" + safe_name(part)
        if name in cases or len(box) != 4 or not all(type(i) is int for i in box):
            raise ValueError("Invalid v2 review window")
        x, y, u, v = box
        if not (0 <= x < u <= 4096 and 0 <= y < v <= 4096):
            raise ValueError("Review window outside the 4K sensor")
        cases[name] = (tuple(box), f"{view}-{part}-lit.png")
    return cases


def font(size, strong=False):
    for name in (
        ("segoeuisb.ttf", "DejaVuSans-Bold.ttf")
        if strong
        else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def valid_camera(meta, view, pose, lighting="studio"):
    if (
        meta["view"] != view
        or meta["pose"] != pose
        or meta["lighting"] != lighting
        or meta["active_keys"] != ({} if pose == "neutral" else {pose: 1.0})
    ):
        raise ValueError("Incorrect shot, light or pose")
    p = meta["projection"]
    if not np.allclose(camera_matrix(p), meta["camera_world"], atol=2e-6, rtol=0):
        raise ValueError("Camera transform differs from sensor")
    if not np.isclose(meta["camera_span"], p["span"], atol=1e-7, rtol=0):
        raise ValueError("Wrong sensor span")
    if not meta["source"] or not meta["scalp"] or meta["denoise"]:
        raise ValueError("Missing source, incomplete groom or denoised render")
    if meta["look"] != "AgX - Medium High Contrast" or meta["transform"] != "AgX":
        raise ValueError("Unexpected display transform")


def compare_sensor(base, sensor, candidate, view):
    valid_camera(candidate, view, "neutral")
    for side in (sensor, candidate):
        if (
            side["projection"] != base["cameras"][view]
            or side["samples"] != base["samples"]
            or not np.isclose(side["ev"], base["exposure"], atol=1e-6, rtol=0)
        ):
            raise ValueError("Studio settings diverged")
    if candidate["crop"] or candidate["pixels"] != sensor["pixels"]:
        raise ValueError("Not the whole registered sensor")
    w, h = sensor["pixels"]
    if w != h or min(w, h) < 1:
        raise ValueError("Expected a square reference")
    if not candidate["lights"] or candidate["passes"]:
        raise ValueError("Expected a studio exposure")
    return w


def open_rgb(path, expected):
    with Image.open(path) as f:
        if f.size != expected or f.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Mismatched sensor or color mode for {path}")
        if f.mode == "RGBA" and f.getextrema()[-1] != (255, 255):
            raise ValueError("Expected an opaque source")
        return f.convert("RGB")


def header(images, labels):
    """Place every title above the sensor so none of its pixels change."""
    w, h = images[0].size
    pad = max(7, w // 32)
    text = max(11, min(71, round(w / 33)))
    top = int(text * 4.95)
    result = Image.new("RGB", (len(images) * w, top + h), (24, 28, 32))
    draw = ImageDraw.Draw(result)
    for i, (im, label) in enumerate(zip(images, labels, strict=True)):
        if im.size != (w, h) or im.mode != "RGB":
            raise ValueError("All panels must have identical pixel dimensions")
        result.paste(im, (i * w, top))
        x = i * w + pad
        accent = ((174, 193, 208), (223, 188, 134), (119, 209, 192))[i % 3]
        draw.rectangle((i * w, 0, (i + 1) * w - 1, max(1, text // 8)), fill=accent)
        for line, y, scale, bold, fill in zip(
            label,
            (0.48, 1.45, 3.37),
            (0.72, 1.31, 0.79),
            (True, True, False),
            (accent, (244, 245, 240), (194, 199, 204)),
            strict=True,
        ):
            face = font(round(scale * text), bold)
            if draw.textlength(line, font=face) > w - 2 * pad:
                raise ValueError("Column is too narrow for its caption")
            draw.text((x, round(text * y)), line, font=face, fill=fill, anchor="lt")
    return result, top


def save_row(images, labels, folder, stem, *, preview_width=760):
    """Encode losslessly. Recheck each sensor region against its input in RAM."""
    folder.mkdir(exist_ok=True, parents=True)
    native, margin = header(images, labels)
    w, h = images[0].size
    path = folder / (stem + ".png")
    native.save(path, compress_level=2)
    del native
    with Image.open(path) as result:
        if result.size != (len(images) * w, h + margin):
            raise ValueError("Truncated row")
        for i, source in enumerate(images):
            box = (i * w, margin, (i + 1) * w, margin + h)
            if absolute(result.crop(box), source).getbbox():
                raise ValueError(f"Changed pixels in panel {i + 1}")
    target = min(w, preview_width)
    small = [
        im.resize((target, round(h * target / w)), Image.Resampling.LANCZOS)
        for im in images
    ]
    preview, _ = header(small, labels)
    preview.save(folder / (stem + "-preview.jpg"), quality=96, subsampling=0)
    return {
        "file": path.name,
        "sha256": digest(path),
        "top": margin,
        "panel_pixels": [w, h],
        "verified_equal_pixels": w * h * len(images),
    }


def portrait(
    photos, reference, renders, output, views=VIEWS, *, include_reference_windows=False
):
    base = read(reference / "studio.json")
    records = {}
    ident = None
    for view in views:
        if view not in VIEWS or view in records:
            raise ValueError("Unexpected or duplicate shot")
        stem = "neutral-" + view + "-studio"
        paths = [
            photos / (view + ".png"),
            reference / (view + "-lit.png"),
            renders / (stem + ".png"),
        ]
        meta = read(renders / (stem + ".json"))
        verify_exposure(renders / stem, meta)
        sensor = read(reference / (view + "-sensor.json"))
        size = compare_sensor(base, sensor, meta, view)
        validate_lights(meta)
        if size != 4096:
            raise ValueError("The 4K review requires original 4096 sensors")
        common = {
            k: meta[k]
            for k in (
                "source",
                "blend_sha256",
                "inputs_sha256",
                "materials",
                "maps",
                "actor_to_world",
                "curves",
                "seed",
                "samples",
                "lights",
                "illumination",
            )
        }
        if ident is None:
            ident = common
            if digest(Path(meta["source"])) != meta["blend_sha256"]:
                raise ValueError("Rendered file differs from the source scene")
        elif ident != common:
            raise ValueError(f"Actor or illumination changed for {view}")
        if ident["seed"] != 0 or len(ident["lights"]) != 5:
            raise ValueError("Studio lighting or seed differs")
        frames = [open_rgb(p, (size, size)) for p in paths]
        full = save_row(frames, LABELS, output, view)
        shots = {}
        extra = reference_windows(base, view) if include_reference_windows else {}
        windows = {
            **WINDOWS.get(view, {}),
            **{name: pair[0] for name, pair in extra.items()},
        }
        for name, box in windows.items():
            region = [im.crop(box) for im in frames]
            if name in extra:
                original = reference / extra[name][1]
                with open_rgb(original, region[1].size) as ref:
                    if absolute(region[1], ref).getbbox():
                        raise ValueError(
                            f"Stored native window differs for {view} {name}"
                        )
            sub = save_row(region, LABELS, output / "detail", view + "-" + name)
            shots[name] = {"box": box, **sub}
            if name in extra:
                shots[name]["reference_sha256"] = digest(original)
        records[view] = {
            "sources": [{"path": str(p.resolve()), "sha256": digest(p)} for p in paths],
            "sensor": sensor,
            "whole": full,
            "detail": shots,
        }
        print(view, full["file"], len(shots), "details", flush=True)
        del frames
    manifest = {
        "views": records,
        "common": ident,
        "columns": LABELS,
        "scope": "Matched cameras and EV for the two renders. Source photographs retain their own original exposure and framing.",
    }
    (output / "plates.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "reference", "renders", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=VIEWS)
    parser.add_argument("--include-reference-windows", action="store_true")
    portrait(**vars(parser.parse_args()))

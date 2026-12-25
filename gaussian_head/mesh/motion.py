"""Make a pixel-exact pose book and an indexed review film from checked renders."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ._support.plates_io import read
from .plates import font, open_rgb, save_row, valid_camera
from .provenance import digest, verify_exposure
from .rig import sequences
from .studio import profile

VIEWS = {
    "blink": ("front", "front-left", "strict-left", "strict-right"),
    "reversal": ("front", "front-left"),
    "probes": ("front",),
}
# Windows on the stable full ortho sensor. Do not track deformations between
# poses. A change of root, seam or eye height must show up in the images.
WINDOWS = {
    "blink": {
        "front": (632, 656, 1400, 1072),
        "front-left": (408, 656, 1176, 1072),
        "strict-left": (216, 656, 984, 1072),
        "strict-right": (1064, 656, 1832, 1072),
    },
    "reversal": {
        "front": (646, 1134, 1414, 1550),
        "front-left": (395, 1134, 1163, 1550),
    },
}
VIEW_NAMES = {
    "front": "Front",
    "front-left": "Three-quarter",
    "strict-left": "Left profile   /   90°",
    "strict-right": "Right profile   /   90°",
}
JAW = {
    "jaw_smile": "Smile",
    "jaw_smile50": "Half smile",
    "jaw_mid": "Midpoint",
    "jaw_frown50": "Half frown",
    "jaw_frown": "Frown",
}
TITLES = {
    "blink": "Bilateral blink",
    "reversal": "Open jaw",
    "probes": "Expression samples",
}


def title(take, clip):
    if clip == "blink":
        return f"{take.blink:.0%} closed control"
    if clip == "reversal":
        return JAW[take.name]
    return {"jaw": "Jaw open", "brow": "Brow lift"}.get(take.name, take.name.title())


def verified_sequence(path, verification):
    """Check source controls, native F-curve readback and probe order together."""
    ordered = sequences()
    all_takes = [
        (clip, i, take)
        for clip, takes in ordered.items()
        for i, take in enumerate(takes)
    ]
    with path.open(encoding="utf8", newline="") as f:
        listed = list(csv.DictReader(f))
    if len(listed) != len(all_takes):
        raise ValueError("Wrong sample count")
    for row, (clip, i, take) in zip(listed, all_takes, strict=True):
        if (
            row["clip"] != clip
            or int(row["frame"]) != i
            or not np.isclose(float(row["seconds"]), i / 24, atol=1e-10, rtol=0)
            or row["cage"] != take.name + ".npz"
            or row["source"] != ("actor_pca" if take.from_probe else "OpenXRConversion")
            or [float(row[k]) for k in ("blink", "jaw", "smile", "brow")]
            != [take.blink, take.jaw, take.smile, int(take.name == "brow")]
        ):
            raise ValueError(f"Motion controls changed at {clip} frame {i}")
    native = verification["audit"]
    series = [t.name for _, _, t in all_takes]
    if (
        native["frame_count"] != len(series)
        or native["timeline"] != series
        or set(native["poses"]) != set(series)
    ):
        raise ValueError("Motion differs from the reopened scene")
    return ordered


def read_shots(base, verification, renders, ordered):
    from .lighting import validate_lights

    cameras = {
        **base["cameras"],
        "strict-left": profile(90),
        "strict-right": profile(-90),
    }
    frames = verification["audit"]["timeline"]
    seen = {}
    common = None
    for clip, takes in ordered.items():
        for view in VIEWS[clip]:
            for t in takes:
                key = t.name + "-" + view
                if key in seen:
                    continue
                stem = renders / (key + "-studio")
                meta = read(stem.with_suffix(".json"))
                verify_exposure(stem, meta, verification)
                valid_camera(meta, view, t.name)
                validate_lights(meta)
                if (
                    meta["crop"]
                    or meta["pixels"] != [2048, 2048]
                    or meta["passes"]
                    or meta["samples"] < 96
                    or meta["seed"] != 0
                    or meta["projection"] != cameras[view]
                    or meta["frame"] != frames.index(t.name) + 1
                    or not np.isclose(base["exposure"], meta["ev"], atol=1e-6, rtol=0)
                ):
                    raise ValueError(f"Incorrect motion exposure or frame for {key}")
                invariant = {
                    k: meta[k]
                    for k in (
                        "source",
                        "blend_sha256",
                        "inputs_sha256",
                        "actor_to_world",
                        "lights",
                        "illumination",
                        "maps",
                        "materials",
                        "curves",
                        "samples",
                        "look",
                        "ev",
                    )
                }
                if common is None:
                    common = invariant
                    if (
                        common["blend_sha256"] != verification["blend_sha256"]
                        or digest(Path(common["source"])) != common["blend_sha256"]
                    ):
                        raise ValueError("Scene or playback verification changed")
                if common != invariant:
                    raise ValueError(f"Actor or lights changed for {key}")
                path = stem.with_suffix(".png")
                seen[key] = {
                    "file": path.name,
                    "sha256": digest(path),
                    "frame": meta["frame"],
                }
    return {"common": common, "sensors": seen}


def book(renders, output, ordered):
    records = {}
    for clip, takes in ordered.items():
        unique = list(dict.fromkeys(takes))
        for view in VIEWS[clip]:
            names = [t.name + "-" + view + "-studio.png" for t in unique]
            panels = [open_rgb(renders / f, (2048, 2048)) for f in names]
            labels = [
                (
                    f"{i:02d}   /   {TITLES[clip].upper()}",
                    title(t, clip),
                    VIEW_NAMES[view],
                )
                for i, t in enumerate(unique, 1)
            ]
            stem = clip + "-" + view
            full = save_row(panels, labels, output, stem, preview_width=376)
            row = {"poses": [t.name for t in unique], "whole": full}
            windows = (
                {
                    "eyes": WINDOWS["blink"]["front"],
                    "lips": WINDOWS["reversal"]["front"],
                }
                if clip == "probes"
                else {"detail": WINDOWS[clip][view]}
            )
            for name, box in windows.items():
                detail = [im.crop(box) for im in panels]
                row[name] = {
                    "box": box,
                    **save_row(
                        detail, labels, output, stem + "-" + name, preview_width=440
                    ),
                }
            del panels
            records[stem] = row
    return records


def render_frame(renders, clip, t):
    """Layout for review only. Native sensors and detail rows remain lossless."""
    canvas = Image.new("RGB", (2048, 1152), (19, 24, 29))
    draw = ImageDraw.Draw(canvas)
    ink = (238, 241, 240)
    mint = (138, 224, 198)
    grey = (184, 196, 205)

    def label(x, y, caption, size=26, color=grey, bold=False):
        draw.text((x, y), caption, anchor="lt", font=font(size, bold), fill=color)

    def shot(view):
        return open_rgb(renders / f"{t.name}-{view}-studio.png", (2048, 2048))

    def panel(im, rect):
        x, y, w, h = rect
        canvas.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y))

    front = shot("front")
    label(32, 23, TITLES[clip], 48, ink, True)
    label(1016, 32, title(t, clip), 35, mint, True)
    if clip == "reversal":
        label(1550, 37, f"Jaw held at {t.jaw:.0%}", 25)
    label(32, 100, "Front   /   Full sensor", 24)
    panel(front, (32, 142, 954, 954))
    if clip == "blink":
        for i, view in enumerate(VIEWS[clip]):
            x, y = 1016 + (i % 2) * 510, 142 + (i // 2) * 504
            im = front if view == "front" else shot(view)
            cx, cy = np.mean(
                np.asarray(WINDOWS[clip][view]).reshape(2, 2), axis=0
            ).astype(int)
            if view == "front":
                cx += 185
            elif view == "front-left":
                cx += 150
            label(
                x, y - 42, VIEW_NAMES[view] + ("   /   Near eye" if i < 2 else ""), 24
            )
            panel(im.crop((cx - 196, cy - 180, cx + 196, cy + 180)), (x, y, 490, 450))
    else:
        for i in (0, 1):
            y = 142 + i * 504
            view = "front-left" if clip == "reversal" and i else "front"
            part = "blink" if clip == "probes" and not i else "reversal"
            label(
                1016,
                y - 42,
                VIEW_NAMES[view]
                + ("   /   Eyes" if part == "blink" else "   /   Lips"),
                24,
            )
            im = front if view == "front" else shot(view)
            cx, cy = np.mean(
                np.asarray(WINDOWS[part][view]).reshape(2, 2), axis=0
            ).astype(int)
            panel(
                im.crop((cx - 360, cy - 162, cx + 360, cy + 162)), (1016, y, 1000, 450)
            )
    return canvas


def save_film(renders, output, ordered):
    """Encode one review frame per authored frame. Do not morph between poses."""
    import av

    path = output / "motion.webm"
    records = []
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("libvpx-vp9", rate=24)
        codec = getattr(stream, "cctx", None) or stream.codec_context
        codec.width, codec.height = 2048, 1152
        codec.pix_fmt = "yuv420p"
        codec.thread_count = 4
        codec.bit_rate = 0
        codec.options = {
            "crf": "14",
            "cpu-used": "4",
            "row-mt": "1",
            "lag-in-frames": "0",
        }
        for clip, takes in ordered.items():
            cache = {}
            for i, take in enumerate(takes):
                if take.name not in cache:
                    cache[take.name] = render_frame(renders, clip, take)
                card = cache[take.name].copy()
                draw = ImageDraw.Draw(card)
                for j in range(len(takes)):
                    x = 32 + int(j * 1640 / len(takes))
                    right = 32 + int((j + 1) * 1640 / len(takes)) - 5
                    color = (138, 224, 198) if j <= i else (54, 66, 74)
                    draw.rectangle((x, 1121, right, 1127), fill=color)
                draw.text(
                    (2016, 1113),
                    f"24 fps     /     {i + 1:02d} of {len(takes):02d}",
                    font=font(22),
                    fill=(195, 208, 215),
                    anchor="rt",
                )
                if i == 0:
                    card.save(
                        output / (clip + "-poster.jpg"), quality=96, subsampling=0
                    )
                frame = av.VideoFrame.from_image(card)
                frame.pts = len(records)
                for packet in stream.encode(frame):
                    mux.mux(packet)
                records.append({"clip": clip, "frame": i, "pose": take.name})
            del cache
        for packet in stream.encode():
            mux.mux(packet)
    with av.open(str(path)) as movie:
        times = [frame.time for frame in movie.decode(video=0)]
    if len(times) != len(records) or not np.allclose(
        times, np.arange(len(times)) / 24, atol=0.0006, rtol=0
    ):
        raise ValueError("Review movie has incorrect decoded duration")
    return {
        "file": path.name,
        "fps": 24,
        "sha256": digest(path),
        "frames": records,
        "decoded_seconds": times,
        "scope": "Scaled VP9 review. Use the PNG rows for original pixels.",
    }


def control_row(folder, output, directory, poses, labels, crop, view, verification):
    from .lighting import validate_lights

    x, y, u, v = crop
    panels = []
    identity = None
    inputs = {}
    for pose in poses:
        stem = folder / directory / f"{pose}-{view}-studio"
        meta = read(stem.with_suffix(".json"))
        verify_exposure(stem, meta, verification)
        valid_camera(meta, view, pose)
        validate_lights(meta)
        if (
            meta["crop"] != list(crop)
            or meta["pixels"] != [4096, 4096]
            or meta["samples"] != 192
            or meta["seed"] != 0
            or meta["passes"]
            or meta["blend_sha256"] != verification["blend_sha256"]
            or pose not in verification["audit"]["poses"]
        ):
            raise ValueError(f"Missing verified 4K exposure for {pose}")
        common = {
            k: meta[k]
            for k in (
                "ev",
                "curves",
                "projection",
                "camera_world",
                "maps",
                "materials",
                "lights",
                "illumination",
                "actor_to_world",
                "source",
            )
        }
        if identity is None:
            identity = common
            if digest(Path(common["source"])) != meta["blend_sha256"]:
                raise ValueError("Control scene changed")
        elif identity != common:
            raise ValueError("Control sensor or look changed")
        path = stem.with_suffix(".png")
        panels.append(open_rgb(path, (u - x, v - y)))
        inputs[path.name] = digest(path)
    return {
        "inputs": inputs,
        "box": crop,
        "camera": view,
        "poses": poses,
        **save_row(panels, labels, output, directory, preview_width=608),
    }


def controls(folder, motion, output, verify):
    extra = read(folder / "verify.json")
    rows = {}
    rows["eyes"] = control_row(
        folder,
        output,
        "eyes",
        ["neutral", "gaze", "gaze_blink"],
        [
            ("01   /   EYES", "Forward", "Pupil reference"),
            ("02   /   EYES", "Gaze", "12° eye rotation"),
            ("03   /   EYES", "Gaze and blink", "12° eye rotation"),
        ],
        (1320, 1390, 2776, 2040),
        "front",
        extra,
    )
    rows["mouth"] = control_row(
        folder,
        output,
        "mouth",
        ["jaw_only", "tongue_out", "tongue_blink"],
        [
            ("01   /   MOUTH", "Jaw only", "80% jaw"),
            ("02   /   MOUTH", "Tongue forward", "80% jaw   /   60% tongue"),
            ("03   /   MOUTH", "With blink", "80% jaw   /   60% tongue"),
        ],
        (1430, 2240, 2670, 3150),
        "front",
        extra,
    )
    takes = sequences()["blink"][:5]
    rows["profile"] = control_row(
        motion,
        output,
        "native-profile",
        [t.name for t in takes],
        [
            (f"{i:02d}   /   PROFILE", title(t, "blink"), "Left   /   90°")
            for i, t in enumerate(takes, 1)
        ],
        (844, 1480, 1532, 2030),
        "strict-left",
        verify,
    )
    return rows


def publish(studio, timeline, verification, folder, *, articulation=None):
    verified = read(verification)
    ordered = verified_sequence(timeline, verified)
    renders = folder / "renders"
    sheets = folder / "sheets"
    proof = read_shots(read(studio), verified, renders, ordered)
    proof["sequence_sha256"] = digest(timeline)
    proof["rows"] = book(renders, sheets, ordered)
    proof["video"] = save_film(renders, folder, ordered)
    if articulation:
        proof["controls"] = controls(articulation, folder, sheets, verified)
    (folder / "motion.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False), encoding="utf8"
    )
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("studio", "timeline", "verification", "folder"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--articulation", type=Path)
    publish(**vars(parser.parse_args()))

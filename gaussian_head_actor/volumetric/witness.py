"""Show unmodified camera exposures beside the same 3D field at two focal lengths.

Use render for a GPU pass and film for CPU encoding. Only render reads the actor,
and only film reads the original videos. Unmeasured times are labeled and are
never a source of loss, calibration or reported error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .sourceclock import clock, full_intrinsics
from .train.capture import RegisteredCapture


def dump(path, data):
    temp = path.with_suffix(".pending")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    temp.replace(path)


def border(alpha):
    """All four sides of the complete image, including the collar and crown."""
    return max(float(edge.max()) for edge in (alpha[:4], alpha[-4:], alpha[:, :4], alpha[:, -4:]))


def match_build(ctx, paths):
    """Identical clips do not identify a camera solve or a particular actor."""
    from .context import file_sha256

    root = paths.training_frames.parent
    if paths.glr_landmarks_npz.parent != root or paths.scene_npz.parent != root:
        raise ValueError("Use a capture and actor from the same raw reconstruction")
    subject = root / "subject.npz"
    if ctx.capture_scene_sha256 is None:
        if ctx.resolve_subject() != subject or ctx.resolve_landmarks() != paths.glr_landmarks_npz:
            raise ValueError("Use a capture and actor from the same raw reconstruction")
    hashes = ctx.actor_hashes()
    hashes["scene"] = file_sha256(paths.scene_npz)
    if ctx.capture_scene_sha256 is not None:
        if (hashes["scene"] != ctx.capture_scene_sha256
                or hashes["subject"] != file_sha256(subject)
                or hashes.get("landmarks") != file_sha256(paths.glr_landmarks_npz)):
            raise ValueError("Use a capture and actor from the same raw reconstruction")
    elif "landmarks" not in hashes:
        hashes["landmarks"] = file_sha256(paths.glr_landmarks_npz)
    return hashes


def render(actor, capture, out, *, padding=0.075):
    import torch
    from scipy.spatial import ConvexHull

    from ..raw.framing import sensor_intrinsics
    from .context import AssetContext, file_sha256
    from .raster import T
    from .stage import VolumetricStage

    out = Path(out)
    torch.set_num_threads(2)
    cap = RegisteredCapture.from_json(capture)
    ctx = AssetContext.from_json(actor)
    fingerprints = match_build(ctx, cap.sequence.paths)
    out.mkdir(parents=True)
    stage = VolumetricStage(ctx, fade=False, base=0)
    # Choose a constant wide sensor per take using the rest volume. Test the
    # result against live alpha at every time and reject clipping.
    x = stage.A.x[stage.A.o > 0.005].detach().cpu().numpy()
    hull = x[ConvexHull(x).vertices]
    receipt = cap.sequence.paths.training_frames.parent / "sources.json"
    record = dict(sources_sha256=file_sha256(receipt), actor_sha256=file_sha256(Path(actor)), capture_sha256=file_sha256(Path(capture)),
                  driver_sha256=file_sha256(cap.driver), backing=stage.A.bg.tolist(), shots=[],
                  assets_sha256=fingerprints)
    with torch.no_grad():
        for shot in clock(cap):
            lens = full_intrinsics(shot.W, hull, padding=padding)
            wide = T(lens, device=stage.device)
            portrait = shot.name in {f"held-{k}" for k in cap.sequence.portraits}
            height = 960 if portrait else 720
            width = 720
            folder = out / shot.name
            folder.mkdir()

            def allocate(name, shape):
                return np.lib.format.open_memmap(folder / name, "w+", dtype="u1", shape=shape)

            native = allocate("native.npy", (len(shot), height, width, 4))
            full = allocate("full.npy", (len(shot), 960, 960, 3))
            edges = []
            for j in range(len(shot)):
                K = sensor_intrinsics(shot.K[j], (height, width))
                joints = shot.torso[j] if shot.torso is not None else None
                field = stage.field(shot.e[j], shot.g[j], shot.W[j], torso=joints)
                rgb, alpha = stage.raster(field, stage.W, T(K, device=stage.device), (width, height))[:2]
                native[j] = stage.read(torch.cat([rgb, alpha], -1))
                rgb, alpha = stage.raster(field, stage.W, wide, 960)[:2]
                full[j] = stage.read(rgb)
                edges.append(border(alpha))
            del native, full
            if max(edges) >= 0.5 / 255.0:
                raise ValueError(f"Wide view clipped in {shot.name} at {np.argmax(edges)}. Increase padding.")
            info = dict(name=shot.name, rows=shot.row.tolist(), check=shot.check.tolist(),
                        full_K=lens.tolist(), edge_alpha=edges)
            record["shots"].append(info)
            print(shot.name, len(shot), "views, maximum edge alpha", max(edges), flush=True)
    dump(out / "render.json", record)


def display(image):
    h, w = image.shape[:2]
    if h > 960 or w > 960:
        raise ValueError("Raw image exceeds review canvas")
    panel = np.full((960, 960, 3), 22, "u1")
    y, x = (960 - h) // 2, (960 - w) // 2
    panel[y:y+h, x:x+w] = image
    return panel


def encode(cache, raw, output):
    from ..raw.prepare import decode_video
    from .context import file_sha256
    from .review import film

    cache, raw = Path(cache), Path(raw)
    record = json.loads((cache / "render.json").read_text(encoding="utf-8"))
    videos = json.loads(raw.read_text(encoding="utf-8-sig"))
    receipt = raw.parent / "capture/sources.json"
    if file_sha256(receipt) != record["sources_sha256"]:
        raise ValueError("Rendered poses and photographs must belong to the same capture")
    info = json.loads(receipt.read_text(encoding="utf-8"))
    paths = [videos["horizontal"], videos["vertical"], *videos["dynamic_raw"], *videos["held_raw"]]
    if len(paths) != 11 or len(record["shots"]) != 11:
        raise ValueError("Expected eleven complete takes")
    for entry, path in zip(info, paths, strict=True):
        if entry["sha256"] != file_sha256(raw.parent / path):
            raise ValueError("Raw source changed since preparation")
    ordered = [*paths[2:], *paths[:2]]
    bg = np.array(record["backing"], dtype="f") * 255.0
    pale = np.full(3, 202.0, dtype="f")
    frames = 0
    measured = 0
    with film(Path(output), 24, 2880, 960) as write:
        for path, shot in zip(ordered, record["shots"], strict=True):
            name = shot["name"]
            directory = cache / name
            native = np.load(directory / "native.npy", "r")
            wide = np.load(directory / "full.npy", "r")
            source = decode_video(raw.parent / path, len(native), portrait=True)
            sequence = zip(source, native, wide, shot["rows"], shot["check"], strict=True)
            for i, (im, rgba, full, row, check) in enumerate(sequence):
                if rgba.shape[:2] != im.shape[:2]:
                    raise ValueError("Source and render sensor sizes differ")
                # Change only the empty rays' backing. The recorded foreground
                # cannot bleed into the renderer.
                image = rgba[..., :3] + (1.0 - rgba[..., 3:] / 255.0) * (pale - bg)
                image = np.uint8(np.rint(image).clip(0, 255))
                state = "estimated pose" if row < 0 else ("reserved" if check else "measured")
                write([display(im), display(image), full],
                      [f"Source   /   {name}", f"Recorded lens   /   {state}", "Complete view"],
                      f"{frames / 24:06.2f} s    /    {i:03d}")
                frames += 1
                measured += int(row >= 0)
            del native, wide
    print(frames, "source frames,", measured, "registered,", frames - measured, "estimates")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    gpu = sub.add_parser("render")
    gpu.add_argument("actor", type=Path)
    gpu.add_argument("capture", type=Path)
    gpu.add_argument("out", type=Path)
    gpu.add_argument("--padding", type=float, default=0.075)
    cpu = sub.add_parser("film")
    cpu.add_argument("cache", type=Path)
    cpu.add_argument("raw", type=Path)
    cpu.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.operation == "render":
        render(args.actor, args.capture, args.out, padding=args.padding)
    else:
        encode(args.cache, args.raw, args.output)


if __name__ == "__main__":
    main()

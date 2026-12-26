"""Encode private comparisons with full rasters and titles outside the image area."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .train.capture import RegisteredCapture


@contextmanager
def film(path: Path, fps: float, width: int, height: int):
    try:
        from imageio_ffmpeg import write_frames
    except ImportError as exc:
        raise RuntimeError("Install gaussian-head[review] to encode films") from exc
    if not np.isfinite(fps) or not 0 < fps <= 240:
        raise ValueError("Invalid film rate")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.mp4")
    if temp.exists():
        raise FileExistsError(temp)
    stream = write_frames(
        str(temp),
        (width, height + 44),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        quality=None,
        ffmpeg_log_level="error",
        output_params=[
            "-crf",
            "14",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            "-vf",
            "scale=out_color_matrix=bt709",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ],
    )
    stream.send(None)
    frame = np.empty((height + 44, width, 3), "u1")
    font = ImageFont.load_default(size=18)

    def write(images, names, label):
        if len(images) != len(names) or any(
            img.dtype != np.uint8 or img.shape != (height, width // len(images), 3)
            for img in images
        ):
            raise ValueError("Each view must be a full RGB8 raster")
        title = Image.new("RGB", (width, 44), (19, 24, 32))
        draw = ImageDraw.Draw(title)
        for j, (name, img) in enumerate(zip(names, images)):
            w = img.shape[1]
            frame[44:, j * w : (j + 1) * w] = img
            draw.text((18 + j * w, 11), name, font=font, fill=(237, 241, 245))
        draw.text((width - 18, 11), label, font=font, fill=(132, 218, 201), anchor="ra")
        frame[:44] = title
        stream.send(frame)

    try:
        yield write
    finally:
        stream.close()
    temp.replace(path)


def compare(capture_path, folders, output):
    if not 1 <= len(folders) <= 3:
        raise ValueError("Choose between one and three replay folders")
    capture = RegisteredCapture.from_json(capture_path)
    seq = capture.sequence
    manifest = json.loads(Path(capture_path).read_text(encoding="utf-8-sig"))
    fps = float(manifest.get("fps", 24))
    movies = []
    names = ["Capture"]
    for folder in folders:
        path = Path(folder)
        movie = np.load(path / "rgb.npy", "r", allow_pickle=False)
        if (
            movie.shape != (seq.size + seq.split.neutral_count, 720, 720, 3)
            or movie.dtype != np.uint8
        ):
            raise ValueError(f"Frame count or format mismatch for {path}")
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        if report["capture"] != capture.summary():
            raise ValueError("Capture split mismatch")
        movies.append(movie)
        names.append(path.name[:30])
    for tag, groups in (
        ("takes", seq.split.segments),
        ("stereo", seq.ranges[len(seq.split.segments) :]),
        ("orbit", [(seq.size, seq.size + seq.split.neutral_count)]),
    ):
        if not groups:
            continue
        with film(Path(output) / f"{tag}.mp4", fps, 720 * len(names), 720) as write:
            for j, (start, end) in enumerate(groups, 1):
                label = {
                    "takes": f"Take {j}",
                    "orbit": "Orbit",
                    "stereo": f"Stereo set {j}",
                }[tag]
                for i in range(start, end):
                    write(
                        [seq.image(i), *[x[i] for x in movies]],
                        names,
                        f"{label}   /   {i - start:03d}",
                    )
        print(tag, sum(end - start for start, end in groups), flush=True)


CONTROL_SIZE = 1472


def full_control(stage, q, *, zoom=1.035):
    """Keep the old projected pixel scale with enough sensor area for the neck."""
    from .parity import _observe

    camera = dict(q, zoom=q.get("zoom", zoom) * 960.0 / CONTROL_SIZE)
    _, _, rgb, _, edge = _observe(stage, camera, CONTROL_SIZE, measure=False)
    if edge >= 0.5 / 255.0:
        raise ValueError(f"Control left the full-head frame (four-pixel border alpha {edge:.6g})")
    return rgb


def controls(config, output, clips):
    import torch

    from .scores import alma, rotate, sustained
    from .stage import VolumetricStage

    torch.set_num_threads(2)
    stage = VolumetricStage(config, fade=False, base=0)
    for clip in clips:
        score = {"performance": alma, "rotate": rotate, "jaw": sustained}[clip]()
        with film(Path(output) / f"{clip}.mp4", score.fps, CONTROL_SIZE, CONTROL_SIZE) as write:
            for i, q in enumerate(score.seq):
                frame = full_control(stage, q, zoom=1.0 if clip == "rotate" else 1.035)
                write(
                    [frame], [score.labels[i]], f"{i / score.fps:05.2f}s   /   {i:04d}"
                )
        print(clip, len(score.seq), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="task", required=True)
    p = sub.add_parser("compare")
    p.add_argument("capture", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("controls")
    p.add_argument("config", type=Path)
    p.add_argument(
        "--clips",
        nargs="+",
        choices=("performance", "rotate", "jaw"),
        default=["performance", "rotate", "jaw"],
    )
    p.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.task == "compare":
        compare(args.capture, args.folders, args.out)
    else:
        controls(args.config, args.out, args.clips)


if __name__ == "__main__":
    main()

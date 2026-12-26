"""Measure optional native-resolution expression and gaze studies directly from video.

Run after 'prediction'. These measurements can only extend the current raw build.
Camera, expression, and iris calibration are recomputed for its own head.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .pipeline import provenance, _write
from .precision import check_glr_file

PERFORMANCES = ("corners", "joy")
ARCHES = ("arch", "arch_side")
ROLES = ("laugh", "high", "temple", *PERFORMANCES, *ARCHES)
STAGES = ("decode", "predict", "register")
FRAMES = 240
SHAPE = (960, 720, 3)
# The first laugh and its release end before the repeated motion. Keep the
# keyframe selector and the optional action fit on the same side of that cut.
JOY_STOP = 131


def declare_joy_split(folder, receipt):
    scope = dict(
        source=receipt["source"]["joy"], sha256=receipt["sha256"]["joy"], fps=24,
        partition=f"0..{JOY_STOP - 1} development, {JOY_STOP}..{FRAMES - 1} reserve",
    )
    path = folder / "scope.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8-sig")) != scope:
            raise ValueError("Inconsistent development and reserve split for joy")
    else:
        _write(path, scope)


def sources(root, videos):
    from ..volumetric.context import file_sha256

    inputs = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
    data = inputs["source"]
    if provenance(data) != inputs["sha256"]:
        raise ValueError("The primary capture or model dependencies changed")
    if not videos or set(videos) - set(ROLES):
        raise ValueError("Choose one or more named raw studies")
    if set(videos).intersection(ARCHES) and not set(ARCHES).issubset(videos):
        raise ValueError("Pair the low-angle dental studies with --arch and --arch-side")
    known = set(inputs["sha256"].values())
    hashes = {}
    for key, path in videos.items():
        if path.suffix.lower() != ".mp4":
            raise ValueError("Raw study must be an MP4 video")
        digest = file_sha256(path)
        if digest in known:
            raise ValueError("A study must be distinct from the primary and other captures")
        hashes[key] = digest
        known.add(digest)
    receipt = dict(
        source={k: str(p.resolve()) for k, p in videos.items()},
        sha256=hashes,
        rest_sha256=file_sha256(root / "field/field.npz"),
        subject_sha256=file_sha256(root / "capture/subject.npz"),
        neutral_sha256=file_sha256(root / "capture/tracks/stereo4.npz"),
    )
    return data["mesh_tflite"], receipt


def clearance(rgb):
    """Check even thin outlying strands against a light neutral backdrop."""
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bg = np.median(np.concatenate([g[r, c] for r in (slice(22), slice(-22, None))
                                   for c in (slice(56), slice(-56, None))]))
    y, x = np.nonzero((g < bg - 12) | (rgb[..., 0].astype("f") - rgb[..., 2] > 21))
    if len(y) < 1024:
        raise ValueError("No foreground on pale neutral background")
    return x.min(), y.min(), g.shape[1] - 1 - x.max(), g.shape[0] - 1 - y.max()


def decode(path, target):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError(f"Expected a 24 fps study at {path}")
        array = np.lib.format.open_memmap(target, "w+", dtype="u1", shape=(FRAMES, *SHAPE))
        for i in range(FRAMES):
            ok, frame = cap.read()
            if not ok or frame.shape != SHAPE:
                raise ValueError(f"Expected portrait RGB 720x960 frame {i} at {path}")
            array[i] = frame[:, :, ::-1]
        if cap.grab():
            raise ValueError("Study exceeds 240 frames")
        array.flush()
    finally:
        cap.release()


def measure(path, folder, mesh, workers):
    import cv2

    from .tracking import Landmarks

    cv2.setNumThreads(1)
    detector = Landmarks(mesh)
    decode(path, folder / "raw.npy")
    rgb = np.load(folder / "raw.npy", "r")

    def observe(image):
        p, sd = detector.detect(image, (360.0, 456.0, 721.0))
        return p, sd, clearance(image)

    with ThreadPoolExecutor(workers) as pool:
        xy, sd, margins = map(np.stack, zip(*pool.map(observe, rgb), strict=True))
    if not np.isfinite(xy).all() or not np.isfinite(sd).all():
        raise ValueError("Nonfinite face tracking")
    np.savez(folder / "tracked.npz", xy=xy.astype("f"), sd=sd.astype("f"), margins=margins)
    print(folder.name, "contained", (margins.min(1) > 0).sum(), "/", len(rgb), flush=True)


def stereo(folder, workers):
    import cv2
    import pycolmap as col

    from .tracking_sfm import extract, bundle, camera_table

    rgb = np.load(folder / "raw.npy", "r")
    f = np.r_[0:FRAMES:3, FRAMES - 1]
    with TemporaryDirectory(prefix="cameras-", dir=folder) as temp:
        root = Path(temp)
        images = root / "images"
        images.mkdir()
        names = [f"{i:04d}.bmp" for i in f]
        for name, i in zip(names, f, strict=True):
            if not cv2.imwrite(str(images / name), rgb[i, :, :, ::-1]):
                raise OSError(name)
        db, ids = extract(col, images, names, root, workers)
        model = bundle(col, db, images, ids, root, workers)
        table = camera_table(model, names)
    np.savez(folder / "stereo.npz", f=f, **table)
    print(folder.name, "cameras", table["registered"].sum(), "focal", table["K"][0, 0], flush=True)


def check_predictions(folder):
    """Require both models, even for performances with no static camera fit."""
    check_glr_file(folder / "glr.npz")
    with np.load(folder / "gmr.npz", allow_pickle=False) as data:
        idx, poses, k = data["keyframes"], data["gmr"], data["K"]
    if (idx.dtype.kind != "i" or idx.ndim != 1 or len(idx) < 2
            or idx[0] != 0 or idx[-1] != FRAMES - 1 or np.any(np.diff(idx) <= 0)
            or poses.shape != (len(idx), 383) or k.shape != (3, 3)
            or not np.isfinite(poses).all() or not np.isfinite(k).all()):
        raise ValueError(f"Incomplete GMR study in {folder}")
    if folder.name == "joy" and not np.isin([JOY_STOP - 1, JOY_STOP], idx).all():
        raise ValueError("Missing GMR samples at the first and second laugh boundary")


def run(root, videos, *, gnm_python=None, workers=4, start="decode", through="register"):
    root = Path(root).resolve()
    if STAGES.index(start) > STAGES.index(through) or workers < 1:
        raise ValueError("Invalid study schedule")
    mesh, receipt = sources(root, videos)
    # Preserve the five original study receipts when adding a low-angle pair.
    # The joint registration of the two arches uses the finished actor.
    for name, dental in (("sweeps", False), ("dental", True)):
        subset = {k: p for k, p in videos.items() if (k in ARCHES) == dental}
        if not subset:
            continue
        other = root / ("sweeps" if dental else "dental") / "inputs.json"
        if other.is_file():
            previous = json.loads(other.read_text(encoding="utf-8"))["sha256"]
            if set(previous.values()).intersection(receipt["sha256"][k] for k in subset):
                raise ValueError("A dental sweep must be distinct from every expression study")
        group = dict(receipt)
        for key in ("source", "sha256"):
            group[key] = {k: receipt[key][k] for k in subset}
        _run_group(root, root / name, mesh, subset, group, gnm_python, workers, start, through)


def _run_group(root, dest, mesh, videos, receipt, gnm_python, workers, start, through):
    record = dest / "inputs.json"
    if record.exists():
        if json.loads(record.read_text(encoding="utf-8")) != receipt:
            raise ValueError("Inconsistent study sources or actor")
    elif start == "decode":
        dest.mkdir()
        _write(record, receipt)
    else:
        raise FileNotFoundError(record)
    folders = [dest / role for role in ROLES if role in videos]
    for step in STAGES[:STAGES.index(start)]:
        path = dest / f"{step}.json"
        if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != receipt:
            raise ValueError(f"Missing matching {step} receipt for the requested studies")
    for stage in STAGES[STAGES.index(start):STAGES.index(through) + 1]:
        done = dest / f"{stage}.json"
        if done.exists():
            raise FileExistsError(done)
        if stage == "decode":
            for folder in folders:
                folder.mkdir(exist_ok=True)
                measure(videos[folder.name], folder, mesh, workers)
                if folder.name not in PERFORMANCES:
                    stereo(folder, workers)
        elif stage == "predict":
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", JAX_PLATFORMS="cpu",
                       OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
            subprocess.run([str(gnm_python or sys.executable), "-B", "-u", "-m",
                            "gaussian_head_actor.raw.sweep_prediction", *map(str, folders)],
                           env=env, check=True)
        else:
            from .sweep_fit import register

            for folder in folders:
                check_predictions(folder)
            for folder in folders:
                if folder.name in ARCHES:
                    if not (folder / "stereo.npz").is_file():
                        raise ValueError("Missing dental camera observations")
                elif folder.name not in PERFORMANCES:
                    register(root, folder, receipt, workers)
                elif folder.name == "joy":
                    declare_joy_split(folder, receipt)
        _write(done, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for role in ROLES:
        parser.add_argument("--" + role.replace("_", "-"), type=Path)
    parser.add_argument("--gnm-python", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", choices=STAGES, default=STAGES[0])
    parser.add_argument("--through", choices=STAGES, default=STAGES[-1])
    args = parser.parse_args()
    videos = {key: getattr(args, key) for key in ROLES if getattr(args, key) is not None}
    run(args.run, videos, gnm_python=args.gnm_python, workers=args.workers, start=args.start, through=args.through)


if __name__ == "__main__":
    main()

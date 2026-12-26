# SPDX-License-Identifier: MIT
"""Measure a full-head brow performance and calibrate its 3D material transport."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .precision import GLR_PRESET, GLR_REFINEMENTS


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frames(clip):
    import cv2

    cap = cv2.VideoCapture(str(clip))
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 72 <= n <= 576:
            raise ValueError("Use a single 3 to 24 second performance at 24 fps")
        return n
    finally:
        cap.release()


def read_neutral(root):
    from .prepare import check_full_head

    movie = np.load(root / "neutral.npy", mmap_mode="r", allow_pickle=False)
    if movie.shape != (361, 720, 720, 3) or movie.dtype != np.uint8:
        raise ValueError("Expected the registered full-head neutral captures")
    image = movie[0].copy()
    check_full_head(image)
    return image


def pixels(image):
    return hashlib.sha256(memoryview(np.ascontiguousarray(image)).cast("B")).hexdigest()


def photos(clip, n):
    from .prepare import check_full_head, decode_video

    for index, image in enumerate(decode_video(clip, n)):
        try:
            check_full_head(image)
        except ValueError as exc:
            raise ValueError(f"Clipped or invalid head at frame {index}") from exc
        yield image


def track(clip, root, out, threads):
    """Measure both raw neutral and performance with identical detection and refinement."""
    import cv2

    from . import observations

    if out.exists() or out.suffix != ".npz":
        raise ValueError("Choose a new .npz observation path")
    if not 1 <= threads <= 64:
        raise ValueError("Choose 1 to 64 CPU threads")
    n = frames(clip)
    cv2.setNumThreads(1)
    out.parent.mkdir(exist_ok=True, parents=True)
    first = read_neutral(root)
    source = digest(clip)
    scene = digest(root / "scene.npz")
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / "raw.npy"
        raw = np.lib.format.open_memmap(path, "w+", np.uint8, (n + 1, 720, 720, 3))
        try:
            raw[0] = first
            for i, image in enumerate(photos(clip, n), 1):
                raw[i] = image
        finally:
            del raw
        observations._initialize(threads)
        ids, xy, sigma, ok = observations._infer((path, 0, n + 1))
    if not ok.all():
        raise ValueError(f"GLR detection failed at {np.flatnonzero(~ok) - 1} (reference is -1)")
    if digest(clip) != source:
        raise ValueError("Source changed during tracking")
    with out.open("xb") as stream:
        np.savez(
            stream,
            preset=GLR_PRESET,
            refinement_steps=GLR_REFINEMENTS,
            source=source,
            reference=pixels(first),
            scene=scene,
            landmark_indices=ids,
            xy=xy,
            sigma=sigma,
        )
    print(f"Tracked all {n} frames plus the raw neutral with {GLR_PRESET} + {GLR_REFINEMENTS}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("track", "fit"))
    p.add_argument("--clip", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--actor", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--focal", type=float)
    p.add_argument("--lift", type=int, nargs=2, metavar=("START", "STOP"))
    p.add_argument("--press", type=int, nargs=2, metavar=("START", "STOP"))
    a = p.parse_args()
    if a.mode == "track":
        track(a.clip, a.capture, a.tracks, a.threads)
    else:
        if any(v is None for v in (a.actor, a.out, a.focal, a.lift, a.press)):
            p.error("fit requires --actor, --out, --focal, --lift and --press")
        from .upper_solve import fit

        print(fit(a.actor, a.capture, a.clip, a.tracks, a.out, a.focal, a.lift, a.press))


if __name__ == "__main__":
    main()

"""Decode capture plates, estimate fractional strand coverage, and normalize backgrounds."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .tracking import read_config, segments, samples

BACKGROUND = np.array((38, 41, 46), dtype=np.float32)


def _smooth(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def matte(raw, *, macro=False):
    """Separate a nearly neutral cyclorama from fine dark hair and opaque tissue."""
    rgb = np.asarray(raw, dtype=np.float32)
    hi, lo = rgb.max(2), rgb.min(2)
    luma = (hi + lo) * 0.5
    chroma = hi - lo
    plate = (chroma < 9) & (luma > 162) & (luma < 235)
    if plate.sum() < 2400:
        plate = (chroma < 12) & (luma > 129) & (luma < 245)
    if macro:
        if plate.mean() < 0.035:
            return raw.copy()
        level, ref = 209, np.full(3, 209, "f")
    else:
        if not np.any(plate):
            raise ValueError("Expected pale, neutral background in the orbit and full-head captures")
        level = np.bincount(luma[plate].astype(int), minlength=256).argmax()
        ref = np.median(rgb[plate & (np.abs(luma - level) < 5)], axis=0)

    def box(x, n):
        return cv2.boxFilter(x.astype("f"), -1, (n, n))

    sample = (plate & (np.abs(luma - level) < 14)).astype("f")
    bias = box(sample * (luma - level), 79) / (box(sample, 79) + 0.041)
    background = ref[None, None] + bias[..., None]
    q = background.mean(2) - luma
    strong = ((q > 51) | (chroma > 23) | (q < -30)).astype("u1")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(strong)
    if count <= 1:
        raise ValueError("No head was detected against the plate")
    face = (labels == 1 + stats[1:, 4].argmax()).astype("u1")
    tissue = ((chroma > 26) & (rgb[..., 0] - rgb[..., 2] > 24)).astype("u1")
    core = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    fill = cv2.copyMakeBorder(core, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(fill, None, (0, 0), 2)
    islands = (fill[1:-1, 1:-1] != 2) & (box(tissue, 49) > 0.05)
    black = cv2.erode(luma, np.ones((11, 11), "u1")).clip(13, 48)
    hair = _smooth((q - 5) / 16) * ((q - 3) / (background.mean(2) - black - 3)).clip(0, 1)
    dense = _smooth((box(q > 88, 13) - 0.71) / 0.255) * _smooth((q - 76) / 81)
    alpha = np.maximum(np.maximum(hair, _smooth((chroma - 7) / 29)), dense)
    if macro:
        alpha[:610] = 1
        alpha[:, 55:665] = 1
    alpha[islands | ((chroma > 40) & (q < 125))] = 1
    alpha *= cv2.dilate(face, np.ones((49, 49), "u1"))
    a = alpha[..., None]
    straight = (rgb - (1 - a) * background) / np.maximum(a, 0.025)
    mix = _smooth(a / 0.59)
    strand = np.minimum(straight.clip(8, 255), black[..., None] + 7)
    fg = np.where(a < 0.008, 0, straight * mix + strand * (1 - mix)).clip(0, 255)
    return (
        np.rint(BACKGROUND + (np.rint(fg) - BACKGROUND) * (np.rint(a * 255) / 255)).clip(0, 255).astype("u1")
    )


def decode_video(path, count):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError(f"Expected a 24 fps capture: {path.name}")
        for i in range(count):
            ok, im = cap.read()
            if not ok or im.shape != (720, 720, 3):
                raise ValueError(f"Bad input at {path.name} frame {i}")
            yield im[:, :, ::-1].copy()
        if cap.grab():
            raise ValueError(f"Extra frames in {path.name}")
    finally:
        cap.release()


def _allocate(path, n):
    if path.exists():
        raise FileExistsError(path)
    return np.lib.format.open_memmap(path, "w+", dtype="u1", shape=(n, 720, 720, 3))


def _process(reader, dest, pool, *, macro=False, background=True):
    def work(item):
        i, img = item
        dest[i] = matte(img, macro=macro) if background else img

    # Bound outstanding RGB buffers on long videos.
    batch = []
    for item in enumerate(reader):
        batch.append(item)
        if len(batch) == 15:
            list(pool.map(work, batch))
            batch.clear()
    list(pool.map(work, batch))


def prepare(config, out, workers=4):
    config = Path(config).resolve()
    d = read_config(config)
    rows = segments(d)
    root = config.parent / d.get("asset_root", ".")
    movies = [root / d["horizontal"], root / d["vertical"], *d["dynamic_raw"], *d["held_raw"]]
    if len(rows) != 5 or len(d["dynamic_raw"]) != 5 or len(d["held_raw"]) != 4:
        raise ValueError("Expected two neutral passes, five performances and four held studies")
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    info = []
    for path in movies:
        with path.open("rb") as f:
            info.append(dict(file=path.name, sha256=hashlib.file_digest(f, "sha256").hexdigest()))
    (out / "sources.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    training = _allocate(out / "training.npy", rows[-1][1] + 361)
    neutral = _allocate(out / "neutral.npy", 361)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rgb in enumerate(decode_video(movies[0], 240)):
            neutral[i] = rgb
        for i, rgb in enumerate(decode_video(movies[1], 240)):
            if i % 2 == 0 or i == 239:
                neutral[240 + (i + 1) // 2] = rgb
        neutral.flush()
        _process(neutral, training[-361:], pool)
        training.flush()
        print("Neutral views ready", flush=True)
        for k, (a, b) in enumerate(rows):
            _process(
                decode_video(d["dynamic_raw"][k], b - a),
                training[a:b],
                pool,
                macro=(k == 4),
                background=(k != 0),
            )
            training.flush()
            print("Take", k + 1, b - a, flush=True)
        ids = set(samples(240))
        for j, path in enumerate(d["held_raw"], 1):
            raw = (im for i, im in enumerate(decode_video(path, 240)) if i in ids)
            held = _allocate(out / f"matte{j}.npy", len(ids))
            _process(raw, held, pool, macro=(j == 4))
            held.flush()
            print("Held", j, len(ids), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    prepare(args.config, args.out, args.workers)

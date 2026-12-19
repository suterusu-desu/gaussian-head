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
        # A close-up can have just a sliver of plate behind a curl. Neutral
        # teeth and eye whites inside the frame are not evidence of a plate.
        if not (plate[[0, -1]].any() or plate[:, [0, -1]].any()):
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
    # Flood the exterior of one head. Close cracks in the warm skin contour
    # (e.g. teeth in profile) but only the dense part of a curl can seal a hole.
    # Padding before closing keeps a nearby crop edge from joining the collar.
    warm = rgb[..., 0] - rgb[..., 2]
    skin = face & (warm > 19).astype("u1")
    skin = cv2.copyMakeBorder(skin, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    seal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, seal)[10:-10, 10:-10]
    bulk = box((q > 97) | (chroma > 28), 25) > 0.95
    solid = skin | (face & bulk.astype("u1"))
    fill = cv2.copyMakeBorder(solid, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    cv2.floodFill(fill, None, (0, 0), 2)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inside = cv2.erode((fill[1:-1, 1:-1] != 2).astype("u1"), disk) != 0
    result = np.empty_like(raw)
    result[:] = BACKGROUND
    result[inside] = raw[inside]

    # Unmix only the outer three-pixel rim and nearby loose strands. Project
    # edge RGB onto the local plate-to-skin color line. Using chroma alone
    # mistakes subsampled color on the plate side for fully opaque skin.
    nearby = cv2.dilate(face, np.ones((49, 49), "u1")) != 0
    edge = np.nonzero(nearby & ~inside & ((q > 4) | (warm > 5)))
    opaque_skin = inside & (warm > 18)
    weight = box(opaque_skin, 15)[edge]
    foreground = box(rgb * opaque_skin[..., None], 15)[edge] / np.maximum(weight[:, None], 0.0001)
    bg = background[edge]
    delta = foreground - bg
    norm = (delta * delta).sum(1)
    fit = (((rgb[edge] - bg) * delta).sum(1) / np.maximum(norm, 64)).clip(0, 1)
    confidence = _smooth(weight / 0.085) * _smooth((warm[edge] - 5) / 13)

    black = cv2.erode(luma, np.ones((11, 11), "u1"))[edge].clip(13, 48)
    d = q[edge]
    hair = _smooth((d - 4) / 13) * ((d - 2) / (bg.mean(1) - black - 2)).clip(0, 1)
    sheen = _smooth((box(q > 97, 13)[edge] - 0.60) / 0.33) * _smooth((d - 78) / 64)
    alpha = np.maximum(hair + confidence * np.maximum(fit - hair, 0), sheen)
    a = alpha[:, None]
    straight = (rgb[edge] - (1 - a) * bg) / np.maximum(a, 0.025)
    # The inverse mixture is ill-conditioned for a near-transparent wisp.
    mix = np.maximum(_smooth(a / 0.62), confidence[:, None])
    strand = np.minimum(straight.clip(8, 255), black[:, None] + 7)
    fg = mix * straight + (1 - mix) * strand
    result[edge] = np.rint(BACKGROUND + (fg.clip(0, 255) - BACKGROUND) * a).astype("u1")
    return result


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


def _process(reader, dest, pool, *, macro=False):
    def work(item):
        i, img = item
        dest[i] = matte(img, macro=macro)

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

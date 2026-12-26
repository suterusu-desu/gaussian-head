"""Decode capture plates, estimate fractional strand coverage, and normalize backgrounds."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .framing import registration_frame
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
        # Fit only neutral border pixels. Eye whites are inside the head in macro footage.
        plate = (chroma < 19) & (luma > 154) & (luma < 235)
        edge = np.zeros_like(plate)
        edge[[0, -1]] = True
        edge[:, [0, -1]] = True
        sample_edge = plate & edge
        if not (plate.any() or ((luma[edge] > 100) & (chroma[edge] < 22)).any()):
            return raw.copy()
        if sample_edge.sum() > 8:
            ref = np.median(rgb[sample_edge], axis=0)
        else:
            ref = np.full(3, 209, "f")
        level = np.mean(ref)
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
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    def closed(mask):
        fill = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        cv2.floodFill(fill, None, (0, 0), 2)
        return fill[1:-1, 1:-1] != 2

    # A bright notch beneath the chin can be narrower than the contour
    # sealing kernel. Keep its connected path to the plate even after closing.
    back = ((np.abs(q) < 21.0) & (chroma < 18)).astype("u1")
    backdrop = ~closed(1 - back)
    tissue = closed(skin) & ~backdrop
    # An enclosed lock can surround the backing even when no path to the
    # border remains. Distinguish those apertures from a narrow specular fiber.
    seed = luma * _smooth((29.0 - chroma) / 13.0)
    seed[tissue] = 0.0
    # Estimate how much neutral light reaches each ray between fibers.
    # Broad support is deliberately low-frequency. The actual transmittance
    # still follows the input at pixel resolution, including single wisps.
    light = _smooth((seed - 103.0) / 61.0)
    near = cv2.GaussianBlur(light, (17, 17), 2.35)
    remote = cv2.GaussianBlur(light, (43, 43), 8.0)
    surround = 1.0 - np.exp(-37.0 * remote)
    surround *= _smooth((remote - 0.002) / 0.012)
    # Keep a dense core intact even when surrounded on all sides.
    ray = _smooth((seed - 46.0) / 46.0)
    support = cv2.GaussianBlur(ray, (15, 15), 2.7)
    shine = np.maximum(ray, 1.0 - np.exp(-8.0 * support))
    exposure = np.maximum(1.0 - np.exp(-19.0 * near), surround * shine)
    exposure = np.maximum(exposure, light)
    if macro:
        distance = np.minimum(np.arange(raw.shape[1]), np.arange(raw.shape[1])[::-1])
        edge = _smooth((22.0 - distance.astype("f")) / 21.0)
        exposure = np.maximum(exposure, edge * shine)
    exposure[backdrop] = 1.0
    exposure *= _smooth(cv2.GaussianBlur(_smooth((seed - 69.0) / 32.0), (15, 15), 3.0) / 0.017)
    bulk = box((q > 97) | (chroma > 28), 25) > 0.95
    inside = closed(skin | (face & bulk.astype("u1")))
    interior = cv2.erode((inside & ~backdrop).astype("u1"), disk) != 0
    core = cv2.erode(tissue.astype("u1"), disk) != 0
    # A hole behind a curl cannot participate in an interior skin island.
    fixed = core | (interior & (exposure == 0.0))
    result = np.empty_like(raw)
    result[:] = BACKGROUND
    result[fixed] = raw[fixed]

    nearby = cv2.dilate(face, np.ones((65, 65), "u1")) != 0
    edge = np.nonzero(nearby & ~fixed)
    opaque_skin = core & (warm > 18)
    weight = box(opaque_skin, 15)[edge]
    foreground = box(rgb * opaque_skin[..., None], 15)[edge] / np.maximum(weight[:, None], 0.0001)
    bg = background[edge]
    delta = foreground - bg
    norm = (delta * delta).sum(1)
    fit = (((rgb[edge] - bg) * delta).sum(1) / np.maximum(norm, 64)).clip(0, 1)
    confidence = _smooth(weight / 0.085) * _smooth((warm[edge] - 5) / 13)

    black = np.minimum(luma[edge], 14.0)
    trans = ((luma[edge] - black) / (bg.mean(1) - black)).clip(0, 1)
    # Straight line in transmittance, with one end of the line at dark fiber.
    # Local maxima of the plate indicate negative space between hair strands.
    # Keep the sheen on an opaque strand outside the transmission region.
    near = exposure[edge]
    skin_alpha = np.maximum(fit, 1.0 - trans)
    fringe = np.clip(1.0 - trans, 0.0, 1.0)[:, None] * black[:, None] + trans[:, None] * BACKGROUND
    color = (1.0 - near[:, None]) * rgb[edge] + near[:, None] * fringe
    edge_skin = rgb[edge] + (1.0 - skin_alpha[:, None]) * (BACKGROUND - bg)
    result[edge] = np.rint(color + confidence[:, None] * (edge_skin - color)).clip(0, 255).astype("u1")
    return result


def decode_video(path, count, *, portrait=False):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError(f"Expected a 24 fps capture: {path.name}")
        shape = None
        for i in range(count):
            ok, im = cap.read()
            if not ok or (im.shape != (720, 720, 3) and not (portrait and im.shape == (960, 720, 3))):
                raise ValueError(f"Bad input at {path.name} frame {i}")
            if i and shape != im.shape:
                raise ValueError("Capture dimensions changed within a take")
            shape = im.shape
            yield im[:, :, ::-1].copy()
        if cap.grab():
            raise ValueError(f"Extra frames in {path.name}")
    finally:
        cap.release()


def _allocate(path, n, height=720):
    if path.exists():
        raise FileExistsError(path)
    return np.lib.format.open_memmap(path, "w+", dtype="u1", shape=(n, height, 720, 3))


def _held_images(path, ids, native_path):
    """Save the native study beside its proxy for fine appearance supervision."""
    native = None
    index = 0
    for i, frame in enumerate(decode_video(path, 240, portrait=True)):
        if i not in ids:
            continue
        if frame.shape[0] == 960:
            if native is None:
                native = _allocate(native_path, len(ids), height=960)
            native[index] = frame
        yield registration_frame(frame)
        index += 1
    if native is not None:
        native.flush()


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


def check_full_head(frame):
    """Reject clipped hair or skin on a pale studio plate, even on an unsampled frame."""
    for edge in (frame[:4], frame[-4:], frame[:, :4].transpose(1, 0, 2), frame[:, -4:].transpose(1, 0, 2)):
        gray = cv2.cvtColor(edge, cv2.COLOR_RGB2GRAY)
        plate = cv2.dilate(cv2.medianBlur(gray, 5), np.ones((4, 51), "u1"))
        if gray.min() < 147 or np.ptp(edge, axis=2).max() >= 26 or cv2.subtract(plate, gray).max() >= 26:
            raise ValueError("Expected a clear full-head studio margin on every frame")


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
    full_head = d.get("full_head", False)
    if full_head:
        counts = [240, 240, *(b - a for a, b in rows), *([240] * 4)]
        for j, (path, count) in enumerate(zip(movies, counts, strict=True)):
            for i, frame in enumerate(decode_video(path, count, portrait=j >= 7)):
                try:
                    check_full_head(frame)
                except ValueError as exc:
                    raise ValueError(f"{path.name} frame {i}: {exc}") from exc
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
                macro=(k == 4 and not full_head),
            )
            training.flush()
            print("Take", k + 1, b - a, flush=True)
        ids = set(samples(240))
        for j, path in enumerate(d["held_raw"], 1):
            raw = _held_images(path, ids, out / f"native{j}.npy")
            held = _allocate(out / f"matte{j}.npy", len(ids))
            _process(raw, held, pool, macro=(j == 4 and not full_head))
            held.flush()
            print("Held", j, len(ids), flush=True)
    if full_head:
        (out / "full_head.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    prepare(args.config, args.out, args.workers)

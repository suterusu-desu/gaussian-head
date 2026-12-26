# SPDX-License-Identifier: MIT
"""Resolve source observations without relying on clip cadence, row numbers or a previous fit."""

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_sources(path, seq):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    dynamic = config["dynamic_raw"]
    held = config["held_raw"]
    if len(dynamic) != len(seq.split.segments) or len(held) + 1 != len(seq.meas):
        raise ValueError("Capture observations and raw video counts differ")
    root = path.parent / config.get("asset_root", ".")
    videos = [(root / p).resolve() for p in [config["horizontal"], config["vertical"], *dynamic, *held]]
    registry = seq.paths.training_frames.parent / "sources.json"
    source_info = []
    registered = None
    if registry.exists():
        # A file may be renamed, but assigning its pixels to another capture's frame sequence
        # silently corrupts the stereo observations. Bind the full ordered acquisition by content.
        registered = [item["sha256"] for item in json.loads(registry.read_text(encoding="utf-8-sig"))]
        if len(registered) != len(videos):
            raise ValueError("Raw source count differs from the capture registry")
    for index, video in enumerate(videos):
        value = digest(video)
        if registered is not None and registered[index] != value:
            raise ValueError("Mismatching raw source digest for " + video.name)
        source_info.append({"file": video.name, "sha256": value, "registered": registered is not None})
    # The two neutral orbit videos were used upstream. No fabricated correspondence to an oral frame.
    return videos[2:], source_info


def mapping(seq, ids, evaluation=False, source_ids=None):
    ids = np.asarray(ids, dtype=np.int64)
    if len(np.unique(ids)) != len(ids) or np.any((ids < 0) | (ids >= seq.size)):
        raise ValueError("Invalid observation indices")
    if not np.all(seq.check[ids] == evaluation):
        raise ValueError("Refusing to mix training and held-out observations")
    n = len(seq.split.segments)
    frame = np.concatenate([entry["frame"] for entry in seq.meas])
    if frame.shape != (seq.size,) or not np.issubdtype(frame.dtype, np.integer):
        raise ValueError("Explicit integer frame correspondence is required")
    take = np.concatenate(
        [seq.meas[0]["take"], *[np.full(len(obs["frame"]), n + j + 1) for j, obs in enumerate(seq.meas[1:])]]
    )
    for j, obs in enumerate(seq.meas[1:], 1):
        if not np.array_equal(obs["index"], seq.row[seq.kind == j]):
            raise ValueError("Inconsistent held view index")
        fit = seq.fits[j]
        if "f" in fit and not np.array_equal(fit["f"][obs["index"]], obs["frame"]):
            raise ValueError("Held camera mapping and raw frame mapping disagree")
    if not np.array_equal(take, seq.group):
        raise ValueError("Raw take order differs from capture registration")
    if source_ids is None:
        source_ids = range(len(seq.ranges))
    if len(source_ids) != len(seq.ranges) or np.any((take < 1) | (take > len(source_ids)) | (frame < 0)):
        raise ValueError("Invalid raw frame registration")
    # Validate the whole acquisition before subsetting it. A second take can be a renamed
    # copy of the same video, so a unique registration row need not be a unique exposure.
    exposed = set()
    for t, f in zip(take, frame, strict=True):
        key = source_ids[int(t) - 1], int(f)
        if key in exposed:
            raise ValueError("Repeated raw exposure in capture registration")
        exposed.add(key)
    by_video = [{} for _ in seq.ranges]
    for i in ids:
        f = int(frame[i])
        selected = by_video[take[i] - 1]
        if f < 0 or f in selected:
            raise ValueError("Invalid or repeated raw frame")
        selected[f] = int(i)
    return by_video


def decode(seq, ids, sources, evaluation=False, source_ids=None):
    import cv2

    for video, selected in zip(sources, mapping(seq, ids, evaluation, source_ids), strict=True):
        if not selected:
            continue
        capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        if not capture.isOpened():
            raise OSError("Could not open " + video.name)
        try:
            native = None
            dimensions = None
            for f in range(max(selected) + 1):
                if not capture.grab():
                    raise OSError(f"Raw frame {f} could not be decoded from {video.name}")
                if f not in selected:
                    continue
                ok, bgr = capture.retrieve()
                i = selected[f]
                held = int(seq.kind[i])
                if not ok or (bgr.shape != (720, 720, 3) and not (held and bgr.shape == (960, 720, 3))):
                    raise ValueError("Unsupported registered camera raster")
                if dimensions is not None and bgr.shape != dimensions:
                    raise ValueError("Capture dimensions changed within a take")
                dimensions = bgr.shape
                raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if raw.shape[0] != 720:
                    if native is None:
                        companion = seq.paths.training_frames.parent / f"native{held}.npy"
                        native = (
                            np.load(companion, mmap_mode="r", allow_pickle=False)
                            if companion.is_file()
                            else False
                        )
                    if native is not False and not np.array_equal(native[seq.row[i]], raw):
                        raise ValueError("Original RGB does not match the registered native sensor")
                yield i, raw
        finally:
            capture.release()


def smooth(x):
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def sensor(K, raw):
    if raw.shape[:2] == (720, 720):
        return K
    from gaussian_head_actor.raw.framing import sensor_intrinsics

    return sensor_intrinsics(K, raw.shape[:2])


def observation(seq, i, raw, scale, clip=True):
    points = np.asarray(seq.observed["lip_xy"][i], dtype="f")
    if not np.isfinite(points).all() or points.shape[0] != 2:
        raise ValueError("Missing lip correspondence")
    if raw.shape[:2] != (720, 720):
        transform = sensor(np.eye(3, dtype="f"), raw)
        points = points @ transform[:2, :2].T + transform[:2, 2]
    if not 0.35 < scale < 15.0:
        raise ValueError("Invalid projected millimetre scale")
    left, top = np.maximum(0, np.floor(points.min(axis=(0, 1)) - 4.0 * scale)).astype(int)
    right, bottom = np.minimum(raw.shape[1::-1], np.ceil(points.max(axis=(0, 1)) + 4.0 * scale)).astype(int)
    if right - left < 6 or bottom - top < 6:
        raise ValueError("Empty observed mouth")
    target = raw[top:bottom, left:right]
    if raw.shape[:2] == (720, 720):
        mat = seq.image(i)[top:bottom, left:right]
        change = np.mean(np.abs(target.astype("f") - mat), axis=2)
    else:
        # Estimate the matte discrepancy on the registration sensor. Lift confidence,
        # never colour, to the native raster in pixel-edge coordinates.
        import cv2

        from gaussian_head_actor.raw.framing import registration_frame

        plate = registration_frame(raw)
        difference = np.mean(np.abs(plate.astype("f") - seq.image(i)), axis=2)
        px, py = np.meshgrid(np.arange(left, right, dtype="f"), np.arange(top, bottom, dtype="f"))
        native = np.stack([px + 0.5, py + 0.5], axis=2)
        grid = (native - transform[:2, 2]) @ np.linalg.inv(transform[:2, :2]).T - 0.5
        change = cv2.remap(
            difference,
            grid.astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    # Raw RGB is the entire target. The matte only identifies unreliable contours where
    # the background has been replaced. No alpha-blended plate colour enters the loss.
    support = (1.0 - smooth((change - 6.0) / 20.0)) if clip else np.ones_like(change)
    u = np.arange(left, right) + 0.5
    y = np.arange(top, bottom)[:, None] + 0.5
    high, low = [np.interp(u, *r[np.argsort(r[:, 0])].T) for r in points]
    s = np.minimum(y - high, low - y)
    s = np.minimum(s, np.minimum(u - points[:, :, 0].min(), points[:, :, 0].max() - u)) / scale
    weight = support * (0.12 + 0.88 * smooth((s + 2.7) / 3.0))
    return {
        "goal": np.ascontiguousarray(target, dtype="f") / 255.0,
        "mask": weight.astype("f"),
        "box": np.array([left, top], "i"),
        "matte_error": float(change.mean()),
        "support": float(support.mean()),
    }


def candidates(seq, measures, scales, camera_dir, budget):
    """Select diverse physical poses and views using only the nonreserved geometry."""
    train = ~seq.check
    x = np.asarray(measures)
    use = (
        train
        & np.isfinite(x).all(1)
        & np.isfinite(seq.observed["lip_xy"]).all((1, 2, 3))
        & (x[:, 21] > 5.0)
        & (seq.observed["lip_conf"] > 0.35)
        & (~seq.observed["lip_closed"])
        & (seq.observed["lip_gap"] > 2.0 * scales)
        & (np.abs(camera_dir[:, 0]) < 0.86)
    )
    eligible = np.flatnonzero(use)
    if len(eligible) < 12:
        raise ValueError("Need more independent calibrated views of an open mouth")
    # Normalizations are physical tolerances for nearest-neighbour coverage. Stratify
    # dynamic and stereo so a held grin cannot crowd out novel speech articulations.
    m = x[:, [0, 2, 3, 4, 5, 6, 10, 11, 20]]
    m = m / np.array([7.0, 6.0, 5.0, 4.0, 4.0, 6.0, 2.0, 3.0, 3.0])
    feat = np.column_stack([m, camera_dir[:, :2] / np.array([0.22, 0.18]), np.log(scales.clip(0.1)) / 0.38])
    confidence = np.clip(seq.observed["lip_conf"], 0.1, 1.0)
    uniform = 0.45 + 0.55 * confidence
    quality = uniform * (0.42 + 0.58 * smooth((x[:, 21] - 5.0) / 7.0))
    quality *= 0.70 + 0.30 * smooth((0.86 - np.abs(camera_dir[:, 0])) / 0.38)
    quality *= np.clip(scales / 3.0, 0.78, 1.28)

    def sample(indices, requested):
        if not requested or not len(indices):
            return []
        f = feat[indices]
        q = quality[indices]
        # First centre has high exposure/quality close to the mode. Subsequent centres
        # greedily cover the most distant unrepresented portions of the distribution.
        distance = 1.0 / (1.0 + np.mean((f - np.median(f, 0)) ** 2, 1))
        available = np.ones(len(indices), bool)
        answer = []
        for j in range(min(requested, len(indices))):
            k = np.argmax(np.where(available, q * (0.018 + distance), -np.inf))
            if not available[k]:
                break
            available[k] = False
            answer.append(int(indices[k]))
            d = np.sum((f - f[k]) ** 2, 1)
            distance = d if j == 0 else np.minimum(distance, d)
        return answer

    dyn = eligible[seq.kind[eligible] == 0]
    holds = eligible[seq.kind[eligible] > 0]
    nh = min(len(holds), max(round(budget * 0.25), budget - len(dyn)))
    nd = min(len(dyn), budget - nh)
    chosen = np.asarray(sorted(sample(dyn, nd) + sample(holds, nh)), dtype=int)
    if np.any(seq.check[chosen]):
        raise RuntimeError("Split guard failed")
    return chosen

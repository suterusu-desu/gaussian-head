# SPDX-License-Identifier: MIT
"""Read-only full-cadence GLR observation of the square, full-head gaze study."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..precision import GLR_REFINEMENTS, check_glr
from ..tracking import Landmarks, read_config, samples


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_archive(path, **arrays):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Choose a new .npz path for this sidecar")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    return path


def _prior(path):
    """The observation pass already saw all 81 sampled frames, even rejected fixations."""
    directory = path.parent
    files = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    full = json.loads((directory / "full_head.json").read_text(encoding="utf-8"))
    if len(files) != 11 or files != full or (directory / "native4.npy").exists():
        raise ValueError("Expected a validated, square full-head gaze study")
    with np.load(directory / "tracked4.npz") as tracked:
        ids = samples(240)
        if not np.array_equal(ids, tracked["f"]):
            raise ValueError("Wrong gaze sampling grid")
    with np.load(path) as prior:
        check_glr(prior)
        lm = prior["landmark_indices"]
        if (lm.shape != (729,) or lm.dtype.kind not in "iu" or len(np.unique(lm)) != 729
                or not np.array_equal(prior["stereo4_ok"], np.ones(len(ids), bool))):
            raise ValueError("Incomplete GNM v4 gaze landmarks")
        data = {"lm": lm, "preset": prior["preset"], "refinement_steps": prior["refinement_steps"],
                    "source_hash": files[-1]["sha256"], "prior": digest(path), "frame": np.arange(240),
                    "cached": np.isin(np.arange(240), ids)}
        return data, prior["stereo4_xy"], prior["stereo4_sig"]


def _validate(xy, sigma):
    if (xy.shape != (240, 729, 2) or sigma.shape != xy.shape[:2]
            or xy.dtype.kind != "f" or sigma.dtype.kind != "f"
            or not np.isfinite(xy).all() or not np.isfinite(sigma).all() or np.any(sigma < 0)):
        raise ValueError("Invalid full-cadence GLR observations")


def load_observations(path, prior):
    metadata, xy, sigma = _prior(Path(prior))
    with np.load(path) as z:
        for k, v in metadata.items():
            if not np.array_equal(z[k], v):
                raise ValueError(f"GLR source or topology mismatch ({k})")
        if not np.array_equal(z["done"], np.ones(240, bool)):
            raise ValueError("Incomplete gaze observations")
        points, sigmas = z["xy"], z["sigma"]
    _validate(points, sigmas)
    cached = metadata["cached"]
    if not np.array_equal(xy, points[cached]) or not np.array_equal(sigma, sigmas[cached]):
        raise ValueError("Cached gaze measurements changed")
    return {**metadata, "xy": points.astype(float), "sigma": sigmas.astype(float)}


def _predict(model, detector, rgb):
    from gnm.prediction.predictors.core import rectangle

    from ..prepare import matte

    # Match raw.observations. The 478-point detector supplies a box only.
    points = detector.detect(rgb)[0].astype("f")
    box = rectangle.Rectangle.from_points(points)
    result = model.predict_from_image(matte(rgb), roi=model.roi_from_box(box), refinement_steps=GLR_REFINEMENTS)
    return result.image_coordinates[0], result.image_sigmas[0].reshape(729, -1).mean(axis=1)


def observe(config, out, *, threads=2):
    import cv2

    from .. import observations
    from ..prepare import decode_video

    config = Path(config)
    if Path(out).exists():
        raise FileExistsError(out)
    raw = read_config(config)
    if not raw.get("full_head") or not raw.get("measure_gaze_holds") or len(raw["held_raw"]) != 4:
        raise ValueError("Requires the full-head measured gaze protocol")
    data, old_xy, old_sigma = _prior(config.parent / "capture" / "glr729_landmarks.npz")
    source = raw["held_raw"][-1]
    if digest(source) != data["source_hash"]:
        raise ValueError("Raw gaze film differs from the registered source")
    cv2.setNumThreads(1)
    observations._initialize(threads)
    model = observations._model
    if not np.array_equal(model.decoder.metadata.landmark_indices, data["lm"]):
        raise ValueError("Mismatched GLR landmark order")
    detector = Landmarks(raw["mesh_tflite"])
    done = data["cached"].copy()
    xy = np.empty((240, 729, 2), dtype="f")
    sigma = np.empty((240, 729), dtype="f")
    xy[done], sigma[done] = old_xy, old_sigma
    for i, image in enumerate(decode_video(source, 240)):
        if not done[i]:
            xy[i], sigma[i] = _predict(model, detector, image)
            done[i] = True
            if done.sum() % 12 == 0:
                print(f"Measured {done.sum()}/240 gaze frames", flush=True)
    _validate(xy, sigma)
    return write_archive(out, **data, xy=xy, sigma=sigma, done=done)

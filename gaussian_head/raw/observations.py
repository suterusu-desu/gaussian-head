"""Measure the five performances, frontal reference and held studies in GLR v4 order."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .precision import GLR_PRESET, GLR_REFINEMENTS


def _initialize(threads):
    from gnm import gnm_specs
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks
    from gnm.prediction.predictors.backends.tflite import TFLiteOptions
    from gnm.prediction.predictors.detectors.iterative_detector import IterativeDetector
    from gnm.shape import gnm_numpy

    global _model, _detect
    _model = landmarks.LandmarkModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.VIT_LARGE,
        backend_options=TFLiteOptions(accelerator="cpu", num_threads=threads),
    )
    _detect = IterativeDetector(model=_model)


def _infer(job):
    """Use the independent 478 track for the initial box only.

    Every observation and its refined ROI are recomputed by GLR ViT-L.
    Never carry a box across a cut or use future frames to initialize a hold.
    """
    from gnm.prediction.predictors.core import rectangle
    from .framing import PORTRAIT_FROM_PROXY

    path, start, end, *options = job
    hints, native = options if options else (None, False)
    sensor = np.asarray(PORTRAIT_FROM_PROXY, dtype="f") if native else np.eye(3, dtype="f")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    landmarks = np.asarray(_model.decoder.metadata.landmark_indices, dtype=np.int64)
    if len(landmarks) != 729:
        raise ValueError("Expected GLR 729-point landmark topology")
    xy = np.zeros((end - start, 729, 2), "f")
    sigma = np.full((end - start, 729), 999.0, "f")
    ok = np.zeros(end - start, bool)
    for j, i in enumerate(range(start, end)):
        image = arr[i].copy()
        box = None
        if hints is not None:
            p = hints[j] * sensor[0, 0] + sensor[:2, 2]
            if np.isfinite(p).all() and np.ptp(p, axis=0).min() > 32:
                box = rectangle.Rectangle.from_points(p)
        if box is None:
            boxes = _detect.predict_from_image(image)
            if not len(boxes):
                continue
            box = boxes[0]
        pred = _model.predict_from_image(image, roi=_model.roi_from_box(box), refinement_steps=GLR_REFINEMENTS)
        xy[j] = (pred.image_coordinates[0] - sensor[:2, 2]) / sensor[0, 0]
        sigma[j] = pred.image_sigmas[0].reshape(729, -1).mean(axis=1) / sensor[0, 0]
        ok[j] = np.isfinite(xy[j]).all() and np.isfinite(sigma[j]).all()
    return landmarks, xy, sigma, ok


def measure(root, workers=1, threads=6):
    train = root / "training.npy"
    hints = np.load(root / "features.npz")["xy"]
    jobs = [(train, a, b, hints, False) for a, b in
            [(0, 192), (192, 432), (432, 672), (672, 912), (912, 1152)]]
    jobs.append((train, 1152, 1153, None, False))
    for k in range(1, 5):
        native = root / f"native{k}.npy"
        frames = native if native.exists() else root / f"matte{k}.npy"
        jobs.append((frames, 0, 81, np.load(root / f"tracked{k}.npz")["xy"], native.exists()))
    out = root / "glr729_landmarks.npz"
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(workers, initializer=_initialize, initargs=(threads,)) as pool:
        tasks = []
        for path, a, b, points, native in jobs:
            group = []
            for j in range(a, b, 24):
                stop = min(j + 24, b)
                boxes = None if points is None else points[j:stop]
                group.append(pool.submit(_infer, (path, j, stop, boxes, native)))
            tasks.append(group)
        groups = []
        result = {"preset": GLR_PRESET, "refinement_steps": GLR_REFINEMENTS}
        for i, group in enumerate(tasks):
            xs = []
            for job in group:
                xs.append(job.result())
                print("GLR ViT-L", i + 1, len(xs), "/", len(group), flush=True)
            if i == 0:
                result["landmark_indices"] = xs[0][0]
            for record in xs:
                np.testing.assert_array_equal(record[0], result["landmark_indices"])
            data = {
                key: np.concatenate([row[j] for row in xs]) for j, key in enumerate(("xy", "sig", "ok"), 1)
            }
            print("GLR", i + 1, int(data["ok"].sum()), "/", len(data["ok"]), flush=True)
            if not data["ok"].all():
                raise ValueError(f"Missing GLR v4 observations in group {i + 1}")
            if i < 5:
                groups.append(data)
            elif i == 5:
                result.update(neu0_xy=data["xy"][0], neu0_sig=data["sig"][0])
            else:
                result.update({f"stereo{i - 5}_{key}": val for key, val in data.items()})
        for key in ("xy", "sig", "ok"):
            result[f"dyn_{key}"] = np.concatenate([q[key] for q in groups])
    np.savez_compressed(out, **result)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    print(measure(args.capture, args.workers, args.threads))

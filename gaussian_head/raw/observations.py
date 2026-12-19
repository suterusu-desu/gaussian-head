"""Measure the five performances, frontal reference and held studies in GLR v4 order."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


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
        preset=catalog.LandmarkModelPreset.EDGE_XXS,
        backend_options=TFLiteOptions(accelerator="cpu", num_threads=threads),
    )
    _detect = IterativeDetector(model=_model)


def _infer(job):
    path, start, end = job
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    landmarks = np.asarray(_model.decoder.metadata.landmark_indices, dtype=np.int64)
    if len(landmarks) != 729:
        raise ValueError("Expected GLR 729-point landmark topology")
    xy = np.zeros((end - start, 729, 2), "f")
    sigma = np.full((end - start, 729), 999.0, "f")
    ok = np.zeros(end - start, bool)
    last = None
    for j, i in enumerate(range(start, end)):
        image = arr[i].copy()
        boxes = _detect.predict_from_image(image)
        if len(boxes):
            last = boxes[0]
        if last is None:
            continue
        pred = _model.predict_from_image(image, roi=_model.roi_from_box(last))
        xy[j] = pred.image_coordinates[0]
        sigma[j] = pred.image_sigmas[0].reshape(729, -1).mean(axis=1)
        ok[j] = np.isfinite(xy[j]).all() and np.isfinite(sigma[j]).all()
    return landmarks, xy, sigma, ok


def measure(root, workers=4, threads=2):
    train = root / "training.npy"
    jobs = [
        (train, a, b) for a, b in [(0, 192), (192, 432), (432, 672), (672, 912), (912, 1152), (1152, 1153)]
    ]
    jobs.extend((root / f"matte{k}.npy", 0, 81) for k in range(1, 5))
    out = root / "glr729_landmarks.npz"
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(workers, initializer=_initialize, initargs=(threads,)) as pool:
        tasks = []
        for path, a, b in jobs:
            tasks.append([pool.submit(_infer, (path, j, min(j + 24, b))) for j in range(a, b, 24)])
        groups = []
        result = {}
        for i, group in enumerate(tasks):
            xs = [job.result() for job in group]
            if i == 0:
                result["landmark_indices"] = xs[0][0]
            for record in xs:
                np.testing.assert_array_equal(record[0], result["landmark_indices"])
            data = {
                key: np.concatenate([row[j] for row in xs]) for j, key in enumerate(("xy", "sig", "ok"), 1)
            }
            print("GLR", i + 1, int(data["ok"].sum()), "/", len(data["ok"]), flush=True)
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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(measure(args.capture, args.workers, args.threads))

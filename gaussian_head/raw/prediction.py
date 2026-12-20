"""GNM v4 camera-conditioned prediction and calibrated multiview / temporal fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .precision import check_glr, check_glr_file


def keyframes(xy):
    """Include high-speed transitions along with uniform samples and both endpoints."""
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=2)
    fast = np.percentile(speed, 85, axis=1).argsort()[-14:] + 1
    return np.unique(np.r_[np.arange(0, len(xy), 8), fast, len(xy) - 1])


def calibrated_predictor(*, workers=None):
    from ..fit import _prediction_options
    from gnm import gnm_specs
    from gnm.shape import gnm_numpy
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors.core import camera, rectangle

    options = _prediction_options("cpu")
    if workers is not None:
        from gnm.prediction.predictors.backends.tflite import TFLiteOptions
        options = dict(backend_options=TFLiteOptions(accelerator="cpu", num_threads=workers))
    model = gmr.GMRModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
        **options,
    )

    def infer(image, xy, K):
        valid = np.isfinite(xy).all(axis=-1)
        box = rectangle.Rectangle.from_points(xy[valid])
        roi = model.roi_from_box(box)
        intrinsic = camera.PinholeIntrinsics(camera_to_image=K[None].astype(np.float32))
        pred = model.predict_from_rois([image], [roi], camera_to_image=intrinsic.crop([roi]))
        e = np.asarray(pred.expression[0], dtype=np.float32)
        if e.shape != (383,) or not np.isfinite(e).all():
            raise ValueError("Invalid calibrated GMR prediction")
        return e

    return infer


def predict(root, tracks):
    infer = calibrated_predictor()
    glr = np.load(root / "glr729_landmarks.npz")
    check_glr(glr)
    frames = np.load(root / "training.npy", "r")
    K = np.load(root / "scene.npz")["K"][0]
    for k in range(1, 4):
        fit = np.load(root / f"fit{k}.npz")
        ids = np.flatnonzero((fit["valid"] > 0) & glr[f"stereo{k}_ok"])
        i = ids[np.argmin(np.abs(fit["yaw"][ids]))]
        native = root / f"native{k}.npy"
        points, camera = glr[f"stereo{k}_xy"][i], fit["K"]
        if native.exists():
            from .framing import PORTRAIT_FROM_PROXY, sensor_intrinsics
            frame = np.load(native, "r")[i]
            sensor = np.asarray(PORTRAIT_FROM_PROXY, dtype="f")
            points = points * sensor[0, 0] + sensor[:2, 2]
            camera = sensor_intrinsics(camera, frame.shape[:2])
        else:
            frame = np.load(root / f"matte{k}.npy", "r")[i]
        estimate = infer(frame, points, camera)
        np.savez(tracks / f"initial{k}.npz", estimate=estimate, frame=i)
        print("held", k, i, flush=True)
    for k, a, b in segments():
        if not glr["dyn_ok"][a:b].all():
            raise ValueError(f"Missing GLR observations in take {k}")
        xy = glr["dyn_xy"][a:b]
        keys = keyframes(xy)
        estimates = np.stack([infer(frames[a + i], xy[i], K) for i in keys])
        np.savez(tracks / f"gmr{k}.npz", keyframes=keys, gmr=estimates)
        print("dynamic", k, len(keys), flush=True)


def segments():
    cuts = (0, 192, 432, 672, 912, 1152)
    return [(i + 1, a, b) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]


def fit_inputs(root, field, groups, *, create=False):
    """A partial temporal solve may only reuse poses from the same measurements."""
    from .pipeline import _write

    tracks = root / "tracks"
    receipt = tracks / "fit-inputs.json"
    check_glr_file(root / "glr729_landmarks.npz")
    if not receipt.is_file():
        if any(tracks.glob("stereo*.npz")) or any(tracks.glob("temporal*.npz")):
            raise ValueError("Existing prediction fit lacks its input receipt. Use a fresh build.")
        if not create:
            return False
    if groups is None:
        raise ValueError("Supply --vertex-groups-dir from the GNM prediction package")
    paths = [root / (name + ".npz") for name in ("subject", "aligned", "scene", "glr729_landmarks")]
    paths.extend(root / f"fit{k}.npz" for k in range(1, 5))
    paths.extend(tracks / f"initial{k}.npz" for k in range(1, 4))
    paths.extend(tracks / f"gmr{k}.npz" for k, _, _ in segments())
    paths.extend([field, groups / "eyelid_keepabove.npz"])

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    description = dict(
        version=1, cuts=[list(row) for row in segments()],
        inputs={str(p.resolve()): digest(p) for p in paths},
        portraits=[(root / f"native{k}.npy").is_file() for k in range(1, 5)],
    )
    if receipt.is_file():
        if json.loads(receipt.read_text(encoding="utf-8")) != description:
            raise ValueError("Prediction inputs changed. Use a fresh build before fitting more poses.")
    else:
        _write(receipt, description)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("field", type=Path)
    p.add_argument("--vertex-groups-dir", type=Path)
    p.add_argument("--only", choices=["predict", "fit"])
    args = p.parse_args()
    tracks = args.capture / "tracks"
    tracks.mkdir(exist_ok=True)
    if args.only != "fit" and not fit_inputs(args.capture, args.field, args.vertex_groups_dir):
        predict(args.capture, tracks)
    if args.only != "predict":
        from .prediction_fit import run

        run(args.capture, args.field, args.vertex_groups_dir)


if __name__ == "__main__":
    main()

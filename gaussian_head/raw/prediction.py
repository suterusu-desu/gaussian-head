"""GNM v4 camera-conditioned prediction and calibrated multiview / temporal fits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def keyframes(xy):
    """Include high-speed transitions along with uniform samples and both endpoints."""
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=2)
    fast = np.percentile(speed, 85, axis=1).argsort()[-14:] + 1
    return np.unique(np.r_[np.arange(0, len(xy), 8), fast, len(xy) - 1])


def predict(root, tracks):
    from ..fit import _prediction_options
    from gnm import gnm_specs
    from gnm.shape import gnm_numpy
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import gmr
    from gnm.prediction.predictors.core import camera, rectangle

    model = gmr.GMRModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
        **_prediction_options("cpu"),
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

    glr = np.load(root / "glr729_landmarks.npz")
    frames = np.load(root / "training.npy", "r")
    K = np.load(root / "scene.npz")["K"][0]
    for k in range(1, 4):
        fit = np.load(root / f"fit{k}.npz")
        ids = np.flatnonzero((fit["valid"] > 0) & glr[f"stereo{k}_ok"])
        i = ids[np.argmin(np.abs(fit["yaw"][ids]))]
        frame = np.load(root / f"matte{k}.npy", "r")[i]
        estimate = infer(frame, glr[f"stereo{k}_xy"][i], fit["K"])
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("field", type=Path)
    p.add_argument("--vertex-groups-dir", type=Path)
    p.add_argument("--only", choices=["predict", "fit"])
    args = p.parse_args()
    tracks = args.capture / "tracks"
    tracks.mkdir(exist_ok=True)
    if args.only != "fit":
        predict(args.capture, tracks)
    if args.only != "predict":
        from .prediction_fit import run

        run(args.capture, args.field, args.vertex_groups_dir)


if __name__ == "__main__":
    main()

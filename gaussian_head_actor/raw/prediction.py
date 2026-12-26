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
    K = np.load(root / "aligned.npz")["K"]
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


def resting_frames(fitted, basis, *, calm=0.35, least=8):
    """Frames where the measured expression moves the mesh by less than `calm` mm on average."""
    basis = basis[:, ::29].astype(np.float32)
    rest = np.linalg.norm(np.einsum("nk,kva->nva", fitted, basis), axis=2).mean(1) < calm
    if rest.sum() < least:
        raise ValueError(
            f"Only {rest.sum()} frames show a resting face, so the neutral expression cannot be calibrated. "
            "Start the takes with a relaxed face, closed lips and open eyes, as in the neutral orbit."
        )
    return rest


def resting_offsets(predicted, fitted, basis, cuts, *, calm=0.35, least=8):
    """Expression that the predictor adds to a face at rest, for each take and for all together.

    The detector and the fitted mesh place landmarks slightly differently. With
    the identity held fixed, the predictor bends the face to absorb that, so every
    posed frame shows another man. `fitted` codes start from his measured neutral.
    A take with fewer than `least` resting frames uses the offset of all takes.
    """
    rest, excess = resting_frames(fitted, basis, calm=calm, least=least), predicted - fitted
    common = np.median(excess[rest], axis=0)
    takes = [np.median(excess[a:b][rest[a:b]], axis=0) if rest[a:b].sum() >= least else common for _, a, b in cuts]
    return takes, common


def landmark_offsets(points, W, K, xy, sigma, rest, cuts, *, least=8):
    """Where the detector sees each landmark of a resting face, relative to the mesh, in mm.

    A mesh vertex matches a detected landmark only after this offset. A fit that
    leaves it out bends the resting face towards the detector's idea of a face.
    `points` are the mesh landmarks posed by the measured expression, and `rest`
    marks the resting frames. Returns one row for each take, measured in its own
    view, and a last row for all takes together that holds from any direction.
    """
    camera = np.einsum("nij,naj->nai", W[:, :3, :3], points) + W[:, None, :3, 3]
    ray = camera[..., :2] / camera[..., 2:]
    error = ((xy - K[:, None, :2, 2]) / K[:, (0, 1), (0, 1)][:, None] - ray) * camera[..., 2:]
    turn = W[:, None, :2, :3] - ray[..., None] * W[:, None, 2:3, :3]
    takes = {}
    for k, (_, a, b) in enumerate(cuts):
        ids = a + np.flatnonzero(rest[a:b])
        if len(ids) >= least:
            takes[k] = np.median(error[ids], 0), turn[ids].mean(0), np.median(sigma[ids], 0) < 8.5
    normal = 0.05 * np.eye(3) + sum(np.einsum("a,aij,aik->ajk", s, t, t) for _, t, s in takes.values())
    right = sum(np.einsum("a,aij,ai->aj", s, t, r) for r, t, s in takes.values())
    result = np.tile(np.linalg.solve(normal, right[..., None])[..., 0], (len(cuts) + 1, 1, 1))
    for k, (r, t, seen) in takes.items():
        across = t.transpose(0, 2, 1)
        flat = across @ np.linalg.solve(t @ across + 1e-3 * np.eye(2), r[..., None])
        result[k, seen] = flat[seen, :, 0]
    return result


def capture_offsets(root, vertices, basis):
    """`landmark_offsets` of a capture folder, for a rest mesh and its expression basis."""
    with np.load(root / "aligned.npz") as fit, np.load(root / "glr729_landmarks.npz") as glr:
        lm, e, W = glr["landmark_indices"], fit["e"], fit["W"]
        points = vertices[lm] + np.einsum("nk,kva->nva", e, basis[:, lm])
        return landmark_offsets(points, W, np.broadcast_to(fit["K"], (len(W), 3, 3)), glr["dyn_xy"],
                                glr["dyn_sig"], resting_frames(e, basis), segments())


def recenter(root, deploy, gaze=None):
    """Express all fitted poses relative to the resting face of the same person.

    Side views have an offset of their own, so each take uses its own resting
    frames. The studies turn around the head and use the offset of all takes.
    Gaze rows without landmarks keep their seed, which never had the offset.
    `gaze(name, e, fitted)` returns the gaze that the photographs of a track show.
    """
    tracks = root / "tracks"
    with np.load(root / "aligned.npz") as fit, np.load(root / "subject.npz") as subject:
        fitted, basis = fit["e"], subject["basis"]
    with np.load(root / "fit4.npz") as study, np.load(root / "glr729_landmarks.npz") as glr:
        seen = (study["valid"] > 0) & glr["stereo4_ok"]
    names = [f"temporal{k}" for k, _, _ in segments()]
    data = {}
    for name in [*names, *(f"stereo{k}" for k in range(1, 5))]:
        with np.load(tracks / f"{name}.npz") as track:
            data[name] = dict(track)
    takes, common = resting_offsets(
        np.concatenate([data[name]["raw_e"] for name in names]), fitted, basis, segments()
    )
    for name, track in data.items():
        rest = takes[names.index(name)] if name in names else common
        moved = seen[:, None] * rest if name == "stereo4" else rest
        e, g = (track["raw_e"] - moved).astype("f"), track["raw_g"]
        track.update(deploy(e, gaze(name, e, g) if gaze else g), rest_e=rest.astype("f"))
        temporary = tracks / f"{name}.next.npz"
        np.savez(temporary, **track)
        temporary.replace(tracks / f"{name}.npz")
        print("Resting expression removed from", name, round(float(np.linalg.norm(rest)), 1), flush=True)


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
    # Refuse a performance without a resting face now, not after hours of fitting.
    with np.load(args.capture / "aligned.npz") as fit, np.load(args.capture / "subject.npz") as subject:
        resting_frames(fit["e"], subject["basis"])
    if args.only != "fit" and not fit_inputs(args.capture, args.field, args.vertex_groups_dir):
        predict(args.capture, tracks)
    if args.only != "predict":
        from .prediction_fit import run

        run(args.capture, args.field, args.vertex_groups_dir)


if __name__ == "__main__":
    main()

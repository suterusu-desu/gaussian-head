"""Register optional full-head orbits and independent performances against one subject.

The input is a private JSON listing MP4s and their hashes. Only the actual video
and its role are used, never existing landmarks, cameras, poses or image crops.
CPU work can begin before the personalized neutral is available.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .pipeline import _write

STAGES = ("measure", "predict", "register")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def clips(source, exclude=()):
    source = Path(source).resolve()
    doc = read(source)
    if doc.get("fps") != 24 or not isinstance(doc.get("clips"), list) or not doc["clips"]:
        raise ValueError("Expected a nonempty 24 fps supplemental manifest")
    result, seen, ids = [], set(exclude), set()
    for item in doc["clips"]:
        key, role, count = item["id"], item["bucket"], item["frames"]
        if (not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", key)
                or key.lower() in ids or role not in ("orbit", "motion") or item.get("flags")
                or type(count) is not int or not 96 <= count <= 600):
            raise ValueError(f"Invalid, flagged or duplicate study {key}")
        p = (source.parent / item["path"]).resolve(strict=True)
        if p.suffix.lower() != ".mp4":
            raise ValueError("Expected MP4 video")
        sha = digest(p)
        if sha != item["sha256"] or sha in seen:
            raise ValueError(f"Changed or duplicated source {key}")
        seen.add(sha)
        ids.add(key.lower())
        row = dict(id=key, bucket=role, frames=count, path=str(p), sha256=sha)
        if "hold_frames" in item:
            window = item["hold_frames"]
            if (role != "motion" or not isinstance(window, list) or len(window) != 2
                    or any(type(x) is not int for x in window)
                    or not 0 <= window[0] < window[1] <= count):
                raise ValueError(f"Invalid motion reserve for {key}")
            row["hold_frames"] = window
        if "face_only" in item:
            if type(item["face_only"]) is not bool:
                raise ValueError("face_only must be boolean")
            row["face_only"] = item["face_only"]
        result.append(row)
    return result


def check_margin(im, *, face_only=False):
    """Test all four original sensor edges, including low-contrast wisps."""
    import cv2

    gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    mask = (gray < 147) | (cv2.subtract(im[..., 0], im[..., 2]) > 25)
    y, x = np.flatnonzero(mask.sum(1) >= 4), np.flatnonzero(mask.sum(0) >= 4)
    if not len(x) or not len(y):
        raise ValueError("Missing full-head foreground")
    margins = np.array([y[0], len(im) - 1 - y[-1], x[0], im.shape[1] - 1 - x[-1]])
    if margins.min() < 4:
        raise ValueError("Foreground touches frame margin")
    edges = [im[:4], im[-4:]]
    if face_only:
        # Keep the true margins and require a clear head envelope even if a
        # few pixels of an isolated dark curl reach a vertical sensor edge.
        if im.shape[1] < 32 or (mask[:, :14].sum(0) >= 50).any() or (mask[:, -14:].sum(0) >= 50).any():
            raise ValueError("Face-only study has inadequate lateral clearance")
        for side in (im[:, :4], im[:, -4:]):
            levels = cv2.cvtColor(side, cv2.COLOR_RGB2GRAY)
            affected = (levels < 178) | (np.ptp(side, 2) >= 26)
            if affected.any(1).sum() > 16:
                raise ValueError("Extended fringe touching sensor")
    else:
        edges.extend([im[:, :4].transpose(1, 0, 2), im[:, -4:].transpose(1, 0, 2)])
    for edge in edges:
        levels = cv2.cvtColor(edge, cv2.COLOR_RGB2GRAY)
        plate = cv2.dilate(cv2.medianBlur(levels, 5), np.ones((4, 51), "u1"))
        if cv2.subtract(plate, levels).max() >= 26 or levels.min() < 147 or np.ptp(edge, 2).max() >= 26:
            raise ValueError("Possible fringe touching sensor")
    return margins


def motion_hold(frames, count, window=None):
    if window is not None:
        return (frames >= window[0]) & (frames < window[1])
    return (frames >= count * 0.6) & (frames < count * 0.75)


def sample_indices(points, orbit, window=None):
    """Keep the actual exposure nearest a closure/fast change alongside uniform samples."""
    n = len(points)
    uniform = np.rint(np.linspace(0, n - 1, 81 if orbit else 29)).astype(int)
    if orbit:
        return uniform
    opening = np.linalg.norm(points[:, [159, 386, 13]] - points[:, [145, 374, 14]], axis=2)
    width = np.linalg.norm(points[:, 61] - points[:, 291], axis=1)
    trace = np.column_stack([opening[:, :2].mean(1), opening[:, 2], width])
    if window is not None:
        # Capture unilateral closures and lateral movement, including holds.
        shift = (points[:, 61, 0] + points[:, 291, 0]) * .5 - points[:, 1, 0]
        trace = np.column_stack([trace, opening[:, :2], shift])
    motion = np.max(np.abs(np.diff(trace, axis=0)), axis=1)
    train = ~motion_hold(np.arange(n), n, window)
    ids = np.flatnonzero(train)
    pairs = np.flatnonzero(train[:-1] & train[1:])
    fast = pairs[np.argsort(motion[pairs], kind="stable")[-6:]]
    extrema = ids[np.r_[trace[ids].argmax(0), trace[ids].argmin(0)]]
    return np.unique(np.r_[uniform, extrema, fast, fast + 1])


def stereo(rgb, workers):
    import cv2
    import pycolmap as col
    from .tracking_sfm import extract, bundle, camera_table

    # Nominal keys address the existing 81-view bundle graph. Frame numbers in
    # the output remain the original timestamps even on five-second studies.
    names = [f"{i:04d}.bmp" for i in np.r_[0:240:3, 239]]
    with TemporaryDirectory(prefix="sweep-") as temp:
        root = Path(temp)
        images = root / "images"
        images.mkdir()
        for name, image in zip(names, rgb, strict=True):
            if not cv2.imwrite(str(images / name), image[:, :, ::-1]):
                raise OSError(name)
        db, ids = extract(col, images, names, root, workers)
        model = bundle(col, db, images, ids, root, workers)
        return camera_table(model, names)


def measure(clip, mesh, folder, workers):
    import cv2
    from .prepare import decode_video
    from .tracking import Landmarks
    from .framing import registration_frame, PORTRAIT_FROM_PROXY

    cv2.setNumThreads(1)
    detector = Landmarks(str(mesh))
    video = Path(clip["path"])
    count = clip["frames"]
    orbit = clip["bucket"] == "orbit"

    def observe(job):
        idx, image = job
        try:
            bounds = check_margin(image, face_only=clip.get("face_only", False))
        except ValueError as error:
            raise ValueError(f"{video.name} frame {idx}: {error}") from error
        points, _ = detector.detect(registration_frame(image))
        if len(image) == 960:
            mat = np.array(PORTRAIT_FROM_PROXY)
            points = points * mat[0, 0] + mat[:2, 2]
        return points, bounds

    with ThreadPoolExecutor(workers) as pool:
        xy, margins = map(np.stack, zip(*pool.map(observe, enumerate(
            decode_video(video, count, portrait=True)
        )), strict=True))
    if not np.isfinite(xy).all():
        raise ValueError(f"Missing landmarks on {video.name}")
    frames = sample_indices(xy, orbit, clip.get("hold_frames"))
    chosen = set(frames)
    rgb = np.stack([im for i, im in enumerate(decode_video(video, count, portrait=True)) if i in chosen])
    if digest(video) != clip["sha256"]:
        raise ValueError("Study changed during decode")
    folder.mkdir(exist_ok=True)
    np.save(folder / "raw.npy", rgb)
    np.savez(folder / "tracked.npz", f=frames, xy=xy[frames].astype("f"), margins=margins[frames])
    if orbit:
        np.savez(folder / "stereo.npz", **stereo(rgb, workers))
    print(clip["id"], len(frames), "samples", margins.min(0), flush=True)


def receipt(folder, names):
    return {name: digest(folder / name) for name in names}


def measured(clip, mesh, folder, workers):
    stamp = folder / "measure.json"
    # Motion v2 isolates key selection across the temporal reserve.
    spec = dict(clip=clip, mesh_sha256=digest(mesh), version=1 if clip["bucket"] == "orbit" else 2)
    files = ["tracked.npz", "raw.npy"]
    if clip["bucket"] == "orbit":
        files.append("stereo.npz")
    if not stamp.exists():
        if folder.exists() and any(folder.iterdir()):
            raise ValueError(f"Unsealed measurement cache in {folder}")
        measure(clip, mesh, folder, workers)
        _write(stamp, dict(**spec, files=receipt(folder, files)))
    elif read(stamp) != dict(**spec, files=receipt(folder, files)):
        raise ValueError(f"Inconsistent measurement cache in {folder}")


def primary_sources(root, source=None):
    from .pipeline import provenance, raw_description

    primary = read(root / "inputs.json")
    data = primary["source"]
    configured = data.get("supplement")
    if not configured or (source is not None and Path(source).resolve() != Path(configured).resolve()):
        raise ValueError("Use the supplemental manifest bound to this reconstruction")
    if primary["sha256"] != provenance(data) or read(root / "raw.json") != raw_description(data):
        raise ValueError("Primary inputs changed since initialization")
    videos = [data["horizontal"], data["vertical"], *data["dynamic_raw"], *data["held_raw"]]
    return data, clips(configured, (primary["sha256"][p] for p in videos))


def supervision(source):
    """Optional training-only labels. Independent of sensor sampling and GNM prediction.

    Ranges use original frame numbers [first, end). Bind the sidecar to the
    precise clip set and seal its normalized content along with registration.
    """
    path = Path(source).with_suffix(".supervision.json")
    if not path.exists():
        return {}
    plan = read(path)
    if plan.get("manifest_sha256") != digest(Path(source)) or not isinstance(plan.get("clips"), dict):
        raise ValueError("Supplement supervision belongs to a different manifest")
    sizes = {c["id"]: c["frames"] for c in read(Path(source))["clips"]}
    for name, rules in plan["clips"].items():
        if name not in sizes or not isinstance(rules, dict) or not rules:
            raise ValueError("Unknown or empty supplemental policy")
        for tag, ranges in rules.items():
            if (not re.fullmatch("[a-z][a-z_]{0,31}", tag) or not isinstance(ranges, list) or not ranges
                    or any(not isinstance(pair, list) or len(pair) != 2 or any(type(x) is not int for x in pair)
                           or not 0 <= pair[0] < pair[1] <= sizes[name] for pair in ranges)):
                raise ValueError("Invalid supplemental exposure range")
    return plan["clips"]


def binding(root, data):
    from ..volumetric.context import AssetContext

    ctx = AssetContext.from_json(root / "actor.json")
    if (ctx.subject != root / "capture/subject.npz" or ctx.rest_mesh != root / "field/field.npz"
            or ctx.gnm_model != Path(data["gnm_model"]) or ctx.vertex_groups_dir != Path(data["vertex_groups_dir"])):
        raise ValueError("Supplement requires the primary subject, personalized field and GNM model")
    policy = supervision(data["supplement"])
    # Version 3 registers against the resting expression measured by the prediction stage.
    return dict(**({"supervision": policy} if policy else {}), version=3, inputs_sha256=digest(root / "inputs.json"), source_sha256=digest(Path(data["supplement"])),
                subject_sha256=digest(ctx.subject), rest_sha256=digest(ctx.rest_mesh),
                neutral_sha256=digest(root / "capture/tracks/stereo4.npz"),
                mesh_sha256=digest(Path(data["mesh_tflite"])))


def safe_folder(root, key):
    folder = (root / key).resolve()
    if folder != root / key:
        raise ValueError(f"Unexpected path redirection for {key}")
    return folder


def describe(folder, clip, rest_sha256):
    """Verify exact row alignment before exposing any supervision to the trainer."""
    rgb = np.load(folder / "raw.npy", mmap_mode="r", allow_pickle=False)
    n = len(rgb)
    if rgb.dtype != np.uint8 or rgb.shape[1:] not in ((720, 720, 3), (960, 720, 3)):
        raise ValueError("Expected native RGB rows")
    with np.load(folder / "registration.npz", allow_pickle=False) as a:
        if str(a["source_sha256"]) != clip["sha256"] or str(a["rest_sha256"]) != rest_sha256:
            raise ValueError("Registration belongs to a different source or rest mesh")
        f = a["f"]
        if (f.shape != (n,) or f.dtype.kind != "i" or not n or f[0] != 0 or f[-1] != clip["frames"] - 1
                or (np.diff(f) <= 0).any()):
            raise ValueError("Invalid native frame indices")
        shapes = dict(W=(4, 4), K=(3, 3), e=(383,), g=(2,), xy=(478, 2),
                      score=(), lid_score=(), lip_score=(), upper_score=(), lower_score=(), yaw=(), elev=())
        for name, shape in shapes.items():
            values = a[name]
            if values.shape != (n, *shape) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in {folder.name}")
        for name, shape in (("closed", (n, 2)), ("gaze_valid", (n,))):
            if a[name].shape != shape or a[name].dtype != np.bool_:
                raise ValueError(f"Invalid {name} flags")
        train, hold, valid = a["train"], a["hold"], a["valid"]
        if (any(m.shape != (n,) or m.dtype != np.bool_ for m in (train, hold, valid))
                or (train & hold).any() or not np.array_equal(valid, train | hold)
                or not train.any() or not hold.any()):
            raise ValueError("Invalid supplemental split")
        if clip["bucket"] == "orbit":
            from .sweep_fit import withheld
            if withheld(a["yaw"][train], 0.2).any() or not withheld(a["yaw"][hold]).all():
                raise ValueError("Invalid orbit evaluation angles")
        elif not np.array_equal(hold, valid & motion_hold(f, clip["frames"], clip.get("hold_frames"))):
            raise ValueError("Invalid motion evaluation window")
        return dict(id=clip["id"], bucket=clip["bucket"], frames=n, source_frames=clip["frames"],
                    source_sha256=clip["sha256"], height=rgb.shape[1], width=rgb.shape[2],
                    train=int(train.sum()), hold=int(hold.sum()), rejected=int((~valid).sum()),
                    median_px=float(np.median(a["score"][train])),
                    held_median_px=float(np.median(a["score"][hold])),
                    files=receipt(folder, ("raw.npy", "registration.npz")))


def validate(root, source=None):
    """Verify the sealed supplement independently of the optional prediction cache."""
    root = Path(root).resolve()
    data, entries = primary_sources(root, source)
    dest = safe_folder(root, "supplement")
    manifest = read(dest / "manifest.json")
    expected = binding(root, data)
    rows = [describe(safe_folder(dest, clip["id"]), clip, expected["rest_sha256"]) for clip in entries]
    if manifest != dict(**expected, clips=rows):
        raise ValueError("Supplement inputs, registration or RGB data changed")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--mesh", type=Path, help="Override detector location before primary initialization")
    parser.add_argument("--gnm-python", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--start", choices=STAGES, default=STAGES[0])
    parser.add_argument("--through", choices=STAGES, default=STAGES[-1])
    args = parser.parse_args()
    run(**vars(args))


def run(root, source, *, work=None, mesh=None, gnm_python=None, workers=4, start="measure", through="register"):
    root = Path(root).resolve()
    source = Path(source).resolve()
    work = Path(work).resolve() if work else root / "supplement-work"
    if STAGES.index(start) > STAGES.index(through) or workers < 1:
        raise ValueError("Invalid supplement schedule")
    inputs = root / "inputs.json"
    if inputs.exists():
        data, entries = primary_sources(root, source)
        original = Path(data["mesh_tflite"])
        if mesh and digest(mesh) != digest(original):
            raise ValueError("Detector must match primary")
        mesh = original
    elif mesh and through != "register":
        entries = clips(source)
    else:
        raise ValueError("Initialize the primary run or supply --mesh for observation-only work")
    work.mkdir(parents=True, exist_ok=True)
    for clip in entries:
        folder = safe_folder(work, clip["id"])
        if start != "measure" and not (folder / "measure.json").exists():
            raise ValueError("Run measure before predicting or registering")
        measured(clip, mesh, folder, workers)
    if through == "measure":
        return
    if start != "register":
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", JAX_PLATFORMS="cpu",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([str(gnm_python or sys.executable), "-B", "-u", "-m",
                        "gaussian_head_actor.raw.supplement_prediction", str(work), str(workers),
                        *[clip["id"] for clip in entries]], env=env, check=True)
    if through == "register":
        from .supplement_fit import register
        register(root, entries, work, workers, binding(root, data))
        validate(root, source)


if __name__ == "__main__":
    main()

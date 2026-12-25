"""Calibrate a horizontal orbit and a second over/under pass without a prior scene."""

import argparse
from pathlib import Path
import json

import numpy as np


def decode(src, images, vertical=False):
    import cv2

    reader = cv2.VideoCapture(str(src))
    if not reader.isOpened():
        raise ValueError(f"Cannot decode {src}")
    names = []
    end = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in range(end):
        ok, pixels = reader.read()
        if not ok or pixels.shape != (720, 720, 3):
            raise ValueError(f"Need complete 720 square footage at frame {i}")
        if not vertical or i % 2 == 0 or i == end - 1:
            name = ("v" if vertical else "") + f"{i:04d}.bmp"
            if not cv2.imwrite(str(images / name), pixels):
                raise IOError(name)
            names.append(name)
    reader.release()
    if len(names) < 16:
        raise ValueError("Too few overlapping views")
    return names


def pairs_for(names, horizontal=None):
    n = len(names)
    if horizontal is None:
        return [
            (a, names[j]) for i, a in enumerate(names) for j in range(i + 1, n) if min(j - i, n - j + i) <= 9
        ]
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 : i + 9]]
    # Include candidates on both sides of the wrap at frontal azimuth.
    for i in range(round(n * 0.18), round(n * 0.78), 2):
        for angle in (0, 21, 35, 45, 55, -18, -12, -6):
            pairs.append((names[i], horizontal[round(angle * len(horizontal) / 360) % len(horizontal)]))
    return pairs


def complete_model(directory, names, load):
    """COLMAP can write a fragment before the full orbit, or write the joint model directly."""
    directory = Path(directory)
    expected = sorted(names)
    candidates = [directory, *sorted(p for p in directory.iterdir() if p.is_dir() and p.name.isdigit())]
    for path in candidates:
        if not (path / "images.bin").is_file():
            continue
        model = load(path)
        if model.num_reg_images() == len(expected):
            registered = sorted(model.images[i].name for i in model.reg_image_ids())
            if registered == expected:
                return path
    raise ValueError(f"No complete model with all {len(expected)} expected cameras in {directory}")


def solve(clip, dest, *, horizontal=None, threads=6):
    import pycolmap as col

    dest = Path(dest)
    images = dest / "frames"
    images.mkdir(exist_ok=True, parents=True)
    db = dest / "features.db"
    joint = horizontal is not None
    family = "joint" if joint else "orbit"
    out = dest / family
    out.mkdir(exist_ok=True)
    names = decode(clip, images, joint)
    (out / "order.txt").write_text("\n".join(names), encoding="utf-8")
    opts = col.FeatureExtractionOptions(num_threads=threads, use_gpu=False)
    opts.sift.peak_threshold = 0.0035
    reader = col.ImageReaderOptions(
        camera_model="SIMPLE_PINHOLE", default_focal_length_factor=2.3 if joint else 2.2
    )
    col.extract_features(
        db,
        images,
        image_names=names,
        camera_mode=col.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=opts,
        device=col.Device.cpu,
    )
    pairs = pairs_for(names, horizontal)
    file = out / "pairs.txt"
    file.write_text("".join(a + " " + b + "\n" for a, b in pairs), encoding="utf-8")
    col.match_image_pairs(
        db,
        matching_options=col.FeatureMatchingOptions(num_threads=threads, use_gpu=False),
        pairing_options=col.ImportedPairingOptions(match_list_path=file),
        device=col.Device.cpu,
    )
    pipeline = col.IncrementalPipelineOptions()
    pipeline.num_threads = threads
    pipeline.random_seed = 71 if joint else 217
    pipeline.multiple_models = not joint
    pipeline.ba_use_gpu = False
    pipeline.ba_refine_extra_params = False
    pipeline.mapper.abs_pose_max_error = 6
    pipeline.mapper.filter_max_reproj_error = 4
    if joint:
        pipeline.constant_cameras = {1}
        pipeline.fix_existing_frames = True
        pipeline.mapper.abs_pose_min_num_inliers = 18
        pipeline.mapper.abs_pose_min_inlier_ratio = 0.09
        pipeline.ba_global_max_num_iterations = 35
        pipeline.ba_global_max_refinements = 2
        pipeline.ba_global_frames_ratio = 1.28
        pipeline.ba_global_points_ratio = 1.35
    else:
        pipeline.min_model_size = 6
        pipeline.mapper.init_min_num_inliers = 55
        pipeline.mapper.init_min_tri_angle = 10
        pipeline.mapper.abs_pose_min_num_inliers = 25
        pipeline.ba_global_max_num_iterations = 45
    kwargs = {}
    if joint:
        kwargs["input_path"] = complete_model(dest / "orbit", horizontal, col.Reconstruction)
        print("Joint initialization", kwargs["input_path"], flush=True)
    models = col.incremental_mapping(db, images, out, options=pipeline, **kwargs)
    expected = len(names) + (len(horizontal) if joint else 0)
    n = max((m.num_reg_images() for m in models.values()), default=0)
    print(f"registered {family} {n}/{expected}", flush=True)
    if n != expected:
        raise ValueError(f"Incomplete calibration, registered {n} of {expected} cameras")
    return names


def world_frame(primary, joint):
    """Choose metric units using nominal orbit scale, with the first camera facing +Z."""
    from scipy.spatial import cKDTree

    base = sorted(primary.images.values(), key=lambda i: i.name)
    images = sorted(joint.images.values(), key=lambda i: i.name)
    if [i.name for i in base] != [i.name for i in images[: len(base)]]:
        raise ValueError("Initial and joint frame orders disagree")
    camera = np.stack([i.cam_from_world().matrix() for i in base])
    center = -np.einsum("nji,nj->ni", camera[:, :, :3], camera[:, :, 3])
    pts = np.stack([p.xyz for p in primary.points3D.values() if len(p.track.elements) >= 3 and p.error < 2.7])
    origin = np.median(pts, axis=0)
    focal = base[0].camera.calibration_matrix()[0, 0]
    unit = focal / (np.median(np.linalg.norm(center - origin, axis=1)) * 2.23)
    target = (center - origin) @ camera[0, :, :3].T * unit
    raw = np.stack([im.cam_from_world().matrix() for im in images])
    eye = -np.einsum("nji,nj->ni", raw[:, :, :3], raw[:, :, 3])
    axes = raw[0, :, :3]
    view = eye @ axes.T
    anchor = view[: len(base)]
    scale = np.linalg.norm(target - target.mean(0)) / np.linalg.norm(anchor - anchor.mean(0))
    offset = target.mean(0) - anchor.mean(0) * scale
    mapped = view * scale + offset
    mismatch = float(np.linalg.norm(mapped[: len(base)] - target, axis=1).max())
    if not np.isfinite(mismatch) or mismatch > 0.05:
        raise ValueError(f"Frozen orbit moved {mismatch} mm during joint bundle adjustment")
    W = np.tile(np.eye(4), (len(images), 1, 1))
    W[:, :3, :3] = raw[:, :, :3] @ axes.T
    W[:, :3, 3] = -np.einsum("nij,nj->ni", W[:, :3, :3], mapped)
    K = np.stack([i.camera.calibration_matrix() for i in images])
    cloud = [p for p in joint.points3D.values() if p.error < 2.7 and len(p.track.elements) >= 3]
    points = np.stack([p.xyz for p in cloud]) @ axes.T * scale + offset
    colors = np.stack([p.color for p in cloud])
    keep = (np.linalg.norm(points, axis=1) < 249) & (cKDTree(points).query(points, k=5)[0][:, 4] < 19)
    xyz = points[keep].astype("f")
    print("Metric alignment", len(images), len(xyz), "points, max anchor drift", mismatch, flush=True)
    return dict(
        W=W.astype("f"),
        K=K.astype("f"),
        p=xyz,
        xyz=xyz,
        rgb=colors[keep],
        elevation=np.rad2deg(np.arcsin(np.clip(W[:, 2, 1], -1, 1))),
        names=np.array([i.name for i in images]),
    )


def export_scene(dest, output):
    import pycolmap as col

    dest, output = Path(dest), Path(output)
    horizontal = [f"{i:04d}.bmp" for i in range(240)]
    expected = horizontal + [f"v{i:04d}.bmp" for i in [*range(0, 240, 2), 239]]
    primary = complete_model(dest / "orbit", horizontal, col.Reconstruction)
    joint = complete_model(dest / "joint", expected, col.Reconstruction)
    model = col.Reconstruction(joint)
    scene = world_frame(col.Reconstruction(primary), model)
    if list(scene["names"]) != expected:
        raise ValueError("The 240+121 view camera order does not match the capture")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **scene)
    stats = dict(
        frames=len(expected),
        points=len(scene["p"]),
        focal_px=scene["K"][[0, -1], 0, 0].tolist(),
        elevation_deg=np.percentile(scene["elevation"], [0, 100]).tolist(),
        median_error_px=float(np.median([p.error for p in model.points3D.values()])),
    )
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    print(stats, flush=True)


def solve_dense(horizontal, vertical, output, device="cuda", features=False):
    """Register both orbits from dense matches and write the same scene as the sparse route."""
    from .dense_feature import load_backbone
    from .dense_register import register, tables
    from .tracking import frames

    rows = [*range(0, 240, 2), 239]
    clips = {"level": frames(horizontal, 240), "vertical": frames(vertical, 240)[rows]}
    views, grid = register(clips, device=device, backbone=load_backbone(device) if features else None)
    names = [f"{i:04d}.bmp" for i in range(240)], [f"v{i:04d}.bmp" for i in rows]
    scene, _ = tables(views, grid, names)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **scene)
    print("Dense scene", len(scene["W"]), "views", len(scene["p"]), "points", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("horizontal", type=Path)
    ap.add_argument("vertical", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--dense", action="store_true", help="Match and adjust every pixel of a grid on the GPU")
    ap.add_argument("--features", action="store_true",
                    help="With --dense, match between the clips with DINOv2 features too (needs timm)")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Choose a fresh output directory")
    if args.dense:
        return solve_dense(args.horizontal, args.vertical, args.out / "scene.npz", features=args.features)
    if args.features:
        ap.error("--features needs --dense")
    names = solve(args.horizontal, args.out, threads=args.threads)
    solve(args.vertical, args.out, horizontal=names, threads=args.threads)
    export_scene(args.out, args.out / "scene.npz")


if __name__ == "__main__":
    main()

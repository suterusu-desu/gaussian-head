"""Camera registration of the static blink, grin and open-mouth sweeps.

`reconstruct` adjusts one sweep on the CPU from sparse features. `reconstruct_dense`
registers all sweeps together with the neutral orbits on the GPU.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def pairs(names):
    return [
        (a, names[i + gap])
        for i, a in enumerate(names)
        for gap in [1, 2, 3, 4, 6, 8, 11]
        if i + gap < len(names)
    ]


def extract(col, images, names, root, workers):
    db = root / "features.db"
    options = col.FeatureExtractionOptions(num_threads=workers, use_gpu=False)
    options.sift.peak_threshold = 0.0042
    options.sift.max_num_features = 2600
    col.extract_features(
        db,
        images,
        image_names=names,
        camera_mode=col.CameraMode.SINGLE,
        reader_options=col.ImageReaderOptions(camera_model="SIMPLE_PINHOLE", default_focal_length_factor=3.0),
        extraction_options=options,
        device=col.Device.cpu,
    )
    pairlist = root / "pairs.txt"
    pairlist.write_text("".join(a + " " + b + "\n" for a, b in pairs(names)), encoding="ascii")
    col.match_image_pairs(
        db,
        matching_options=col.FeatureMatchingOptions(num_threads=workers, use_gpu=False),
        pairing_options=col.ImportedPairingOptions(match_list_path=pairlist),
        device=col.Device.cpu,
    )
    database = col.Database.open(db)
    try:
        ids = {im.name: im.image_id for im in database.read_all_images()}
    finally:
        database.close()
    return db, ids


def bundle(col, db, images, ids, root, workers):
    options = col.IncrementalPipelineOptions()
    options.num_threads = workers
    options.random_seed = 91
    options.multiple_models = False
    options.mapper.abs_pose_min_num_inliers = 18
    options.mapper.abs_pose_max_error = 5
    options.mapper.abs_pose_min_inlier_ratio = 0.09
    options.mapper.init_min_tri_angle = 3
    options.mapper.filter_max_reproj_error = 2.4
    options.ba_refine_extra_params = False
    options.ba_use_gpu = False
    options.ba_global_max_num_iterations = 40
    options.ba_global_max_refinements = 2
    options.ba_global_frames_ratio = 1.36
    options.ba_global_points_ratio = 1.45
    best = None
    # An almost stationary interval or an eyelid change can spoil the
    # central pair. Move the seed along the existing match graph before
    # falling back to automatic initialization. Keep all acceptance checks.
    attempts = [(105, 138), (78, 111), (126, 159), (54, 87), None]
    for attempt, seed in enumerate(attempts):
        options.init_image_id1 = ids[f"{seed[0]:04d}.bmp"] if seed else -1
        options.init_image_id2 = ids[f"{seed[1]:04d}.bmp"] if seed else -1
        options.init_num_trials = 8 if seed else 200
        options.ba_refine_focal_length = seed is None
        dst = root / f"attempt-{attempt}"
        dst.mkdir()
        for model in col.incremental_mapping(db, images, dst, options=options).values():
            if model.num_points3D() <= 2000:
                continue
            if best is None or model.num_reg_images() > best.num_reg_images():
                best = model
        if best is not None and best.num_reg_images() == len(ids):
            break
    if best is None or best.num_reg_images() < 78 or best.num_points3D() <= 2000:
        raise ValueError("Too few registered views or sparse points for a static expression")
    ba = col.BundleAdjustmentOptions()
    ba.ceres.use_gpu = False
    ba.ceres.solver_options.num_threads = workers
    ba.ceres.solver_options.max_num_iterations = 60
    col.bundle_adjustment(best, ba)
    best.update_point_3d_errors()
    return best


def camera_table(model, names):
    # Missing images stay in their original rows and are marked invalid.
    order = {name: j for j, name in enumerate(names)}
    camera = np.tile(np.eye(4)[:3], (len(names), 1, 1))
    quality = np.zeros((len(names), 5))
    registered = np.zeros(len(names), bool)
    for im in model.images.values():
        if not im.has_pose:
            continue
        j = order[im.name]
        x, y = map(
            np.stack,
            zip(
                *[(model.points3D[p.point3D_id].xyz, p.xy) for p in im.points2D if p.has_point3D()],
                strict=True,
            ),
        )
        K = im.camera.calibration_matrix()
        camera[j] = im.cam_from_world().matrix()
        uv = (x @ camera[j, :, :3].T + camera[j, :, 3]) @ K.T
        err = np.linalg.norm(uv[:, :2] / uv[:, 2:] - y, axis=1)
        quality[j, :4] = [len(err), np.median(err), err.mean(), np.percentile(err, 95)]
        registered[j] = True
    if not registered[len(names) // 2] or not np.isfinite(quality).all():
        raise ValueError("Missing central view or nonfinite reconstruction")
    return {"camera": camera, "K": K, "sparse": quality, "registered": registered}


def reconstruct(out: Path, k: int, workers: int):
    import cv2
    import pycolmap as col

    raw = np.load(out / f"raw{k}.npy", "r", allow_pickle=False)
    with np.load(out / f"tracked{k}.npz", allow_pickle=False) as obs:
        f = obs["f"]
    if raw.shape != (81, 720, 720, 3) or not np.array_equal(f, np.r_[0:240:3, 239]):
        raise ValueError("Inconsistent held capture sampling")
    with TemporaryDirectory(prefix=f"static{k}-", dir=out) as scratch:
        root = Path(scratch)
        images = root / "images"
        images.mkdir()
        names = [f"{i:04d}.bmp" for i in f]
        for name, rgb in zip(names, raw, strict=True):
            if not cv2.imwrite(str(images / name), rgb[:, :, ::-1]):
                raise OSError(name)
        db, ids = extract(col, images, names, root, workers)
        model = bundle(col, db, images, ids, root, workers)
        table = camera_table(model, names)
        np.savez(out / f"cameras{k}.npz", f=f, **table)
        print("held sweep", k, "registered", model.num_reg_images(), "focal", table["K"][0, 0], flush=True)


def reconstruct_dense(out: Path, device="cuda", features=False):
    """Write the same camera tables as `reconstruct`, all of them in one common frame.

    The orbits take part in the solve, which ties the sweeps together, but scene.npz stays as it is.
    The pose solver aligns every sweep to the head afterwards, as it does for `reconstruct`.
    """
    from .dense_feature import load_backbone
    from .dense_register import register, tables

    with np.load(out / "scene.npz", allow_pickle=False) as scene:
        names = [str(name) for name in scene["names"]]
    neutral = np.load(out / "neutral.npy", "r", allow_pickle=False)
    split = sum(not name.startswith("v") for name in names)
    if len(names) != len(neutral) or not 0 < split < len(names):
        raise ValueError("Expected a level and a vertical orbit in scene.npz")
    clips, rows = {"level": neutral[:split], "vertical": neutral[split:]}, {}
    for k in range(1, 4):
        clips[str(k)] = np.load(out / f"raw{k}.npy", "r", allow_pickle=False)
        with np.load(out / f"tracked{k}.npz", allow_pickle=False) as obs:
            rows[k] = obs["f"]
        if len(rows[k]) != len(clips[str(k)]):
            raise ValueError("Inconsistent held capture sampling")
    views, grid = register(clips, device=device, backbone=load_backbone(device) if features else None)
    _, sweeps = tables(views, grid, (names[:split], names[split:]))
    for k, f in rows.items():
        table = sweeps[str(k)]
        if table["registered"].sum() < 78:
            raise ValueError("Too few registered views for a static expression")
        np.savez(out / f"cameras{k}.npz", f=f, **table)
        print("held sweep", k, "registered", table["registered"].sum(), "focal", table["K"][0, 0], flush=True)

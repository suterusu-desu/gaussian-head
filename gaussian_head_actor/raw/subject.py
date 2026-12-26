"""Recover GNM identity and a fitted neutral shell directly from calibrated RGB orbits."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np

from .geometry import project, register_surface
from .geometry_landmarks import detect_neutral_landmarks, observed_anchors
from .head_frame import HeadFrame
from .subject_fit import anchors, fit_neutral, recover_identity


def _read(source, keys=None):
    if isinstance(source, Mapping):
        return dict(source) if keys is None else {key: source[key] for key in keys}
    with np.load(source, allow_pickle=False) as data:
        return {key: data[key] for key in (data.files if keys is None else keys)}


def _cameras(scene):
    data = _read(scene, ("W", "K", "p", "rgb"))
    W, K = np.asarray(data["W"], float), np.asarray(data["K"], float)
    if K.shape == (3, 3):
        K = np.repeat(K[None], len(W), axis=0)
    if (W.shape != (len(W), 4, 4) or K.shape != (len(W), 3, 3)
            or not np.isfinite(W).all() or not np.isfinite(K).all()
            or (K[:, [0, 1], [0, 1]] <= 0).any()):
        raise ValueError("Expected finite pinhole intrinsics and 4x4 world-to-camera transforms")
    p, rgb = np.asarray(data["p"], dtype=float), np.asarray(data["rgb"], dtype=float)
    if (p.ndim != 2 or p.shape[1] != 3 or p.shape != rgb.shape or not np.isfinite(p).all()
            or not np.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 255).any()):
        raise ValueError("Expected matching finite 3D points and RGB triples")
    if len(rgb) and rgb.max() <= 1:
        rgb *= 255
    # Only triangulated tissue should pull on the face. Preserve skin depth
    # evidence on dark captures by allowing lower-intensity warm points.
    tissue = (rgb[:, 0] - rgb[:, 2] > 17) & (rgb[:, 0] > 73)
    if tissue.sum() < 100:
        tissue = (rgb[:, 0] - rgb[:, 2] > 8) & (rgb[:, 0] > 30)
    return W, K, p[tissue]


def _rig_inputs(gnm_model, sparse68):
    keys = ("template_vertex_positions", "vertex_identity_basis", "expression_basis",
            "template_joint_positions", "joint_identity_basis", "triangles",
            "vertex_group_names", "vertex_groups")
    model = _read(gnm_model, keys)
    groups = {str(name): np.asarray(row) > .5 for name, row in
              zip(model["vertex_group_names"], model["vertex_groups"], strict=True)}
    n = len(model["template_vertex_positions"])
    for name in ("vertex_identity_basis", "expression_basis"):
        if model[name].ndim != 3 or model[name].shape[1:] != (n, 3):
            raise ValueError(f"Unexpected GNM {name} dimensions")
    table = np.loadtxt(sparse68) if isinstance(sparse68, (str, Path)) else np.asarray(sparse68)
    if table.shape != (68, 6) or not np.isfinite(table).all():
        raise ValueError("Expected 68 rows of three vertex-index and barycentric-weight pairs")
    idx, weights = table[:, ::2].astype(int), table[:, 1::2].astype(float)
    if ((idx < 0).any() or (idx >= n).any() or not np.array_equal(idx, table[:, ::2])
            or not np.allclose(weights.sum(1), 1, atol=.003)):
        raise ValueError("Invalid GNM sparse landmark table")
    return model, groups, idx, weights / weights.sum(1, keepdims=True)


def fit_subject(
    gnm_model,
    sparse68,
    scene,
    observations,
    out_dir,
    *,
    frames=None,
    mesh_model=None,
    device="cpu",
    steps=340,
    seed_steps=240,
    workers=4,
    exclude_views=None,
    dental_targets=(),
    iris_spacing=0.,
    normalize_head_frame=False,
    surface_guide=None,
) -> Path:
    """Write a neutral subject, landmarks, surface support and quantitative registration report.

    Provide either a dense per-camera detection table or observations=None with
    raw neutral RGB and a 478-point LiteRT model. All scene points and translations
    are in head-local millimetres, with +Y down and negative Z facing front.
    Optional dental constraints are (indices, axis, mm, weight) tuples.
    """
    if not 0 <= iris_spacing <= 1:
        raise ValueError("Expected iris_spacing between zero and one")
    if steps <= 0 or seed_steps < 0 or workers < 1:
        raise ValueError("Expected positive fitting steps and worker count, nonnegative seed steps")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "subject.npz"
    if dest.exists():
        raise FileExistsError(dest)
    normalized = out / "scene.npz"
    if normalize_head_frame and normalized.exists():
        raise FileExistsError(normalized)
    W, K, cloud = _cameras(scene)
    model, groups, indices, weights = _rig_inputs(gnm_model, sparse68)
    if isinstance(frames, (str, Path)):
        frames = np.load(frames, mmap_mode="r", allow_pickle=False)
    if frames is not None and (frames.ndim != 4 or len(frames) != len(W)
                               or frames.shape[-1] != 3 or frames.dtype != np.uint8):
        raise ValueError("Expected one uint8 RGB image per calibrated neutral camera")
    if observations is None:
        if frames is None or mesh_model is None:
            raise ValueError("Provide observed landmarks or both frames and mesh_model")
        data = detect_neutral_landmarks(frames, W, K, mesh_model, workers=workers)
        np.savez(out / "neutral_landmarks.npz", **data)
    else:
        data = _read(observations)

    xy, confidence = observed_anchors(data, W)
    if exclude_views is None:
        from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK

        exclude_views = DEFAULT_NEUTRAL_CHECK if len(W) == 361 else ()
    withheld = np.asarray(exclude_views, dtype=int)
    if withheld.ndim != 1 or (withheld < 0).any() or (withheld >= len(W)).any():
        raise ValueError("Invalid excluded camera index")
    train = (confidence > 0).sum(1) >= 20
    train[withheld] = False
    if train.sum() < 3:
        raise ValueError("Too few usable neutral views. Check detector scores, cameras and occlusion")
    print("neutral", int(train.sum()), "views", len(cloud), "surface observations", flush=True)
    neutral, history = fit_neutral(model, groups, indices, weights, W[train], K[train], xy[train],
                                   confidence[train], cloud, device=device, steps=steps, seed_steps=seed_steps)
    # Sample near-normal views across the observed yaw range for fringe evidence.
    yaw = np.degrees(np.arctan2(W[:, 2, 0], W[:, 2, 2]))
    pitch = np.degrees(np.arcsin(W[:, 2, 1].clip(-1, 1)))
    candidates = np.flatnonzero(train)
    views = np.unique([candidates[np.argmin(np.abs(yaw[candidates] - a) + np.abs(pitch[candidates]))]
                       for a in np.linspace(-60, 60, 9)])
    shell, amount, lift = register_surface(neutral, model["triangles"], groups, indices, cloud,
                                           W, K, frames, views)
    actor, support = recover_identity(model, groups, shell, amount, cloud, dental_targets=dental_targets)
    if surface_guide is not None:
        from .surface_transfer import transfer_surface

        actor, transfer_report = transfer_surface(actor, model, groups, surface_guide, cloud)
        shell[groups["skin_exterior"]] = actor["v"][groups["skin_exterior"]]
    if iris_spacing:
        from .geometry_eyes import calibrate_spacing

        model.update(_read(gnm_model, ("joint_regressor",)))
        eye_stats = calibrate_spacing(actor, model, groups, data, train, W, K, iris_spacing)
        shell[groups["eyes"]] = actor["v"][groups["eyes"]]
    if not all(np.isfinite(array).all() for array in actor.values()):
        raise ValueError("Nonfinite subject fit")
    if normalize_head_frame:
        frame = HeadFrame.fitted(actor["joints"])
        actor = frame.subject(actor)
        camera_data = frame.scene(_read(scene))
        W = camera_data["W"].astype(float)
        shell = frame.points(shell)
        lift = lift * frame.scale
    observed = anchors(actor["v"], indices, weights)
    error = np.linalg.norm(project(observed, W, K) - xy, axis=-1)
    useful = confidence > 0
    useful[:, :17] = False  # Rolling silhouette landmarks are not fixed surface correspondences.

    def stats(mask):
        values = error[mask][useful[mask]]
        return np.percentile(values, [50, 90, 95]).tolist() if len(values) else None

    report = dict(
        views=len(W), fitted_views=candidates.tolist(), excluded_views=withheld.tolist(),
        surface_points=len(cloud), surface_anchors=support,
        train_px_p50_p90_p95=stats(train), excluded_px_p50_p90_p95=stats(withheld),
        scale=float(np.linalg.norm(actor["R"][0])),
        identity_l2=float(np.linalg.norm(actor["identity"])),
        normal_lift_mm_p05_p50_p95=np.percentile(lift[groups["skin_exterior"]], [5, 50, 95]).tolist(),
        vertex_count=len(shell), dental_constraints=len(dental_targets), history=history,
    )
    if iris_spacing:
        report["iris_spacing"] = eye_stats
    if surface_guide is not None:
        report["surface_guide"] = transfer_report
    if normalize_head_frame:
        report["head_frame"] = frame.describe()
        print("Anatomical frame", report["head_frame"], flush=True)
        tmp_scene = normalized.with_suffix(".tmp.npz")
        np.savez(tmp_scene, **camera_data)
        tmp_scene.replace(normalized)
    faces = model["triangles"]
    ids = np.flatnonzero(groups["skin_exterior"][faces].all(1) & (amount[faces].max(1) > .001))
    np.savez(out / "face.npz", V=shell.astype("f"), amount=amount.astype("f"), ids=ids, lift=lift)
    (out / "identity.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, **actor)
    tmp.replace(dest)
    print("neutral landmark error px p50/p90/p95", report["train_px_p50_p90_p95"], flush=True)
    return dest


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gnm_model", type=Path)
    parser.add_argument("sparse68", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--mesh-model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed-steps", type=int, default=240)
    parser.add_argument("--surface-guide", type=Path, help="Registered neutral GNM surface (NPZ)")
    parser.add_argument("--normalize-head-frame", action="store_true",
                        help="Write aligned scene.npz beside subject.npz, retaining the original cameras")
    parser.add_argument("--iris-spacing", type=float, default=0.,
                        help="Optional measured bilateral globe displacement fraction in [0,1]")
    parser.add_argument("--steps", type=int, default=340)
    args = parser.parse_args()
    torch.set_num_threads(args.workers)
    print(fit_subject(args.gnm_model, args.sparse68, args.scene, args.observations, args.out,
                      frames=args.frames, mesh_model=args.mesh_model, workers=args.workers,
                      device=args.device, steps=args.steps, seed_steps=args.seed_steps,
                      iris_spacing=args.iris_spacing, normalize_head_frame=args.normalize_head_frame,
                      surface_guide=args.surface_guide))

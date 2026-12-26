"""Official google/GNM v4 prediction & fitting pipeline plus zero-JAX PyTorch fallback.

When `google/GNM` (`gnm`, `jax`, `optax`) is installed (`--backend gnm-v4`):
- Extracts 729 exact GNM-vertex-indexed landmarks + per-point sigmas + tracked boxes via
  official `SlidingWindowDetector` + `LandmarkTracker` (`DetectorTrackerBoxProcessor` for
  sequences, `IndependentImageBoxProcessor` for unordered multi-view captures) and
  `DenseLandmarksProcessor` (`VIT_LARGE` default, `EDGE_XXS` optional) with iterative ROI
  refinement (`refinement_steps=2`).
- Applies official `OutOfFrameWeightsProcessor(normalize=True)` with exact `(width, height)`
  camera dimensions, followed by median-preserved anatomical part multipliers emphasizing
  all 76 actual `eyelid_keepabove` lid landmarks, 16 `eyes`/`eye_interiors` iris landmarks,
  22 `teeth`, 72 `lips`, 66 `tongue`, and 35 `*_brow_region` landmarks while zeroing ears
  and parotid contours.
- Warm-starts identity (`max_identity_rms=1.5`), expression, and SO(3)-averaged rotations
  via official `GMRProcessor` (`GMR-v4 VIT_LARGE` with cropped `camera_to_image` intrinsics)
  plus `GNMPnPInitializer` when fitting uncalibrated monocular video.
- Runs `FirstOrderFitter` with ALL 17 official Apache-2.0 `face_losses` using Google's
  2-stage `presets.video_preset()` schedule:
    1. Keyframe identity calibration (`UniformFrameSampler`, temporal terms disabled).
    2. Chunked temporal fitting (`ChunkSampler` with `steps_per_chunk=steps`,
       `freeze_overlap=True`, identity frozen, all 17 losses enabled).
- Converts solved GNM-meter eye rotations cleanly into capture-mm `[yaw_h, pitch_v]` degrees
  via exact `R_orth`, exports 68 OpenXR tracks + calibrated `openxr68_to_gnm383.npz` via
  official `OpenXRConversion` v4, and bakes the fitted subject identity into capture-mm
  `subject_basis.npz` for Stage 1 canonical training.

When `google/GNM` + JAX are not installed (`--backend torch`), `fit_gnm_torch` provides a
clean differentiable PyTorch multi-view/sequence landmark + collision + sticky-lips fitter.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import functools
import json
import os
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .dataset import CaptureDataset, KIND_STEREO, load_capture, load_rig_from_capture_or_gnm

if TYPE_CHECKING:
    from .rig import GNMRig


def default_gnm_to_capture_transform(
    template_joint_positions_m: np.ndarray,
    *,
    scale_mm: float = 1000.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact similarity transform matching `GNMRig.from_gnm_npz(..., to_capture_mm=True)`.

    Maps GNM meters (`+X` left, `+Y` up, `+Z` anterior) -> capture mm (`+X` left, `+Y` down,
    `-Z` anterior) centered at `(0, mid_eye_y, head_z)` via proper SO(3) rotation
    `R_orth = diag(1, -1, -1)` (`det = +1`, preserving triangle winding and handedness).
    """
    j = np.asarray(template_joint_positions_m, dtype=np.float64)
    origin_m = np.array([0.0, 0.5 * (j[2, 1] + j[3, 1]), j[1, 2]], dtype=np.float64)
    R_orth = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    t_cap = -float(scale_mm) * (origin_m @ R_orth.T)
    return float(scale_mm), R_orth, t_cap


def compute_gnm_similarity_alignment(
    V_gnm_m: np.ndarray,
    V_target_cap_mm: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Compute exact Kabsch similarity transform mapping GNM meters -> capture millimetres.

    Returns `(scale_mm, R_orth[3, 3], t_cap[3], max_err_mm)` such that:
        V_cap ~= scale_mm * (V_gnm_m @ R_orth.T) + t_cap
    """
    X = np.asarray(V_gnm_m, dtype=np.float64)
    Y = np.asarray(V_target_cap_mm, dtype=np.float64)
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc)
    R_orth = Vt.T @ U.T
    if np.linalg.det(R_orth) < 0.0:
        Vt[-1] *= -1.0
        R_orth = Vt.T @ U.T
    denom = max(float(np.sum(Xc * Xc)), 1e-12)
    scale_mm = float(np.sum((Xc @ R_orth.T) * Yc) / denom)
    t_cap = Y.mean(axis=0) - scale_mm * (X.mean(axis=0) @ R_orth.T)
    pred = scale_mm * (X @ R_orth.T) + t_cap
    max_err = float(np.linalg.norm(pred - Y, axis=1).max())
    return scale_mm, R_orth, t_cap, max_err


def cap_cam_to_gnm_w2c(
    W_cap: np.ndarray, scale_mm: float, R_orth: np.ndarray, t_cap: np.ndarray
) -> np.ndarray:
    """Convert capture-mm world_to_camera (..., 4, 4) -> exact SE(3) GNM-meter world_to_camera."""
    W = np.asarray(W_cap, dtype=np.float64)
    out = np.broadcast_to(np.eye(4, dtype=np.float64), W.shape).copy()
    Rw = W[..., :3, :3]
    tw = W[..., :3, 3]
    out[..., :3, :3] = Rw @ R_orth
    out[..., :3, 3] = (np.einsum("...ij,j->...i", Rw, t_cap) + tw) / scale_mm
    return out.astype(np.float32)


def gnm_eye_rot_to_cap_gaze_deg(
    rot_4x3: np.ndarray,
    R_orth: np.ndarray,
    *,
    per_eye: bool = False,
) -> np.ndarray:
    """Convert GNM-meter `(..., 4, 3)` axis-angle joint rotations -> capture-mm gaze deg.

    Rotates axis-angle eye vectors by `R_orth` into capture-mm coordinates (`+X` left,
    `+Y` down, `-Z` anterior) before extracting `[yaw_h, pitch_v]` in degrees, matching
    `GNMRig.forward`: `g_vec_cap = [rad_v, -rad_h, 0]`.

    Returns `(..., 2)` conjugate `[yaw_h, pitch_v]` by default, or `(..., 2, 2)`
    `[left_eye, right_eye]` when `per_eye=True`.
    """
    rot = np.asarray(rot_4x3, dtype=np.float64)
    R = np.asarray(R_orth, dtype=np.float64)
    if per_eye:
        w_gnm = rot[..., 2:4, :]  # (..., 2, 3) [left_eye, right_eye]
    else:
        w_gnm = 0.5 * (rot[..., 2, :] + rot[..., 3, :])
    w_cap = np.einsum("ij,...j->...i", R, w_gnm)
    yaw_h = -np.rad2deg(w_cap[..., 1])
    pitch_v = np.rad2deg(w_cap[..., 0])
    return np.stack([yaw_h, pitch_v], axis=-1).astype(np.float32)


def cap_gaze_deg_to_gnm_rot4x3(
    gaze_deg: np.ndarray, R_orth: np.ndarray, *, per_eye: bool = False
) -> np.ndarray:
    """Convert capture-mm `(..., 2)` conjugate or `(..., 2, 2)` per-eye gaze -> GNM `(..., 4, 3)`."""
    g = np.asarray(gaze_deg, dtype=np.float64)
    R = np.asarray(R_orth, dtype=np.float64)
    rad = np.deg2rad(g)
    w_cap = np.stack([rad[..., 1], -rad[..., 0], np.zeros_like(rad[..., 0])], axis=-1)
    w_gnm = np.einsum("ji,...j->...i", R, w_cap)
    if per_eye:
        rot = np.zeros(g.shape[:-2] + (4, 3), dtype=np.float32)
        rot[..., 2, :] = w_gnm[..., 0, :]
        rot[..., 3, :] = w_gnm[..., 1, :]
    else:
        rot = np.zeros(g.shape[:-1] + (4, 3), dtype=np.float32)
        rot[..., 2, :] = w_gnm
        rot[..., 3, :] = w_gnm
    return rot


def build_glr729_part_multipliers(
    lm_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    *,
    preserve_median: bool = True,
) -> np.ndarray:
    """Anatomical part multipliers calibrated to actual GLR-v4 729-point group coverage.

    Uses the vertex groups that actually intersect GLR-v4's 729 correspondences:
    - `eyelid_keepabove` (76 tracked eyelid margin landmarks; `eyelid_shrinkwrap`/`eye_sockets` hit 0)
    - `eyes` / `eye_interiors` / `scleras` (16 tracked iris/limbus landmarks)
    - `upper_teeth_and_gums` / `lower_teeth_and_gums` (22 dental landmarks)
    - `upper_lip` / `lower_lip` (72 lip landmarks)
    - `tongue` (66 tongue landmarks)
    - `left_brow_region` / `middle_brow_region` / `right_brow_region` (33 distinct brow landmarks)
    - `ears`, `left_parotid_region`, `right_parotid_region` -> zeroed so static scan contours
      never drag cheeks.
    """
    part_w = np.full(len(lm_idx), 0.50, dtype=np.float32)
    for grp, mult in (
        ("eyelid_keepabove", 4.5),
        ("eyelid_shrinkwrap", 4.0),
        ("eye_sockets", 2.5),
        ("eye_interiors", 4.5),
        ("eyes", 4.5),
        ("upper_teeth_and_gums", 3.5),
        ("lower_teeth_and_gums", 3.5),
        ("upper_lip", 3.0),
        ("lower_lip", 3.0),
        ("tongue", 2.5),
        ("left_brow_region", 2.4),
        ("middle_brow_region", 2.2),
        ("right_brow_region", 2.4),
        ("nose_region", 1.2),
        ("left_cheek_region", 0.7),
        ("right_cheek_region", 0.7),
        ("chin_region", 0.8),
        ("ears", 0.0),
        ("left_parotid_region", 0.0),
        ("right_parotid_region", 0.0),
    ):
        if grp in vertex_groups:
            m = np.asarray(vertex_groups[grp], dtype=bool)[lm_idx]
            if mult == 0.0:
                part_w[m] = 0.0
            else:
                part_w[m] = np.maximum(part_w[m], mult)

    if preserve_median:
        pos = part_w > 0.0
        if np.any(pos):
            med = float(np.median(part_w[pos]))
            if med > 1e-6:
                part_w = part_w / med
    return part_w.astype(np.float32)


def build_glr729_landmark_weights(
    glr_xy: np.ndarray,
    glr_sig: np.ndarray,
    lm_idx: np.ndarray,
    vertex_groups: dict[str, np.ndarray],
    *,
    width: int,
    height: int,
    max_sigma_px: float = 8.5,
) -> np.ndarray:
    """Precision-weighted 729-pt GLR-v4 weights emphasizing lids, eyes, teeth, lips, and brows."""
    part_w = build_glr729_part_multipliers(lm_idx, vertex_groups, preserve_median=False)
    sig = np.clip(np.asarray(glr_sig, dtype=np.float32), 1.0, 20.0)
    w = (0.5 / (sig * sig)) * part_w
    in_frame = (
        np.isfinite(glr_xy[..., 0])
        & np.isfinite(glr_xy[..., 1])
        & (glr_xy[..., 0] >= 0.0)
        & (glr_xy[..., 0] < width)
        & (glr_xy[..., 1] >= 0.0)
        & (glr_xy[..., 1] < height)
        & (sig < max_sigma_px)
    )
    return np.where(in_frame, w, 0.0).astype(np.float32)


_WORKER_LM_MODEL = None
_WORKER_REF_STEPS = 1


def _init_dense_lm_worker(preset: str, refinement_steps: int, num_threads: int) -> None:  # pragma: no cover
    global _WORKER_LM_MODEL, _WORKER_REF_STEPS
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from gnm import gnm_specs
    from gnm.prediction.models import catalog
    from gnm.prediction.predictors import landmarks as lm_pred
    from gnm.prediction.predictors.backends import tflite as tfl
    from gnm.shape import gnm_numpy

    _WORKER_REF_STEPS = int(refinement_steps)
    _WORKER_LM_MODEL = lm_pred.LandmarkModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=getattr(catalog.LandmarkModelPreset, preset),
        backend_options=tfl.TFLiteOptions(accelerator="cpu", num_threads=max(1, int(num_threads))),
    )


def _run_dense_lm_chunk(
    args: tuple[str, list[int], np.ndarray, np.ndarray]
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:  # pragma: no cover
    from gnm.prediction.predictors.core import rectangle

    frames_npy, indices, boxes_xyxy_chunk, ok_chunk = args
    arr = np.load(frames_npy, mmap_mode="r")
    n = len(indices)
    n_lm = len(_WORKER_LM_MODEL.decoder.metadata.landmark_indices)
    xy = np.full((n, n_lm, 2), np.nan, dtype=np.float32)
    raw_w = np.zeros((n, n_lm), dtype=np.float32)
    mask = np.zeros((n, n_lm), dtype=bool)
    for i, idx in enumerate(indices):
        if not bool(ok_chunk[i]):
            continue
        x0, y0, x1, y1 = [float(v) for v in boxes_xyxy_chunk[i]]
        box = rectangle.Rectangle(top_left=(x0, y0), size=(max(1.0, x1 - x0), max(1.0, y1 - y0)))
        roi = _WORKER_LM_MODEL.roi_from_box(box)
        img = np.array(arr[idx], dtype=np.uint8, copy=True)
        pred = _WORKER_LM_MODEL.predict_from_image(
            img, roi=roi, refinement_steps=_WORKER_REF_STEPS
        )
        xy[i] = np.asarray(pred.image_coordinates[0], dtype=np.float32)
        s = np.asarray(pred.image_sigmas[0], dtype=np.float32)
        s_clamped = np.maximum(s, 1e-3)
        if s_clamped.ndim == 2:
            raw_w[i] = 0.5 / np.mean(np.square(s_clamped), axis=-1)
        else:
            raw_w[i] = 0.5 / np.square(s_clamped)
        mask[i] = np.all(np.isfinite(xy[i]), axis=-1) & np.isfinite(raw_w[i])
    return indices, xy, raw_w, mask


def _prediction_options(accelerator: str | None) -> dict[str, Any]:
    """Limit the CPU pool per LiteRT model. Preserve explicit hardware requests."""
    if accelerator not in (None, "cpu"):
        return {"accelerator": accelerator}
    from gnm.prediction.predictors.backends.tflite import TFLiteOptions

    return {"backend_options": TFLiteOptions(
        accelerator="cpu", num_threads=min(12, os.cpu_count() or 1)
    )}


def extract_landmarks_glr729(
    capture_dir: Path,
    *,
    preset: str = "VIT_LARGE",
    refinement_steps: int = 1,
    tracked: bool = True,
    batch_size: int = 16,
    workers: int = 1,
    accelerator: str | None = None,
    out_path: Path | None = None,
) -> Path:  # pragma: no cover - requires optional google/GNM package
    """Run official Apache-2.0 google/GNM v4 GLR-729 landmark extraction over a capture.

    Uses a fast `EDGE_XXS` cascade for `SlidingWindowDetector` + `LandmarkTracker`
    (`DetectorTrackerBoxProcessor` when `tracked=True`, `IndependentImageBoxProcessor` when
    `tracked=False`) so multi-scale sliding-window detection stays fast even when `preset`
    is `VIT_LARGE`, followed by official `DenseLandmarksProcessor(model=lm_model,
    refinement_steps=refinement_steps)` (or parallel CPU workers when `workers > 1`).
    """
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from gnm import gnm_specs
        from gnm.prediction.fitter import collection as col_mod
        from gnm.prediction.fitter import parameters as param_mod
        from gnm.prediction.fitter.processors import box as box_proc
        from gnm.prediction.fitter.processors import landmarks as lm_proc
        from gnm.prediction.fitter.processors import pipeline as pipe_mod
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import landmarks as lm_pred
        from gnm.prediction.predictors.detectors import sliding_window_detector
        from gnm.prediction.predictors.trackers import landmark_tracker
        from gnm.shape import gnm_numpy
    except ImportError as exc:
        raise RuntimeError(
            "GLR-v4 landmark extraction requires the official Apache-2.0 `google/GNM` package. "
            "Install `google/GNM` from https://github.com/google/GNM in a dedicated environment."
        ) from exc

    ds = load_capture(capture_dir)
    try:
        frames = np.stack([ds.get_image_u8(i) for i in range(ds.num_frames)], axis=0)
        frames_npy = Path(ds.frames_mmap.filename) if ds.frames_mmap is not None else None
    finally:
        ds.close()

    acc_kw = _prediction_options(accelerator)
    preset_enum = getattr(catalog.LandmarkModelPreset, preset)
    box_model = lm_pred.LandmarkModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.EDGE_XXS,
        **acc_kw,
    )
    detector = sliding_window_detector.SlidingWindowDetector(model=box_model)
    if tracked:
        tracker = landmark_tracker.LandmarkTracker(
            model=box_model, detector=detector, refinement_steps=1, verbose=False
        )
        box_stage = box_proc.DetectorTrackerBoxProcessor(tracker=tracker)
    else:
        box_stage = box_proc.IndependentImageBoxProcessor(detector=detector)

    # Shape (P=1, F=N, U=1, H, W, 3) for official GNM ProcessorPipeline.
    coll = col_mod.Collection.create(image=frames[None, :, None])
    params = param_mod.FittingParameters()
    coll, params = box_stage.process(coll, params)
    boxes_xyxy = np.asarray(coll.boxes.xyxy[0, :, 0], dtype=np.float32)
    boxes_conf = np.asarray(coll.boxes.confidence[0, :, 0], dtype=np.float32)
    ok = np.asarray(coll.boxes.mask[0, :, 0], dtype=bool)
    lm_idx = np.asarray(box_model.decoder.metadata.landmark_indices, dtype=np.int64)

    n = len(frames)
    if workers > 1 and accelerator != "gpu" and n >= 8:
        n_workers = min(int(workers), n)
        threads_per = max(2, (os.cpu_count() or 8) // n_workers)
        chunks = [c.tolist() for c in np.array_split(np.arange(n, dtype=np.int64), n_workers) if len(c) > 0]
        xy = np.full((n, len(lm_idx), 2), np.nan, dtype=np.float32)
        raw_w = np.zeros((n, len(lm_idx)), dtype=np.float32)
        mask = np.zeros((n, len(lm_idx)), dtype=bool)
        # Workers must read the same capture as the box tracker, even with a
        # nonstandard filename or an unrelated old frames.npy in the folder.
        with tempfile.TemporaryDirectory() as scratch:
            if frames_npy is None:
                frames_npy = Path(scratch) / "input.npy"
                np.save(frames_npy, frames)
            jobs = [(str(frames_npy), c, boxes_xyxy[c], ok[c]) for c in chunks]
            with ProcessPoolExecutor(
                max_workers=len(jobs),
                initializer=_init_dense_lm_worker,
                initargs=(preset, max(0, int(refinement_steps)), threads_per),
            ) as ex:
                for idxs, c_xy, c_w, c_m in ex.map(_run_dense_lm_chunk, jobs):
                    xy[idxs] = c_xy
                    raw_w[idxs] = c_w
                    mask[idxs] = c_m
    else:
        lm_model = (
            box_model
            if preset_enum == catalog.LandmarkModelPreset.EDGE_XXS
            else lm_pred.LandmarkModel.from_remote(
                version=gnm_specs.GNMMajorVersion.V4,
                variant=gnm_numpy.GNMVariant.HEAD,
                preset=preset_enum,
                **acc_kw,
            )
        )
        lm_stage = lm_proc.DenseLandmarksProcessor(
            model=lm_model,
            batch_size=batch_size,
            refinement_steps=max(0, int(refinement_steps)),
        )
        coll, _ = pipe_mod.ProcessorPipeline(processors=(lm_stage,)).process(coll, params)
        lm_idx = np.asarray(lm_model.decoder.metadata.landmark_indices, dtype=np.int64)
        xy = np.asarray(coll.landmarks.points[0, :, 0], dtype=np.float32)
        raw_w = np.asarray(coll.landmarks.weights[0, :, 0], dtype=np.float32)
        mask = np.asarray(coll.landmarks.mask[0, :, 0], dtype=bool)

    # DenseLandmarksProcessor converts image_sigmas -> w = 0.5 / mean(max(sig, 1e-3)^2);
    # invert cleanly to preserve exact sigma estimates alongside official weights.
    sig = np.where(
        mask & (raw_w > 1e-8),
        np.sqrt(0.5 / np.maximum(raw_w, 1e-8)),
        999.0,
    ).astype(np.float32)

    dst = out_path or (ds.root / "landmarks_glr729.npz")
    np.savez_compressed(
        dst,
        landmark_indices=lm_idx,
        xy=xy,
        sig=sig,
        weights=raw_w,
        boxes_xyxy=boxes_xyxy,
        boxes_conf=boxes_conf,
        ok=ok,
        preset=np.asarray(preset),
        refinement_steps=np.asarray(int(refinement_steps), dtype=np.int32),
    )

    meta_path = ds.root / "capture.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        meta["landmarks_file"] = (
            dst.relative_to(ds.root).as_posix() if dst.is_relative_to(ds.root) else str(dst)
        )
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dst


def fit_gnm_torch(
    rig: GNMRig,
    dataset: CaptureDataset,
    *,
    landmark_indices: np.ndarray,
    target_xy: np.ndarray,
    weights: np.ndarray | None = None,
    steps: int = 120,
    lr: float = 0.08,
    temporal_weight: float = 0.05,
    prior_weight: float = 1e-3,
    eyeball_weight: float = 2.0,
    sticky_lips_weight: float = 0.5,
) -> dict[str, Any]:
    """Differentiable PyTorch sequence/multi-view GNM expression & gaze fitter (zero JAX required).

    Optimizes per-frame expression coefficients and eye gaze angles against 2D landmark
    reprojections + temporal smoothness + expression prior + official two-sphere eyeball
    collision + 5x19 sticky_lips losses.
    """
    import torch

    dev = rig.device
    n = dataset.num_frames
    lm_idx = torch.as_tensor(landmark_indices, dtype=torch.long, device=dev)
    tgt = torch.as_tensor(target_xy, dtype=torch.float32, device=dev)  # (N, L, 2)
    if weights is None:
        w = torch.ones((n, len(lm_idx)), dtype=torch.float32, device=dev)
    else:
        w = torch.as_tensor(weights, dtype=torch.float32, device=dev)

    W_all = torch.as_tensor(dataset.W, dtype=torch.float32, device=dev)
    K_all = torch.as_tensor(dataset.K, dtype=torch.float32, device=dev)

    expr = torch.nn.Parameter(torch.as_tensor(dataset.expr, dtype=torch.float32, device=dev).clone())
    gaze = torch.nn.Parameter(torch.as_tensor(dataset.gaze_deg, dtype=torch.float32, device=dev).clone())
    opt = torch.optim.Adam([expr, gaze], lr=lr)

    def _project_error(
        e_mat: torch.Tensor, g_mat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        reproj_sum = e_mat.new_tensor(0.0)
        anat_sum = e_mat.new_tensor(0.0)
        mean_px = e_mat.new_tensor(0.0)
        for i in range(n):
            V, _, _ = rig.forward(e_mat[i], g_mat[i], slide_lids=False, rigid_teeth=True)
            pts = V[lm_idx]
            cam = pts @ W_all[i, :3, :3].T + W_all[i, :3, 3]
            uv = (cam @ K_all[i].T)[:, :2] / cam[:, 2:3].clamp_min(1.0)
            diff = uv - tgt[i]
            err2 = (diff * diff).sum(dim=-1)
            reproj_sum = reproj_sum + (err2 * w[i]).sum() / w[i].sum().clamp_min(1e-6)
            mean_px = mean_px + torch.sqrt(err2 + 1e-8).mean()
            if eyeball_weight > 0.0:
                anat_sum = anat_sum + eyeball_weight * rig.eyeball_collision_loss(V)
            if sticky_lips_weight > 0.0:
                anat_sum = anat_sum + sticky_lips_weight * rig.sticky_lips_loss(V)
        return reproj_sum / n, anat_sum / n, mean_px / n

    with torch.no_grad():
        _, _, px_before = _project_error(expr, gaze)

    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        reproj, anat, _ = _project_error(expr, gaze)
        prior = prior_weight * (expr.square().mean() + 0.01 * (gaze / 30.0).square().mean())
        temp = expr.new_tensor(0.0)
        if n > 2 and temporal_weight > 0.0:
            vel = expr[1:] - expr[:-1]
            acc = vel[1:] - vel[:-1]
            temp = temporal_weight * (vel.square().mean() + 2.0 * acc.square().mean())
        loss = reproj + anat + prior + temp
        loss.backward()
        opt.step()
        with torch.no_grad():
            gaze.clamp_(-35.0, 35.0)

    with torch.no_grad():
        _, _, px_after = _project_error(expr, gaze)

    return {
        "expr": expr.detach().cpu().numpy().astype(np.float32),
        "gaze_deg": gaze.detach().cpu().numpy().astype(np.float32),
        "reproj_px_before": float(px_before.item()),
        "reproj_px_after": float(px_after.item()),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def _export_openxr_linear_adapter(
    oxr_conv: Any,
    gnm_np: Any,
    scale_mm: float,
    R_orth: np.ndarray,
    out_npz: Path,
) -> Path:  # pragma: no cover - requires optional google/GNM
    """Build calibrated 68-OpenXR -> 383-PCA linear matrix + pure eyelid closure basis."""
    names = list(oxr_conv.output_expression_names)
    n_oxr = len(names)
    eye_68 = np.eye(n_oxr, dtype=np.float32)
    W_68_383 = np.asarray(oxr_conv.openxr_to_pca(eye_68), dtype=np.float32)
    B_gnm_m = np.asarray(gnm_np.expression_basis, dtype=np.float32)  # (383, V, 3)
    B_cap_mm = np.einsum("evj,ij->evi", B_gnm_m * float(scale_mm), R_orth.astype(np.float32))
    # Build per-channel capture-mm basis for pure eyelid closure channels (eyes_closed_l/r).
    basis_cap = np.zeros((n_oxr, B_cap_mm.shape[1], 3), dtype=np.float32)
    for nm in ("eyes_closed_l", "eyes_closed_r"):
        if nm in names:
            idx = names.index(nm)
            basis_cap[idx] = np.tensordot(W_68_383[idx], B_cap_mm, axes=1)
    np.savez_compressed(
        out_npz,
        names=np.asarray(names),
        W=W_68_383,
        basis_cap=basis_cap,
    )
    return out_npz


def _fit_capture_official_gnm_v4(
    ds: CaptureDataset,
    *,
    subject_basis: Path | None = None,
    out_path: Path | None = None,
    steps: int = 650,
    calibration_steps: int | None = None,
    landmark_preset: str = "VIT_LARGE",
    landmark_workers: int = 1,
    refinement_steps: int = 1,
    accelerator: str | None = None,
    calibrated_cameras: bool = True,
    temporal: bool = True,
    multiview_shared_pose: bool = False,
    chunk_size: int = 65,
    chunk_overlap: int = 5,
    export_openxr: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:  # pragma: no cover - requires optional google/GNM + JAX/Optax stack
    """Official Apache-2.0 google/GNM v4 prediction + fitting pipeline.

    Faithfully composes Google's official `gnm.prediction` processors and fitter:
    - `DetectorTrackerBoxProcessor` (`SlidingWindowDetector` + `LandmarkTracker`) /
      `IndependentImageBoxProcessor` + `DenseLandmarksProcessor(refinement_steps=2)`.
    - `OutOfFrameWeightsProcessor(normalize=True)` with exact `(width, height)` ordering,
      followed by median-preserved anatomical part multipliers (`eyelid_keepabove` 76 pts,
      `eyes` 16 pts, `teeth` 22 pts, `lips` 72 pts, `tongue` 66 pts, `*_brow_region` 35 pts).
    - `GMRProcessor` (`VIT_LARGE` + cropped `camera_to_image` intrinsics, `max_identity_rms=1.5`)
      + `GNMPnPInitializer` (for uncalibrated monocular captures).
    - `FirstOrderFitter` with required `forward_fn`, ALL 17 official `face_losses`, and
      Google's 2-stage `presets.video_preset()` schedule (`UniformFrameSampler` calibration ->
      `ChunkSampler(steps_per_chunk=steps, freeze_overlap=True)` temporal optimization).
    - Exact `R_orth` eye-rotation -> capture-mm `[yaw_h, pitch_v]` conversion, official
      `OpenXRConversion` v4 export, and capture-mm `subject_basis.npz` handoff for Stage 1.
    """
    try:
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import jax.numpy as jnp
        import optax
        from gnm import gnm_specs
        from gnm.prediction import gnm_loader
        from gnm.prediction.fitter import (
            bounding_box as bbox_mod,
            camera as fit_cam,
            collection as col_mod,
            correspondences as corr_mod,
            first_order_fitter,
            forward as fwd_mod,
            landmarks as lm_mod,
            optimizer as opt_mod,
            parameter_container as pc_mod,
            parameters as param_mod,
            pending,
            sampling as samp_mod,
        )
        from gnm.prediction.fitter.losses import face_losses
        from gnm.prediction.fitter.processors import (
            gmr as gmr_proc,
            intrinsics as intr_proc,
            landmark_weights,
            pnp_initializer,
        )
        from gnm.prediction.fitter.scenarios import presets
        from gnm.prediction.models import catalog
        from gnm.prediction.predictors import gmr as gmr_mod
        from gnm.shape import gnm_jax, gnm_numpy, gnm_shape_specs
        from gnm.shape.conversion.openxr import openxr_conversion
    except ImportError as exc:
        raise RuntimeError(
            "Official `--backend gnm-v4` requires `google/GNM`, `jax`, and `optax`. "
            "Install them or use `--backend torch` with measured landmarks."
        ) from exc

    t0 = time.perf_counter()
    n = ds.num_frames

    # 1. Ensure official GLR-v4 729-point landmarks & tracked bounding boxes exist.
    lm_path = ds.root / "landmarks_glr729.npz"
    if ds.landmarks is not None:
        glr = ds.landmarks
    else:
        if not lm_path.is_file():
            extract_landmarks_glr729(
                ds.root,
                preset=landmark_preset,
                refinement_steps=refinement_steps,
                tracked=temporal and not multiview_shared_pose,
                workers=landmark_workers,
                accelerator=accelerator,
                out_path=lm_path,
            )
        glr_arc = np.load(lm_path, allow_pickle=False)
        glr = {k: np.asarray(glr_arc[k]) for k in glr_arc.files}

    lm_idx = np.asarray(glr["landmark_indices"], dtype=np.int32)
    lm_xy = np.asarray(glr["xy"], dtype=np.float32)
    lm_sig = np.asarray(glr["sig"], dtype=np.float32)
    lm_ok = (
        np.asarray(glr["ok"], dtype=bool)
        if "ok" in glr
        else np.all(np.isfinite(lm_xy), axis=(-2, -1))
    )

    # 2. Load official GNM v4 shape models, GMR-v4 VIT_LARGE, and all 17 face_losses.
    gnm_np = gnm_loader.load_gnm_from_remote(
        gnm_numpy.GNM,
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    acc_kw = _prediction_options(accelerator)
    gmr_model = gmr_mod.GMRModel.from_remote(
        version=gnm_specs.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset.VIT_LARGE,
        signature="inference_with_camera_to_image",
        **acc_kw,
    )
    all_losses = face_losses.build_face_loss(gnm_np=gnm_np)

    # 3. Resolve GNM meters <-> capture mm alignment & optional fixed subject identity/residual.
    fixed_identity: np.ndarray | None = None
    rest_residual_m = np.zeros((gnm_np.num_vertices, 3), dtype=np.float32)
    if subject_basis is not None and Path(subject_basis).is_file():
        sb = np.load(subject_basis, allow_pickle=False)
        if "identity" in sb.files:
            fixed_identity = np.asarray(sb["identity"], dtype=np.float32).reshape(-1)
            V_id_m = np.asarray(
                gnm_np.vertex_positions_bind_pose(
                    identity=fixed_identity, expression=np.zeros(383, dtype=np.float32)
                ),
                dtype=np.float64,
            )
            V_ref_cap = (
                (sb["v"] - sb["residual"]).astype(np.float64)
                if "residual" in sb.files
                else sb["v"].astype(np.float64)
            )
            scale_mm, R_orth, t_cap, _ = compute_gnm_similarity_alignment(V_id_m, V_ref_cap)
            V_full_m = ((sb["v"].astype(np.float64) - t_cap) / scale_mm) @ R_orth
            rest_residual_m = (V_full_m - V_id_m).astype(np.float32)
        elif all(k in sb.files for k in ("scale_mm", "R_orth", "t_cap")):
            scale_mm = float(sb["scale_mm"])
            R_orth = np.asarray(sb["R_orth"], dtype=np.float64)
            t_cap = np.asarray(sb["t_cap"], dtype=np.float64)
        else:
            scale_mm, R_orth, t_cap = default_gnm_to_capture_transform(
                gnm_np.template_joint_positions
            )
    else:
        scale_mm, R_orth, t_cap = default_gnm_to_capture_transform(
            gnm_np.template_joint_positions
        )

    # Load RGB frames for GMRProcessor (shape (1, F, 1, H, W, 3) or (1, 1, U, H, W, 3)).
    frames_u8 = np.stack([ds.get_image_u8(i) for i in range(n)], axis=0)

    # Build BoundingBox from saved tracker boxes or valid landmarks.
    if "boxes_xyxy" in glr:
        box_xyxy = np.asarray(glr["boxes_xyxy"], dtype=np.float32)
        box_conf = (
            np.asarray(glr["boxes_conf"], dtype=np.float32)
            if "boxes_conf" in glr
            else lm_ok.astype(np.float32)
        )
    else:
        box_xyxy = np.full((n, 4), np.nan, dtype=np.float32)
        box_conf = np.zeros((n,), dtype=np.float32)
        for i in range(n):
            valid_i = np.all(np.isfinite(lm_xy[i]), axis=-1) & (lm_sig[i] < 50.0)
            if np.any(valid_i):
                pts_i = lm_xy[i, valid_i]
                box_xyxy[i] = [
                    float(pts_i[:, 0].min()),
                    float(pts_i[:, 1].min()),
                    float(pts_i[:, 0].max()),
                    float(pts_i[:, 1].max()),
                ]
                box_conf[i] = 1.0
                lm_ok[i] = True

    # Shape layout: multi-view shared pose uses (P=1, F=1, U=N), sequence uses (P=1, F=N, U=1).
    if multiview_shared_pose:
        img_pfu = frames_u8[None, None]
        pts_pfu = lm_xy[None, None]
        sig_pfu = lm_sig[None, None]
        box_xyxy_pfu = box_xyxy[None, None]
        box_conf_pfu = box_conf[None, None]
        box_mask_pfu = lm_ok[None, None]
        K_pfu = ds.K[None, None].astype(np.float32)
        W_pfu = cap_cam_to_gnm_w2c(ds.W, scale_mm, R_orth, t_cap)[None, None]
        cam_sharing = pc_mod.ParameterSharing.PER_VIEW
        num_frames_fit = 1
    else:
        img_pfu = frames_u8[None, :, None]
        pts_pfu = lm_xy[None, :, None]
        sig_pfu = lm_sig[None, :, None]
        box_xyxy_pfu = box_xyxy[None, :, None]
        box_conf_pfu = box_conf[None, :, None]
        box_mask_pfu = lm_ok[None, :, None]
        K_pfu = ds.K[None, :, None].astype(np.float32)
        W_pfu = cap_cam_to_gnm_w2c(ds.W, scale_mm, R_orth, t_cap)[None, :, None]
        cam_sharing = pc_mod.ParameterSharing.PER_FRAME_VIEW
        num_frames_fit = n

    # Base precision weights matching DenseLandmarksProcessor (0.5 / sigma^2), masked for finite sigmas.
    raw_w_pfu = (
        np.asarray(glr["weights"], dtype=np.float32).reshape(pts_pfu.shape[:-1])
        if "weights" in glr
        else (0.5 / np.square(np.clip(sig_pfu, 1.0, 20.0))).astype(np.float32)
    )
    valid_lm_pfu = (
        np.all(np.isfinite(pts_pfu), axis=-1)
        & np.isfinite(raw_w_pfu)
        & (sig_pfu < 8.5)
        & box_mask_pfu[..., None]
    )
    raw_w_pfu = np.where(valid_lm_pfu, raw_w_pfu, 0.0).astype(np.float32)

    corr = corr_mod.LandmarkCorrespondences.create(indices=lm_idx)
    coll = col_mod.Collection.create(
        image=img_pfu,
        boxes=bbox_mod.BoundingBox.create(
            xyxy=jnp.asarray(box_xyxy_pfu),
            confidence=jnp.asarray(box_conf_pfu),
            mask=jnp.asarray(box_mask_pfu),
        ),
        landmarks=lm_mod.Landmarks.create(
            points=jnp.asarray(pts_pfu),
            correspondences=corr,
            weights=jnp.asarray(raw_w_pfu),
            mask=jnp.asarray(valid_lm_pfu),
        ),
    )

    # IMPORTANT: Camera.from_opencv expects image_size=(width, height)!
    if calibrated_cameras:
        cam = fit_cam.Camera.from_opencv(
            intrinsic_matrix=K_pfu,
            world_to_camera=W_pfu,
            image_size=(ds.width, ds.height),
            optimize_rotation=False,
            optimize_position=False,
            optimize_focal_length=False,
            sharing=cam_sharing,
        )
    else:
        cam = fit_cam.Camera.create(
            image_size=(ds.width, ds.height),
            optimize_rotation=False,
            optimize_position=False,
            optimize_focal_length=True,
            sharing=pc_mod.ParameterSharing.GLOBAL,
        )

    gnm_p = param_mod.GNMParameters.default(
        gnm_jnp,
        num_people=1,
        num_frames=num_frames_fit,
        optimize_identity=(fixed_identity is None),
        optimize_expression=True,
        optimize_rotations=True,
        optimize_translation=(not calibrated_cameras),
    )
    if fixed_identity is not None:
        gnm_p = gnm_p.replace(
            identity=gnm_p.identity.replace(value=jnp.asarray(fixed_identity[None, None, None]))
        )
    params = param_mod.FittingParameters(gnm=gnm_p, camera=cam)

    # 4. Run official OutOfFrameWeightsProcessor(normalize=True), then apply median-preserved
    # anatomical part multipliers AFTER power=0.25 normalization so eyelid_keepabove (76 pts),
    # eyes (16 pts), teeth (22 pts), lips (72 pts), and brows (35 pts) keep full priority!
    if not calibrated_cameras:
        coll, params = intr_proc.IntrinsicsFromImageSizeProcessor().process(coll, params)
    coll, params = landmark_weights.OutOfFrameWeightsProcessor(normalize=True).process(coll, params)

    vg_map = {
        name: np.asarray(gnm_np.vertex_group_mask(name), dtype=bool)
        for name in gnm_np.vertex_group_names
    }
    part_mult = build_glr729_part_multipliers(lm_idx, vg_map, preserve_median=True)
    boosted_w = jnp.asarray(coll.landmarks.weights) * jnp.asarray(part_mult)
    coll = coll.replace(landmarks=coll.landmarks.replace(weights=boosted_w))

    # 5. Official GMRProcessor warm-start (identity with max_identity_rms=1.5, expression,
    # SO(3)-averaged rotations, and root translation when uncalibrated).
    coll, params = gmr_proc.GMRProcessor(
        model=gmr_model,
        gnm_np=gnm_np,
        initialize_identity=(fixed_identity is None),
        initialize_expression=True,
        initialize_rotations=True,
        initialize_root=(not calibrated_cameras),
        max_identity_rms=1.5,
    ).process(coll, params)

    if not calibrated_cameras:
        coll, params = pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np).process(coll, params)

    # 6. Build exact forward_fn (required by FirstOrderFitter!).
    if calibrated_cameras:
        res_j = jnp.asarray(rest_residual_m, dtype=jnp.float32)
        R_orth_j = jnp.asarray(R_orth, dtype=jnp.float32)

        def fwd_fn(
            parameters: param_mod.FittingParameters, collection: col_mod.Collection
        ) -> fwd_mod.ForwardOutput:
            lm_obs = pending.require(collection.landmarks, "collection.landmarks")
            gp = pending.require(parameters.gnm, "parameters.gnm")
            cm = pending.require(parameters.camera, "parameters.camera")
            num_p, num_f, _ = collection.batch_shape
            b_gnm = gp.broadcast_to((num_p, num_f, 1))
            eff_cam = cm.broadcast_to(collection.batch_shape)

            # Calibrated cameras carry rigid head pose -> keep neck(0), head(1) at 0;
            # keep eyes conjugate & torsion-free in capture space via R_orth.
            raw_rot = b_gnm.rotations.value
            eye_avg = 0.5 * (raw_rot[..., 2, :] + raw_rot[..., 3, :])
            w_cap = jnp.einsum("ij,...j->...i", R_orth_j, eye_avg)
            w_cap = w_cap.at[..., 2].set(0.0)
            w_cap = jnp.clip(w_cap, -0.75, 0.75)
            w_gnm = jnp.einsum("ji,...j->...i", R_orth_j, w_cap)
            rot_clean = jnp.zeros_like(raw_rot)
            rot_clean = rot_clean.at[..., 2, :].set(w_gnm)
            rot_clean = rot_clean.at[..., 3, :].set(w_gnm)

            id_val = b_gnm.identity.value
            expr_raw = b_gnm.expression.value
            expr_val = jnp.concatenate(
                [
                    jnp.clip(expr_raw[..., :350], -3.5, 3.5),
                    jnp.clip(expr_raw[..., 350:382], -12.0, 12.0),
                    jnp.clip(expr_raw[..., 382:], -3.5, 3.5),
                ],
                axis=-1,
            )
            t_zero = jnp.zeros_like(b_gnm.translation.value)
            just_expr_v = gnm_jnp.vertex_positions_bind_pose(id_val, expr_val) + res_j
            bind_joints = gnm_jnp.joint_positions_bind_pose(id_val)
            vertices_3d = gnm_jnp.vertex_positions_world(just_expr_v, bind_joints, rot_clean, t_zero)
            joint_transforms = gnm_jnp.joint_transforms_world(bind_joints, rot_clean, t_zero)
            lm_3d = lm_obs.correspondences.apply(vertices_3d)
            lm_2d = eff_cam.project(lm_3d)
            return fwd_mod.ForwardOutput(
                gnm_output=fwd_mod.GNMForwardOutput(
                    vertices=jnp.asarray(vertices_3d),
                    joint_transforms=jnp.asarray(joint_transforms),
                    just_expression_vertices=jnp.asarray(just_expr_v),
                ),
                camera=eff_cam,
                landmarks_3d=jnp.asarray(lm_3d),
                landmarks_2d=jnp.asarray(lm_2d),
            )
    else:

        def fwd_fn(
            parameters: param_mod.FittingParameters, collection: col_mod.Collection
        ) -> fwd_mod.ForwardOutput:
            return fwd_mod.landmark_fitting_forward(
                parameters=parameters, collection=collection, gnm_jnp=gnm_jnp
            )

    def _eval_reproj(p_cur: Any) -> float:
        out = fwd_fn(p_cur, coll)
        p2d = np.asarray(out.landmarks_2d)
        tgt = np.asarray(coll.landmarks.points)
        wt = np.asarray(coll.landmarks.weights)
        d = np.linalg.norm(p2d - tgt, axis=-1)
        m = wt > 1e-4
        return float(d[m].mean()) if np.any(m) else 0.0

    reproj_before = _eval_reproj(params)

    # 7. Build Google's official 2-stage video_preset schedule (keyframe calibration -> chunked temporal).
    adam_opt = functools.partial(optax.adam, b1=0.95, b2=0.99)
    stages: list[Any] = []
    if fixed_identity is None:
        cal_steps = int(calibration_steps if calibration_steps is not None else steps)
        cal_sampler = (
            samp_mod.UniformFrameSampler(max_frames=min(100, num_frames_fit))
            if num_frames_fit > 1
            else samp_mod.IdentitySampler()
        )
        stages.append(
            opt_mod.StageConfig(
                name="calibration",
                num_steps=cal_steps,
                learning_rate=presets.warmup_cosine_schedule(cal_steps),
                optimizer=adam_opt,
                sampler=cal_sampler,
                early_stopping=False,
                disabled_terms=presets.TEMPORAL_TERM_NAMES,
                overrides={
                    "gnm.identity.optimize": True,
                    "gnm.expression.optimize": True,
                    "gnm.rotations.optimize": True,
                    "gnm.translation.optimize": (not calibrated_cameras),
                    "expression_prior.weight": 1.0,
                },
            )
        )

    use_temporal = bool(temporal and (not multiview_shared_pose) and num_frames_fit > 1)
    if use_temporal and num_frames_fit > chunk_size:
        eff_overlap = max(1, min(int(chunk_overlap), int(chunk_size) - 1))
        main_sampler = samp_mod.ChunkSampler(
            chunk_size=int(chunk_size),
            overlap=eff_overlap,
            steps_per_chunk=int(steps),
            freeze_overlap=True,
        )
    else:
        main_sampler = samp_mod.IdentitySampler()

    main_overrides: dict[str, Any] = {
        "gnm.identity.optimize": False,
        "gnm.expression.optimize": True,
        "gnm.rotations.optimize": True,
        "gnm.translation.optimize": (not calibrated_cameras),
    }
    if not calibrated_cameras:
        main_overrides["camera.focal_length.optimize"] = False

    stages.append(
        opt_mod.StageConfig(
            name="temporal_fitting" if use_temporal else "multiview_fitting",
            num_steps=int(steps),
            learning_rate=presets.warmup_cosine_schedule(int(steps)),
            optimizer=adam_opt,
            sampler=main_sampler,
            early_stopping=False,
            disabled_terms=() if use_temporal else presets.TEMPORAL_TERM_NAMES,
            overrides=main_overrides,
        )
    )

    fitter = first_order_fitter.FirstOrderFitter(
        stages=tuple(stages),
        forward_fn=fwd_fn,
        losses=all_losses,
        verbose=verbose,
    )
    _, fitted = fitter.process(coll, params)
    reproj_after = _eval_reproj(fitted)

    # 8. Extract fitted parameters with exact R_orth capture-mm gaze conversion.
    id_out = np.asarray(fitted.gnm.identity.value[0, 0, 0], dtype=np.float32)
    if multiview_shared_pose:
        expr_out = np.broadcast_to(
            np.asarray(fitted.gnm.expression.value[0, 0, 0], dtype=np.float32), (n, 383)
        ).copy()
        rot_out = np.broadcast_to(
            np.asarray(fitted.gnm.rotations.value[0, 0, 0], dtype=np.float32), (n, 4, 3)
        ).copy()
    else:
        expr_out = np.asarray(fitted.gnm.expression.value[0, :, 0], dtype=np.float32)
        rot_out = np.asarray(fitted.gnm.rotations.value[0, :, 0], dtype=np.float32)

    # Apply same anatomical clamp used in forward for deployed tracks.
    expr_deployed = expr_out.copy()
    expr_deployed[:, :350] = np.clip(expr_deployed[:, :350], -3.5, 3.5)
    expr_deployed[:, 350:382] = np.clip(expr_deployed[:, 350:382], -12.0, 12.0)
    expr_deployed[:, 382:] = np.clip(expr_deployed[:, 382:], -3.5, 3.5)

    gaze_out = gnm_eye_rot_to_cap_gaze_deg(rot_out, R_orth).clip(
        -np.rad2deg(0.75), np.rad2deg(0.75)
    ).astype(np.float32)
    rot_deployed = cap_gaze_deg_to_gnm_rot4x3(gaze_out, R_orth) if calibrated_cameras else rot_out

    # 9. Official OpenXRConversion v4 export + subject_basis.npz + fitter vertex-groups handoff.
    from .manifest import discover_gnm_vertex_groups_dir

    extra_save: dict[str, Any] = {}
    if not calibrated_cameras:
        if multiview_shared_pose:
            trans_out = np.broadcast_to(
                np.asarray(fitted.gnm.translation.value[0, 0, 0], dtype=np.float32), (n, 3)
            ).copy()
        else:
            trans_out = np.asarray(fitted.gnm.translation.value[0, :, 0], dtype=np.float32)
        extra_save["translation_m"] = trans_out

    openxr_adapter_path: Path | None = None
    if export_openxr:
        oxr_conv = openxr_conversion.OpenXRConversion.from_remote(
            version=gnm_specs.GNMMajorVersion.V4,
            source=gnm_shape_specs.GNMRemoteSource.HTTP,
        )
        oxr_68 = np.asarray(
            oxr_conv.pca_to_openxr(
                expr_deployed,
                left_eye_rotation=rot_deployed[:, 2],
                right_eye_rotation=rot_deployed[:, 3],
            ),
            dtype=np.float32,
        )
        extra_save["openxr68"] = oxr_68
        extra_save["openxr_names"] = np.asarray(list(oxr_conv.output_expression_names))
        openxr_adapter_path = _export_openxr_linear_adapter(
            oxr_conv, gnm_np, scale_mm, R_orth, ds.root / "openxr68_to_gnm383.npz"
        )

    # Export installed google-gnm fitter vertex groups into a compact local capture bundle so
    # slim PyTorch/CUDA environments without google-gnm/TensorFlow receive all official masks.
    vg_bundle_path: Path | None = None
    vg_src = discover_gnm_vertex_groups_dir()
    if vg_src is not None and vg_src.is_dir():
        vg_arrays: dict[str, np.ndarray] = {}
        for p in sorted(vg_src.glob("*.npz")):
            with np.load(p, allow_pickle=False) as d:
                if p.stem in d.files:
                    vg_arrays[p.stem] = (np.asarray(d[p.stem]) > 0.5).astype(np.uint8)
        if vg_arrays:
            vg_bundle_path = ds.root / "fitter_vertex_groups.npz"
            np.savez_compressed(vg_bundle_path, **vg_arrays)

    # Bake fitted subject neutral mesh & expression basis in capture mm for Stage 1 training.
    V_subj_m = (
        np.asarray(
            gnm_np.vertex_positions_bind_pose(
                identity=id_out, expression=np.zeros(383, dtype=np.float32)
            ),
            dtype=np.float64,
        )
        + rest_residual_m.astype(np.float64)
    )
    V_subj_cap = (scale_mm * (V_subj_m @ R_orth.T) + t_cap).astype(np.float32)
    B_gnm_m = np.asarray(gnm_np.expression_basis, dtype=np.float64)
    B_subj_cap = np.einsum("evj,ij->evi", B_gnm_m * scale_mm, R_orth).astype(np.float32)
    subj_path = ds.root / "subject_basis.npz"
    np.savez_compressed(
        subj_path,
        v=V_subj_cap,
        basis=B_subj_cap,
        identity=id_out,
        scale_mm=np.asarray(scale_mm, dtype=np.float64),
        R_orth=R_orth.astype(np.float64),
        t_cap=t_cap.astype(np.float64),
        rest_residual_m=rest_residual_m.astype(np.float32),
    )

    dst = out_path or (ds.root / "gnm_v4_fits.npz")
    np.savez_compressed(
        dst,
        expr=expr_deployed,
        raw_expr=expr_out,
        gaze_deg=gaze_out,
        rotations=rot_deployed,
        identity=id_out,
        scale_mm=np.asarray(scale_mm, dtype=np.float64),
        R_orth=R_orth.astype(np.float64),
        t_cap=t_cap.astype(np.float64),
        **extra_save,
    )

    # Update capture.json metadata so downstream stages pick up fits, subject_basis, and OpenXR.
    meta_path = ds.root / "capture.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        meta["gnm_fits_file"] = (
            dst.relative_to(ds.root).as_posix() if dst.is_relative_to(ds.root) else str(dst)
        )
        meta["subject_basis_file"] = subj_path.relative_to(ds.root).as_posix()
        if vg_bundle_path is not None:
            meta["vertex_groups_file"] = vg_bundle_path.relative_to(ds.root).as_posix()
        if openxr_adapter_path is not None:
            meta["openxr_file"] = openxr_adapter_path.relative_to(ds.root).as_posix()
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "backend": "gnm-v4",
        "fits_path": str(dst),
        "subject_basis_path": str(subj_path),
        "vertex_groups_path": str(vg_bundle_path) if vg_bundle_path else None,
        "openxr_adapter_path": str(openxr_adapter_path) if openxr_adapter_path else None,
        "num_frames": n,
        "stages": [s.name for s in stages],
        "reproj_px_before": round(reproj_before, 4),
        "reproj_px_after": round(reproj_after, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def fit_capture(
    capture_dir: Path,
    *,
    gnm_model: Path | None = None,
    subject_basis: Path | None = None,
    backend: str = "auto",
    steps: int | None = None,
    landmark_workers: int = 1,
    landmark_preset: str = "VIT_LARGE",
    refinement_steps: int = 1,
    accelerator: str | None = None,
    calibrated_cameras: bool = True,
    temporal: bool = True,
    out_path: Path | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Fit GNM v4 expression & gaze tracks to a capture directory and write `gnm_v4_fits.npz`."""
    if landmark_workers < 1:
        raise ValueError("Landmark workers must be positive")
    ds = load_capture(capture_dir)
    try:
        meta = json.loads((ds.root / "capture.json").read_text(encoding="utf-8-sig"))
        synthetic = (
            meta.get("synthetic_rig_file") == "synthetic_rig.npz"
            and (ds.root / "synthetic_rig.npz").is_file()
        )
        if backend == "auto":
            backend = "torch" if synthetic else "gnm-v4"
        if backend not in ("torch", "gnm-v4"):
            raise ValueError(f"Unknown fitting backend: {backend}")
        if steps is None:
            steps = 650 if backend == "gnm-v4" else 120
        if backend == "gnm-v4":
            is_stereo_only = bool(np.all(ds.kind == KIND_STEREO))
            return _fit_capture_official_gnm_v4(
                ds,
                subject_basis=subject_basis,
                out_path=out_path,
                steps=steps,
                landmark_preset=landmark_preset,
                landmark_workers=landmark_workers,
                refinement_steps=refinement_steps,
                accelerator=accelerator,
                calibrated_cameras=calibrated_cameras,
                temporal=temporal and (not is_stereo_only),
                multiview_shared_pose=is_stereo_only,
            )

        if ds.landmarks is None and not synthetic:
            raise ValueError(
                "Torch fitting needs measured landmarks for real captures. "
                "Use --backend gnm-v4 to extract them from RGB."
            )
        import torch

        rig = load_rig_from_capture_or_gnm(
            ds.root, gnm_model=gnm_model, subject_basis=subject_basis, device=device
        )
        if ds.landmarks is not None:
            lm_idx = ds.landmarks["landmark_indices"].astype(np.int64)
            tgt_xy = ds.landmarks["xy"].astype(np.float32)
            wts = build_glr729_landmark_weights(
                tgt_xy, ds.landmarks["sig"], lm_idx, rig.G, width=ds.width, height=ds.height
            )
        else:
            lm_idx = np.arange(min(rig.num_vertices, 32), dtype=np.int64)
            tgt_xy = np.zeros((ds.num_frames, len(lm_idx), 2), dtype=np.float32)
            with torch.no_grad():
                for i in range(ds.num_frames):
                    e_t, g_t = ds.get_pose_tensors(i, rig.device)
                    W_t, K_t = ds.get_camera_tensors(i, rig.device)
                    V, _, _ = rig.forward(e_t, g_t, slide_lids=False, rigid_teeth=True)
                    cam = V[lm_idx] @ W_t[:3, :3].T + W_t[:3, 3]
                    uv = (cam @ K_t.T)[:, :2] / cam[:, 2:3].clamp_min(1.0)
                    tgt_xy[i] = uv.cpu().numpy()
            wts = np.ones((ds.num_frames, len(lm_idx)), dtype=np.float32)

        res = fit_gnm_torch(
            rig,
            ds,
            landmark_indices=lm_idx,
            target_xy=tgt_xy,
            weights=wts,
            steps=steps,
            temporal_weight=0.05 if temporal else 0.0,
        )
        dst = out_path or (ds.root / "gnm_v4_fits.npz")
        np.savez(dst, expr=res["expr"], gaze_deg=res["gaze_deg"])

        meta_path = ds.root / "capture.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        meta["gnm_fits_file"] = (
            dst.relative_to(ds.root).as_posix() if dst.is_relative_to(ds.root) else str(dst)
        )
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        return {
            "backend": "torch",
            "fits_path": str(dst),
            "num_frames": ds.num_frames,
            "reproj_px_before": round(res["reproj_px_before"], 4),
            "reproj_px_after": round(res["reproj_px_after"], 4),
            "elapsed_s": res["elapsed_s"],
        }
    finally:
        ds.close()

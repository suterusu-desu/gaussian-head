"""Documented capture dataset contract, loader, and synthetic fixture generator.

Capture Directory Layout (`capture.json` + `cameras.npz` + `frames/` or `frames.npy`):
- `capture.json`: metadata (`format = "gaussian-head.capture/1"`, `width`, `height`, `fps`,
  `frames_file` or `frames_dir`, optional `landmarks_file`, optional `gnm_fits_file`).
- `cameras.npz`:
    * `W`: (N, 4, 4) float32 OpenCV world-to-camera matrices in head-local mm (+Y down, -Z anterior)
    * `K`: (N, 3, 3) float32 pinhole intrinsics
    * `kind`: (N,) uint8 (0 = neutral orbit, 1 = dynamic performance, 2 = multi-view stereo)
    * `is_val`: (N,) bool held-out validation mask (never trained on)
    * `expr`: optional (N, E) float32 initial or fitted GNM expression coefficients
    * `gaze_deg`: optional (N, 2) float32 gaze [yaw_h, pitch_v] in degrees
- `frames.npy`: (N, H, W, 3) uint8 RGB array (memory-mapped) OR `frames/000000.png` ...
- Optional `landmarks_glr729.npz`: `landmark_indices` (729,), `xy` (N, 729, 2), `sig` (N, 729), `ok` (N,).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch
    from .rig import GNMRig

CAPTURE_FORMAT = "gaussian-head.capture/1"
KIND_NEUTRAL = 0
KIND_DYNAMIC = 1
KIND_STEREO = 2


@dataclass
class CaptureDataset:
    """In-memory or memory-mapped multi-view / dynamic head capture bank."""

    root: Path
    width: int
    height: int
    fps: float
    W: np.ndarray  # (N, 4, 4)
    K: np.ndarray  # (N, 3, 3)
    kind: np.ndarray  # (N,) uint8
    is_val: np.ndarray  # (N,) bool
    expr: np.ndarray  # (N, E)
    gaze_deg: np.ndarray  # (N, 2)
    frames_mmap: np.ndarray | None
    frame_paths: list[Path] | None
    landmarks: dict[str, np.ndarray] | None = None

    @property
    def num_frames(self) -> int:
        return int(len(self.W))

    def close(self) -> None:
        """Release any open memory-mapped frames handle (important on Windows)."""
        if self.frames_mmap is not None:
            mm = getattr(self.frames_mmap, "_mmap", None)
            if mm is not None:
                mm.close()
            self.frames_mmap = None

    def __enter__(self) -> "CaptureDataset":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def train_indices(self, kind: int | None = None) -> np.ndarray:
        mask = ~self.is_val
        if kind is not None:
            mask &= self.kind == kind
        return np.flatnonzero(mask)

    def val_indices(self, kind: int | None = None) -> np.ndarray:
        mask = self.is_val.copy()
        if kind is not None:
            mask &= self.kind == kind
        return np.flatnonzero(mask)

    def get_image_u8(self, index: int) -> np.ndarray:
        if self.frames_mmap is not None:
            return np.array(self.frames_mmap[index], dtype=np.uint8, copy=True)
        assert self.frame_paths is not None
        with Image.open(self.frame_paths[index]) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def get_image_tensor(self, index: int, device: torch.device) -> torch.Tensor:
        import torch

        img = self.get_image_u8(index)
        return torch.as_tensor(img, dtype=torch.float32, device=device) / 255.0

    def get_camera_tensors(
        self, index: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        return (
            torch.as_tensor(self.W[index], dtype=torch.float32, device=device),
            torch.as_tensor(self.K[index], dtype=torch.float32, device=device),
        )

    def get_pose_tensors(
        self, index: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        return (
            torch.as_tensor(self.expr[index], dtype=torch.float32, device=device),
            torch.as_tensor(self.gaze_deg[index], dtype=torch.float32, device=device),
        )


def load_capture(capture_dir: Path, *, expr_dim: int = 383) -> CaptureDataset:
    """Load and validate a `gaussian-head.capture/1` dataset directory."""
    root = Path(capture_dir).resolve()
    meta_path = root / "capture.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing capture metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    if meta.get("format") != CAPTURE_FORMAT:
        raise ValueError(
            f"Unsupported capture format {meta.get('format')!r}; expected {CAPTURE_FORMAT!r}"
        )
    cam_path = root / meta.get("cameras_file", "cameras.npz")
    if not cam_path.is_file():
        raise FileNotFoundError(f"Missing cameras archive: {cam_path}")
    cam = np.load(cam_path, allow_pickle=False)
    W = np.asarray(cam["W"], dtype=np.float32)
    K = np.asarray(cam["K"], dtype=np.float32)
    if K.ndim == 2:
        K = np.broadcast_to(K[None], (len(W), 3, 3)).copy()
    n = len(W)
    if W.shape != (n, 4, 4) or K.shape != (n, 3, 3):
        raise ValueError(f"Invalid camera shapes W={W.shape}, K={K.shape}")

    kind = (
        np.asarray(cam["kind"], dtype=np.uint8)
        if "kind" in cam.files
        else np.zeros(n, dtype=np.uint8)
    )
    is_val = (
        np.asarray(cam["is_val"], dtype=bool)
        if "is_val" in cam.files
        else (np.arange(n) % 10 == 9)
    )

    fits_rel = meta.get("gnm_fits_file")
    if fits_rel and (root / fits_rel).is_file():
        fits = np.load(root / fits_rel, allow_pickle=False)
        expr = np.asarray(fits["expr"], dtype=np.float32)
        gaze = np.asarray(fits["gaze_deg"], dtype=np.float32)
    else:
        expr = (
            np.asarray(cam["expr"], dtype=np.float32)
            if "expr" in cam.files
            else np.zeros((n, expr_dim), dtype=np.float32)
        )
        gaze = (
            np.asarray(cam["gaze_deg"], dtype=np.float32)
            if "gaze_deg" in cam.files
            else np.zeros((n, 2), dtype=np.float32)
        )

    frames_mmap = None
    frame_paths = None
    if meta.get("frames_file"):
        fp = root / meta["frames_file"]
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frames array: {fp}")
        frames_mmap = np.load(fp, mmap_mode="r")
        if len(frames_mmap) != n:
            raise ValueError(f"Frame count mismatch: cameras={n}, frames={len(frames_mmap)}")
    else:
        fdir = root / meta.get("frames_dir", "frames")
        if not fdir.is_dir():
            raise FileNotFoundError(f"Missing frames directory: {fdir}")
        frame_paths = sorted(p for p in fdir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if len(frame_paths) != n:
            raise ValueError(f"Frame count mismatch: cameras={n}, files={len(frame_paths)}")

    landmarks = None
    lm_rel = meta.get("landmarks_file")
    if lm_rel and (root / lm_rel).is_file():
        lm_npz = np.load(root / lm_rel, allow_pickle=False)
        landmarks = {k: np.asarray(lm_npz[k]) for k in lm_npz.files}

    return CaptureDataset(
        root=root,
        width=int(meta["width"]),
        height=int(meta["height"]),
        fps=float(meta.get("fps", 30.0)),
        W=W,
        K=K,
        kind=kind,
        is_val=is_val,
        expr=expr,
        gaze_deg=gaze,
        frames_mmap=frames_mmap,
        frame_paths=frame_paths,
        landmarks=landmarks,
    )


def make_synthetic_rig(device: str | torch.device = "cpu") -> GNMRig:
    """Build a small deterministic synthetic GNM-compatible head rig for CPU/CI tests."""
    import torch
    from .rig import (
        GNMRig,
        PART_EYE_INNER,
        PART_HAIR,
        PART_LIP_LOWER,
        PART_LIP_UPPER,
        PART_SKIN,
        PART_TEETH_LOWER,
        PART_TEETH_UPPER,
        rodrigues,
    )
    V_rest = np.array(
        [
            # 0..2: Upper forehead / hairline skin (y = -52..-46, z = -30) -> cranial gate == 0
            [-10.0, -52.0, -30.0],
            [10.0, -52.0, -30.0],
            [0.0, -46.0, -32.0],
            # 3..5: Hair lock behind hairline -> PART_HAIR
            [-12.0, -48.0, 5.0],
            [12.0, -48.0, 5.0],
            [0.0, -40.0, 8.0],
            # 6..8: Brow skin (y = -15..-8, z = -55) -> cranial gate == 1
            [-12.0, -15.0, -55.0],
            [12.0, -15.0, -55.0],
            [0.0, -8.0, -56.0],
            # 9..11: Upper eyelid skin (y = -4..0, z = -58)
            [-8.0, -4.0, -58.0],
            [8.0, -4.0, -58.0],
            [0.0, 0.0, -59.0],
            # 12..15: Upper dental arch
            [-12.0, 32.0, -48.0],
            [12.0, 32.0, -48.0],
            [0.0, 32.0, -54.0],
            [0.0, 37.0, -53.0],
            # 16..19: Lower dental arch
            [-11.0, 42.0, -47.0],
            [11.0, 42.0, -47.0],
            [0.0, 42.0, -53.0],
            [0.0, 47.0, -52.0],
            # 20..22: Upper lip
            [-10.0, 30.0, -57.0],
            [10.0, 30.0, -57.0],
            [0.0, 34.0, -58.0],
            # 23..25: Lower lip
            [-10.0, 35.0, -57.0],
            [10.0, 35.0, -57.0],
            [0.0, 39.0, -58.0],
            # 26..28: Left cheek skin
            [22.0, 12.0, -50.0],
            [38.0, 16.0, -42.0],
            [26.0, 28.0, -46.0],
            # 29..31: Right cheek skin
            [-22.0, 12.0, -50.0],
            [-38.0, 16.0, -42.0],
            [-26.0, 28.0, -46.0],
            # 32..34: Left eyeball anterior iris/sclera (joint 2 = left_eye)
            [20.0, -1.0, -52.0],
            [26.0, -1.0, -52.0],
            [23.0, 2.0, -52.5],
            # 35..37: Right eyeball anterior iris/sclera (joint 3 = right_eye)
            [-26.0, -1.0, -52.0],
            [-20.0, -1.0, -52.0],
            [-23.0, 2.0, -52.5],
        ],
        dtype=np.float32,
    )
    F_np = np.array(
        [
            [0, 1, 2],    # 0: hairline skin
            [3, 4, 5],    # 1: hair
            [6, 7, 8],    # 2: brow skin
            [9, 10, 11],  # 3: upper lid
            [12, 13, 14], # 4: upper teeth
            [16, 17, 18], # 5: lower teeth
            [20, 21, 22], # 6: upper lip
            [23, 24, 25], # 7: lower lip
            [26, 27, 28], # 8: left cheek
            [29, 30, 31], # 9: right cheek
            [32, 33, 34], # 10: left eye inner
            [35, 36, 37], # 11: right eye inner
        ],
        dtype=np.int64,
    )
    tri_parts = np.array(
        [
            PART_SKIN,
            PART_HAIR,
            PART_SKIN,
            PART_SKIN,
            PART_TEETH_UPPER,
            PART_TEETH_LOWER,
            PART_LIP_UPPER,
            PART_LIP_LOWER,
            PART_SKIN,
            PART_SKIN,
            PART_EYE_INNER,
            PART_EYE_INNER,
        ],
        dtype=np.int64,
    )
    # 6 expression modes (first 3 upper-face, last 3 lower-face).
    B_exp = np.zeros((6, len(V_rest), 3), dtype=np.float32)
    # Mode 0: blink with intentional rogue 6.5mm hairline pull -> cranial attenuation zeroes it!
    B_exp[0, 0:6, 1] = 6.5
    B_exp[0, 9:12, 1] = 7.0
    # Mode 1: brow raise (-Y)
    B_exp[1, 6:9, 1] = -5.0
    # Mode 2: squint/cheek lift
    B_exp[2, 26:32, 1] = -2.5
    # Mode 3: jaw open (rigid rotation + intentional 2mm shear noise -> rigidify_arch removes shear!)
    rot_jaw = rodrigues(torch.tensor([0.22, 0.0, 0.0], dtype=torch.float32)).numpy()
    arch_c = V_rest[16:20].mean(axis=0)
    rigid_disp = (V_rest[16:20] - arch_c) @ rot_jaw.T + arch_c + np.array([0.0, 9.0, 2.0]) - V_rest[16:20]
    shear_noise = np.array(
        [[1.8, -0.9, 0.5], [-2.1, 0.4, -0.7], [0.3, 1.4, 1.1], [-0.4, -1.2, -0.9]],
        dtype=np.float32,
    )
    B_exp[3, 16:20] = rigid_disp + shear_noise
    B_exp[3, 23:26, 1] = 8.5
    # Mode 4: smile retraction pushing lips posteriorly (+Z) -> dental barrier protects lips!
    B_exp[4, 23:26, 2] = 9.0
    B_exp[4, 26:32, 1] = -3.0
    # Mode 5: pucker (-Z)
    B_exp[5, 20:26, 2] = -4.5

    n_v = len(V_rest)
    groups = {
        "skin_exterior": np.isin(np.arange(n_v), [0, 1, 2, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]),
        "upper_teeth_and_gums": np.isin(np.arange(n_v), [12, 13, 14, 15]),
        "lower_teeth_and_gums": np.isin(np.arange(n_v), [16, 17, 18, 19]),
        "upper_lip": np.isin(np.arange(n_v), [20, 21, 22]),
        "lower_lip": np.isin(np.arange(n_v), [23, 24, 25]),
        "mouth_sock": np.zeros(n_v, dtype=bool),
        "tongue": np.zeros(n_v, dtype=bool),
        "eyes": np.isin(np.arange(n_v), [32, 33, 34, 35, 36, 37]),
        "ears": np.isin(np.arange(n_v), [3, 4, 5]),
        "teeth": np.isin(np.arange(n_v), [12, 13, 14, 15, 16, 17, 18, 19]),
    }
    W_lbs = np.zeros((4, n_v), dtype=np.float32)
    W_lbs[1, :] = 1.0
    W_lbs[1, 32:38] = 0.0
    W_lbs[2, 32:35] = 1.0  # left_eye
    W_lbs[3, 35:38] = 1.0  # right_eye
    J_rest = np.array(
        [
            [0.0, 120.0, 0.0],    # 0: neck/root
            [0.0, 0.0, 0.0],      # 1: head
            [23.0, 0.0, -45.0],   # 2: left_eye center
            [-23.0, 0.0, -45.0],  # 3: right_eye center
        ],
        dtype=np.float32,
    )
    return GNMRig(
        V_rest=V_rest,
        F_np=F_np,
        B_exp=B_exp,
        W_lbs=W_lbs,
        parents=[-1, 0, 1, 1],
        J_rest=J_rest,
        vertex_groups=groups,
        tri_part_id=tri_parts,
        upper_face_mode_count=3,
        device=device,
    )


def create_synthetic_capture(
    out_dir: Path,
    *,
    resolution: int = 32,
    n_neutral: int = 6,
    n_dynamic: int = 6,
) -> dict[str, Any]:
    """Generate a tiny runnable synthetic capture dataset + rig for end-to-end testing."""
    import torch
    from .model import VolumetricGaussianHead, rasterize_gaussians
    from .verify import make_pinhole_camera

    root = Path(out_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rig = make_synthetic_rig(device="cpu")
    gt_head = VolumetricGaussianHead.seed_from_rig(rig, splats_per_tri=2, seed=13)
    with torch.no_grad():
        # Give distinct anatomical colors so training has clear photometric gradient.
        palette = torch.tensor(
            [
                [0.74, 0.56, 0.46],  # skin
                [0.14, 0.11, 0.10],  # hair
                [0.65, 0.48, 0.40],  # lid_u
                [0.65, 0.48, 0.40],  # lid_l
                [0.72, 0.36, 0.34],  # lip_u
                [0.70, 0.34, 0.32],  # lip_l
                [0.88, 0.86, 0.84],  # eye
                [0.95, 0.95, 0.98],  # cornea
                [0.24, 0.10, 0.10],  # mouth_sock
                [0.92, 0.90, 0.85],  # teeth_u
                [0.90, 0.88, 0.83],  # teeth_l
                [0.68, 0.30, 0.30],  # tongue
                [0.10, 0.08, 0.08],  # lash
            ],
            dtype=torch.float32,
        )
        gt_head.sh0.copy_(palette[gt_head.part_id] / 0.28209479177387814)

    n_total = n_neutral + n_dynamic
    W_all = np.zeros((n_total, 4, 4), dtype=np.float32)
    K_all = np.zeros((n_total, 3, 3), dtype=np.float32)
    kind = np.zeros(n_total, dtype=np.uint8)
    is_val = np.zeros(n_total, dtype=bool)
    expr = np.zeros((n_total, rig.expr_dim), dtype=np.float32)
    gaze = np.zeros((n_total, 2), dtype=np.float32)
    frames = np.zeros((n_total, resolution, resolution, 3), dtype=np.uint8)

    yaws_n = np.linspace(-30.0, 30.0, n_neutral)
    for i in range(n_neutral):
        W_i, K_i = make_pinhole_camera(
            yaw_deg=float(yaws_n[i]),
            pitch_deg=float(6.0 * np.sin(i)),
            distance_mm=240.0,
            focal_px=float(resolution * 2.2),
            width=resolution,
            height=resolution,
            target_mm=(0.0, 0.0, -40.0),
        )
        W_all[i] = W_i.astype(np.float32)
        K_all[i] = K_i.astype(np.float32)
        kind[i] = KIND_NEUTRAL
        is_val[i] = i == n_neutral - 1

    for j in range(n_dynamic):
        idx = n_neutral + j
        W_i, K_i = make_pinhole_camera(
            yaw_deg=float(20.0 * np.sin(j)),
            pitch_deg=0.0,
            distance_mm=240.0,
            focal_px=float(resolution * 2.2),
            width=resolution,
            height=resolution,
            target_mm=(0.0, 0.0, -40.0),
        )
        W_all[idx] = W_i.astype(np.float32)
        K_all[idx] = K_i.astype(np.float32)
        kind[idx] = KIND_DYNAMIC
        is_val[idx] = j == n_dynamic - 1
        expr[idx, j % rig.expr_dim] = 0.85

    with torch.no_grad():
        for i in range(n_total):
            e_t = torch.as_tensor(expr[i], dtype=torch.float32)
            g_t = torch.as_tensor(gaze[i], dtype=torch.float32)
            W_t = torch.as_tensor(W_all[i], dtype=torch.float32)
            K_t = torch.as_tensor(K_all[i], dtype=torch.float32)
            ev = gt_head.forward_field(e_t, g_t, W_t)
            rgb, _, _ = rasterize_gaussians(
                ev, W_t, K_t, width=resolution, height=resolution, background=gt_head.bg
            )
            frames[i] = np.round(rgb.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)

    np.save(root / "frames.npy", frames)
    np.savez(
        root / "cameras.npz",
        W=W_all,
        K=K_all,
        kind=kind,
        is_val=is_val,
        expr=expr,
        gaze_deg=gaze,
    )
    # Also save synthetic rig arrays so CLI commands can load it without external GNM cache.
    np.savez(
        root / "synthetic_rig.npz",
        V_rest=rig.V_rest_np,
        F=rig.F_np,
        B_exp=rig.B_exp_np,
        tri_part=rig.tri_part_np,
        W_lbs=rig.W_lbs_np,
        J_rest=rig.J_rest_np,
        parents=np.array(rig.parents, dtype=np.int64),
        **{f"g_{k}": v.astype(np.uint8) for k, v in rig.G.items()},
    )
    meta = {
        "format": CAPTURE_FORMAT,
        "width": resolution,
        "height": resolution,
        "fps": 30.0,
        "cameras_file": "cameras.npz",
        "frames_file": "frames.npy",
        "synthetic_rig_file": "synthetic_rig.npz",
    }
    (root / "capture.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "capture_dir": str(root),
        "num_frames": n_total,
        "resolution": resolution,
        "neutral_frames": n_neutral,
        "dynamic_frames": n_dynamic,
    }


def load_rig_from_capture_or_gnm(
    capture_dir: Path | None = None,
    *,
    gnm_model: Path | None = None,
    subject_basis: Path | None = None,
    vertex_groups_dir: Path | None = None,
    openxr_npz: Path | None = None,
    device: str | torch.device = "cpu",
) -> GNMRig:
    """Load either an official google/GNM v4 rig or a capture's bundled synthetic rig."""
    from .manifest import discover_gnm_model
    from .rig import GNMRig

    # Auto-resolve fitted subject_basis.npz, fitter_vertex_groups.npz, and openxr68_to_gnm383.npz.
    if capture_dir is not None:
        cap_root = Path(capture_dir).resolve()
        meta_path = cap_root / "capture.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            if subject_basis is None and meta.get("subject_basis_file"):
                cand = cap_root / meta["subject_basis_file"]
                if cand.is_file():
                    subject_basis = cand
            if vertex_groups_dir is None and meta.get("vertex_groups_file"):
                cand = cap_root / meta["vertex_groups_file"]
                if cand.is_file() or cand.is_dir():
                    vertex_groups_dir = cand
            if openxr_npz is None and meta.get("openxr_file"):
                cand = cap_root / meta["openxr_file"]
                if cand.is_file():
                    openxr_npz = cand

    if gnm_model is not None and Path(gnm_model).is_file():
        return GNMRig.from_gnm_npz(
            Path(gnm_model),
            subject_basis_npz=subject_basis,
            vertex_groups_dir=vertex_groups_dir,
            openxr_npz=openxr_npz,
            device=device,
        )
    if capture_dir is not None:
        syn = Path(capture_dir) / "synthetic_rig.npz"
        if syn.is_file():
            d = np.load(syn, allow_pickle=False)
            groups = {k[2:]: d[k] > 0 for k in d.files if k.startswith("g_")}
            return GNMRig(
                V_rest=d["V_rest"],
                F_np=d["F"],
                B_exp=d["B_exp"],
                W_lbs=d["W_lbs"],
                parents=d["parents"].tolist(),
                J_rest=d["J_rest"],
                vertex_groups=groups,
                tri_part_id=d["tri_part"],
                upper_face_mode_count=min(200, int(d["B_exp"].shape[0]) // 2),
                device=device,
            )

    discovered = discover_gnm_model()
    if discovered is not None:
        return GNMRig.from_gnm_npz(
            discovered,
            subject_basis_npz=subject_basis,
            vertex_groups_dir=vertex_groups_dir,
            openxr_npz=openxr_npz,
            device=device,
        )
    raise FileNotFoundError(
        "No google/GNM v4 model (`gnm_head.npz`) or `synthetic_rig.npz` available. "
        "Supply --gnm-model, set GAUSSIAN_HEAD_GNM_MODEL, or run `gaussian-head init-synthetic`."
    )

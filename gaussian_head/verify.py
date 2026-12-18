"""Anti-blindfold full-head verification gate, multi-camera renderer, and amplified diff plates.

Mechanical verification rules:
1. Uncropped multi-camera sweeps (default 0, -30, +30 deg yaw) keeping crown, hairline,
   ears, and neck inside the frame — never substitute tight eye-only crops.
2. Part-label-independent cranial-band motion auditing (`audit_anatomical_band_motion`):
   measures max and p99 3D (mm) & projected 2D (px) displacement across EVERY splat in the
   cranial/hairline zone regardless of `part_id`, explicitly catching moving `PART_SKIN`
   upper-forehead splats even when `PART_HAIR` is rigidly locked.
3. Dental-arch SE(3) rigidity auditing (`audit_arch_rigidity`) under full jaw opening.
4. Amplified rest-vs-peak pixel-difference plates (`amplified_diff_rgb`, default 6x gain)
   rendered directly from native checkpoints into `reports/verify_plates/`.
5. Fail-closed `gaussian-head.verify/1` receipt JSON (`exit 2` on failure).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

from .controls import SemanticController
from .manifest import DEFAULT_VERIFICATION_YAWS, inspect_project, load_manifest, resolve_local
from .model import (
    ExpressionResponse,
    InferenceEngine,
    VolumetricGaussianHead,
    load_checkpoint,
)
from .rig import polar_decompose_3x3

VERIFY_FORMAT = "gaussian-head.verify/1"


def make_pinhole_camera(
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    *,
    distance_mm: float = 950.0,
    focal_px: float = 1850.0,
    width: int = 720,
    height: int = 720,
    target_mm: tuple[float, float, float] = (0.0, 12.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic OpenCV-style pinhole (viewmat 4x4, intrinsics 3x3) in mm."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    target = np.array(target_mm, dtype=np.float64)
    forward = np.array(
        [
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
            -math.cos(yaw) * math.cos(pitch),
        ],
        dtype=np.float64,
    )
    cam_pos = target + forward * distance_mm
    z_cam = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    world_down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_cam = np.cross(world_down, z_cam)
    x_cam = x_cam / max(float(np.linalg.norm(x_cam)), 1e-12)
    y_cam = np.cross(z_cam, x_cam)

    R = np.stack([x_cam, y_cam, z_cam], axis=0)
    t = -R @ cam_pos
    W = np.eye(4, dtype=np.float64)
    W[:3, :3] = R
    W[:3, 3] = t
    K = np.array(
        [
            [focal_px, 0.0, width * 0.5],
            [0.0, focal_px, height * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return W, K


def project_points_px(
    points_mm: np.ndarray, viewmat: np.ndarray, intrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) head-space points to (N, 2) pixel coords and (N,) depths."""
    pts = np.asarray(points_mm, dtype=np.float64)
    cam = pts @ viewmat[:3, :3].T + viewmat[:3, 3]
    z = cam[:, 2]
    uv = (cam @ intrinsics.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    return uv, z


def amplified_diff_rgb(
    rest_rgb: np.ndarray, peak_rgb: np.ndarray, *, gain: float = 6.0
) -> np.ndarray:
    """Compute amplified absolute pixel-difference plate (float [0,1] or uint8) at matching shapes."""
    a = np.asarray(rest_rgb)
    b = np.asarray(peak_rgb)
    if a.shape != b.shape:
        raise ValueError(f"Refusing to compare mismatched frame shapes {a.shape} vs {b.shape}")
    if gain <= 0:
        raise ValueError("gain must be positive")
    af = a.astype(np.float64) / 255.0 if a.dtype == np.uint8 else a.astype(np.float64)
    bf = b.astype(np.float64) / 255.0 if b.dtype == np.uint8 else b.astype(np.float64)
    diff = np.clip(np.abs(bf - af) * float(gain), 0.0, 1.0)
    if a.dtype == np.uint8 and b.dtype == np.uint8:
        return np.round(diff * 255.0).astype(np.uint8)
    return diff


@dataclass(frozen=True)
class BandMotionReport:
    """Part-label-independent displacement audit over the geometric cranial/hairline band."""

    splat_count: int
    part_id_histogram: dict[int, int]
    max_disp_mm: float
    p99_disp_mm: float
    max_disp_px: float
    worst_yaw_deg: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "splat_count": self.splat_count,
            "part_id_histogram": {str(k): v for k, v in self.part_id_histogram.items()},
            "max_disp_mm": round(self.max_disp_mm, 6),
            "p99_disp_mm": round(self.p99_disp_mm, 6),
            "max_disp_px": round(self.max_disp_px, 6),
            "worst_yaw_deg": self.worst_yaw_deg,
            "passed": self.passed,
        }


def _to_np(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def audit_anatomical_band_motion(
    rest_positions: np.ndarray | torch.Tensor,
    posed_positions: np.ndarray | torch.Tensor,
    part_ids: np.ndarray | torch.Tensor,
    *,
    forehead_cutoff_y_mm: float = -36.0,
    cranial_cutoff_z_mm: float = -12.0,
    camera_yaws_deg: tuple[float, ...] = DEFAULT_VERIFICATION_YAWS,
    max_disp_mm_limit: float = 0.10,
    max_disp_px_limit: float = 0.25,
) -> BandMotionReport:
    """Measure ALL splats in the geometric cranial/hairline zone regardless of part_id."""
    p0 = _to_np(rest_positions).astype(np.float64)
    p1 = _to_np(posed_positions).astype(np.float64)
    parts = _to_np(part_ids).astype(np.int64)
    if p0.shape != p1.shape or p0.ndim != 2 or p0.shape[1] != 3:
        raise ValueError("rest_positions and posed_positions must both have shape (N, 3)")
    if len(parts) != len(p0):
        raise ValueError("part_ids length must match positions length")

    band = (p0[:, 1] <= forehead_cutoff_y_mm) | (p0[:, 2] >= -cranial_cutoff_z_mm)
    idx = np.flatnonzero(band)
    if len(idx) == 0:
        raise ValueError(
            "Anatomical cranial band selected zero splats; check head coordinate convention"
        )

    disp_mm = np.linalg.norm(p1[idx] - p0[idx], axis=-1)
    max_mm = float(disp_mm.max())
    p99_mm = float(np.percentile(disp_mm, 99.0))

    max_px = 0.0
    worst_yaw = float(camera_yaws_deg[0])
    for yaw in camera_yaws_deg:
        W, K = make_pinhole_camera(yaw_deg=float(yaw))
        uv0, z0 = project_points_px(p0[idx], W, K)
        uv1, z1 = project_points_px(p1[idx], W, K)
        visible = (z0 > 1.0) & (z1 > 1.0)
        if np.any(visible):
            px = float(np.linalg.norm(uv1[visible] - uv0[visible], axis=-1).max())
            if px >= max_px:
                max_px = px
                worst_yaw = float(yaw)

    unique_parts, counts = np.unique(parts[idx], return_counts=True)
    hist = {int(k): int(v) for k, v in zip(unique_parts, counts)}
    passed = (max_mm <= max_disp_mm_limit) and (max_px <= max_disp_px_limit)
    return BandMotionReport(
        splat_count=int(len(idx)),
        part_id_histogram=hist,
        max_disp_mm=max_mm,
        p99_disp_mm=p99_mm,
        max_disp_px=max_px,
        worst_yaw_deg=worst_yaw,
        passed=passed,
    )


def audit_arch_rigidity(
    V_rest: np.ndarray | torch.Tensor,
    V_posed: np.ndarray | torch.Tensor,
    arch_indices: np.ndarray | torch.Tensor,
    *,
    max_residual_mm: float = 0.05,
) -> dict[str, Any]:
    """Measure maximum non-rigid residual (mm) after exact proper-rotation SE(3) alignment."""
    idx = _to_np(arch_indices).astype(np.int64)
    if len(idx) < 3:
        return {"vertex_count": int(len(idx)), "max_nonrigid_mm": 0.0, "passed": True}
    p0 = torch.as_tensor(_to_np(V_rest)[idx], dtype=torch.float64)
    p1 = torch.as_tensor(_to_np(V_posed)[idx], dtype=torch.float64)
    c0 = p0.mean(dim=0)
    c1 = p1.mean(dim=0)
    rel0 = p0 - c0
    rel1 = p1 - c1
    R, _ = polar_decompose_3x3((rel1.T @ rel0).unsqueeze(0))
    fitted = rel0 @ R[0].T + c1
    err = (p1 - fitted).norm(dim=-1)
    max_err = float(err.max().item())
    return {
        "vertex_count": int(len(idx)),
        "max_nonrigid_mm": round(max_err, 6),
        "mean_nonrigid_mm": round(float(err.mean().item()), 6),
        "passed": max_err <= max_residual_mm,
    }


@torch.no_grad()
def audit_model_invariants(
    head: VolumetricGaussianHead,
    blink_expr: torch.Tensor | np.ndarray,
    jaw_expr: torch.Tensor | np.ndarray,
    *,
    brow_expr: torch.Tensor | np.ndarray | None = None,
    response: ExpressionResponse | None = None,
    camera_yaws_deg: tuple[float, ...] = DEFAULT_VERIFICATION_YAWS,
    max_cranial_blink_mm: float = 0.10,
    max_cranial_blink_px: float = 0.25,
    max_dental_nonrigid_mm: float = 0.05,
) -> dict[str, Any]:
    """Run full anti-blindfold geometric audits on a loaded PyTorch VolumetricGaussianHead.

    Checks:
    1. Pure blink from neutral over all splats in the geometric cranial/hairline band.
    2. Raised-brow + blink decoupling (verifies blinking on top of a held brow lift does
       not leak motion into the geometric hairline band).
    3. Upper & lower dental-arch SE(3) rigidity under jaw opening.
    """
    dev = head.x.device
    zero = torch.zeros(head.rig.expr_dim, dtype=torch.float32, device=dev)
    g0 = torch.zeros(2, dtype=torch.float32, device=dev)
    W0, _ = make_pinhole_camera(0.0, 0.0)
    W0_t = torch.as_tensor(W0, dtype=torch.float32, device=dev)
    e_blink = torch.as_tensor(blink_expr, dtype=torch.float32, device=dev)
    e_jaw = torch.as_tensor(jaw_expr, dtype=torch.float32, device=dev)
    if brow_expr is not None:
        e_brow = torch.as_tensor(brow_expr, dtype=torch.float32, device=dev)
    else:
        e_brow = torch.zeros(head.rig.expr_dim, dtype=torch.float32, device=dev)
        if head.rig.expr_dim > 1:
            e_brow[1] = 0.9

    def _eval(e_vec: torch.Tensor) -> Any:
        if response is not None:
            return response.forward_field(e_vec, g0, W0_t)[0]
        return head.forward_field(e_vec, g0, W0_t)

    rest = _eval(zero)
    blink = _eval(e_blink)
    jaw = _eval(e_jaw)
    brow = _eval(e_brow)
    brow_blink = _eval(e_brow + e_blink)

    cranial = audit_anatomical_band_motion(
        rest.positions,
        blink.positions,
        head.part_id,
        forehead_cutoff_y_mm=head.rig.forehead_cutoff_y_mm,
        cranial_cutoff_z_mm=head.rig.cranial_cutoff_z_mm,
        camera_yaws_deg=camera_yaws_deg,
        max_disp_mm_limit=max_cranial_blink_mm,
        max_disp_px_limit=max_cranial_blink_px,
    )
    raised_brow_blink = audit_anatomical_band_motion(
        brow.positions,
        brow_blink.positions,
        head.part_id,
        forehead_cutoff_y_mm=head.rig.forehead_cutoff_y_mm,
        cranial_cutoff_z_mm=head.rig.cranial_cutoff_z_mm,
        camera_yaws_deg=camera_yaws_deg,
        max_disp_mm_limit=max_cranial_blink_mm,
        max_disp_px_limit=max_cranial_blink_px,
    )
    upper_teeth = audit_arch_rigidity(
        rest.vertices, jaw.vertices, head.rig.upper_teeth_idx, max_residual_mm=max_dental_nonrigid_mm
    )
    lower_teeth = audit_arch_rigidity(
        rest.vertices, jaw.vertices, head.rig.lower_teeth_idx, max_residual_mm=max_dental_nonrigid_mm
    )
    return {
        "format": VERIFY_FORMAT,
        "camera_yaws_deg": list(camera_yaws_deg),
        "cranial_blink_band": cranial.to_dict(),
        "raised_brow_blink_band": raised_brow_blink.to_dict(),
        "upper_teeth_rigidity": upper_teeth,
        "lower_teeth_rigidity": lower_teeth,
        "passed": bool(
            cranial.passed
            and raised_brow_blink.passed
            and upper_teeth["passed"]
            and lower_teeth["passed"]
        ),
    }


def render_verification_plates(
    head: VolumetricGaussianHead,
    out_dir: Path,
    *,
    response: ExpressionResponse | None = None,
    controller: SemanticController | None = None,
    camera_yaws_deg: tuple[float, ...] = DEFAULT_VERIFICATION_YAWS,
    resolution: int = 256,
    diff_gain: float = 6.0,
) -> list[str]:
    """Render uncropped multi-yaw rest/blink/jaw strips with 6x amplified difference panels."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = InferenceEngine(head, response, use_cuda_graph=False)
    E = head.rig.expr_dim
    zero = np.zeros(E, dtype=np.float32)
    g0 = np.zeros(2, dtype=np.float32)

    if controller is not None:
        e_blink, _ = controller.evaluate({"blink": 1.0})
        e_jaw, _ = controller.evaluate({"jaw": 0.9})
    else:
        e_blink = np.zeros(E, dtype=np.float32)
        e_blink[0] = 1.0
        e_jaw = np.zeros(E, dtype=np.float32)
        e_jaw[min(3, E - 1)] = 1.0

    # Auto-frame full head uncropped based on rest bounding sphere.
    V0 = head.rig.V_rest_np
    center = tuple(float(v) for v in V0.mean(axis=0))
    span = float(max(np.ptp(V0[:, 0]), np.ptp(V0[:, 1]), 60.0))
    dist_mm = max(240.0, span * 3.8)
    focal_px = float(resolution * 2.2)

    saved: list[str] = []
    for label, expr_vec in (("blink", e_blink), ("jaw", e_jaw)):
        cols = []
        for yaw in camera_yaws_deg:
            W, K = make_pinhole_camera(
                yaw_deg=float(yaw),
                pitch_deg=0.0,
                distance_mm=dist_mm,
                focal_px=focal_px,
                width=resolution,
                height=resolution,
                target_mm=center,
            )
            im_rest = engine.render(zero, g0, W, K, width=resolution, height=resolution)
            im_peak = engine.render(expr_vec, g0, W, K, width=resolution, height=resolution)
            im_diff = amplified_diff_rgb(im_rest, im_peak, gain=diff_gain)
            cols.append(np.vstack([im_rest, im_peak, im_diff]))
        plate = np.hstack(cols)
        plate_path = out_dir / f"verify_{label}_uncropped_{int(diff_gain)}x.png"
        Image.fromarray(plate, mode="RGB").save(plate_path)
        saved.append(str(plate_path))
    return saved


def verify_project(
    project_or_manifest: Path,
    *,
    checkpoint: str | None = None,
    out_dir: Path | None = None,
    render: bool = False,
    resolution: int = 256,
    device: str = "auto",
) -> dict[str, Any]:
    """Fail-closed project verification inspecting manifest, checkpoints, and optional live model."""
    root, mpath, data = load_manifest(project_or_manifest)
    inspection = inspect_project(mpath)
    verify_cfg = data.get("verify", {})
    yaws = tuple(float(y) for y in verify_cfg.get("camera_yaws_deg", DEFAULT_VERIFICATION_YAWS))

    selected = checkpoint or data.get("default_checkpoint")
    ckpt_ok = True
    selected_info: dict[str, Any] | None = None
    selected_path: Path | None = None
    if selected is not None:
        if selected not in inspection["checkpoints"]:
            raise ValueError(f"Requested checkpoint {selected!r} is not declared in {mpath}")
        selected_info = inspection["checkpoints"][selected]
        ckpt_ok = bool(selected_info.get("exists"))
        selected_path = resolve_local(root, selected_info["path"])
    elif inspection["checkpoints"]:
        ckpt_ok = all(item.get("exists") for item in inspection["checkpoints"].values())

    uncropped_policy = bool(verify_cfg.get("uncropped_full_head", True))
    all_splat_policy = bool(verify_cfg.get("all_splat_anatomical_band", True))
    has_oblique = any(abs(y) >= 20.0 for y in yaws) and any(abs(y) < 1.0 for y in yaws)

    checks: dict[str, bool] = {
        "manifest_valid": True,
        "declared_files_present": bool(inspection["all_declared_files_present"]),
        "checkpoint_present": ckpt_ok,
        "uncropped_full_head_policy": uncropped_policy,
        "all_splat_anatomical_band_policy": all_splat_policy,
        "multi_camera_front_and_oblique": has_oblique,
    }

    target_dir = resolve_local(root, "reports") if out_dir is None else Path(out_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    geometric_audit: dict[str, Any] | None = None
    plates: list[str] = []
    if (
        data.get("mode", "native") == "native"
        and selected_path is not None
        and selected_path.is_file()
    ):
        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        head, response, _ = load_checkpoint(selected_path, device=dev)
        ctrl = None
        if data.get("controls"):
            cpath = resolve_local(root, data["controls"])
            if cpath.is_file():
                ctrl = SemanticController.from_npz(cpath, expr_dim=head.rig.expr_dim)
        if ctrl is not None:
            e_blink, _ = ctrl.evaluate({"blink": 1.0})
            e_jaw, _ = ctrl.evaluate({"jaw": 0.9})
            e_brow, _ = ctrl.evaluate({"brow": 0.9})
        else:
            e_blink = np.zeros(head.rig.expr_dim, dtype=np.float32)
            e_blink[0] = 1.0
            e_jaw = np.zeros(head.rig.expr_dim, dtype=np.float32)
            e_jaw[min(3, head.rig.expr_dim - 1)] = 1.0
            e_brow = np.zeros(head.rig.expr_dim, dtype=np.float32)
            if head.rig.expr_dim > 1:
                e_brow[1] = 0.9

        geometric_audit = audit_model_invariants(
            head,
            e_blink,
            e_jaw,
            brow_expr=e_brow,
            response=response,
            camera_yaws_deg=yaws,
            max_cranial_blink_mm=float(verify_cfg.get("max_cranial_blink_mm", 0.10)),
            max_cranial_blink_px=float(verify_cfg.get("max_cranial_blink_px", 0.25)),
            max_dental_nonrigid_mm=float(verify_cfg.get("max_dental_nonrigid_mm", 0.05)),
        )
        checks["cranial_blink_band_gate"] = bool(geometric_audit["cranial_blink_band"]["passed"])
        checks["raised_brow_blink_band_gate"] = bool(
            geometric_audit["raised_brow_blink_band"]["passed"]
        )
        checks["dental_rigidity_gate"] = bool(
            geometric_audit["upper_teeth_rigidity"]["passed"]
            and geometric_audit["lower_teeth_rigidity"]["passed"]
        )
        if render:
            plates = render_verification_plates(
                head,
                target_dir / "verify_plates",
                response=response,
                controller=ctrl,
                camera_yaws_deg=yaws,
                resolution=resolution,
                diff_gain=float(verify_cfg.get("diff_gain", 6.0)),
            )

    passed = all(checks.values())
    receipt: dict[str, Any] = {
        "format": VERIFY_FORMAT,
        "project": data["name"],
        "mode": data.get("mode", "native"),
        "manifest": str(mpath),
        "selected_checkpoint": selected,
        "selected_checkpoint_info": selected_info,
        "camera_yaws_deg": list(yaws),
        "checks": checks,
        "geometric_audit": geometric_audit,
        "plates": plates,
        "passed": passed,
    }
    receipt_path = target_dir / "verify_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    receipt["receipt_path"] = str(receipt_path)
    return receipt

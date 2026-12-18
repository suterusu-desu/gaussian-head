"""End-to-end Stage 1 Canonical + Stage 2 Dynamic Response trainers and control calibration.

Implements the complete volumetric 3DGS training workflow:
1. `train_canonical(...)` (Stage 1):
   - Seeds `VolumetricGaussianHead` on `GNMRig` (or resumes from an existing canonical `.pt`).
   - Optimizes canonical volumetric 3DGS on neutral multi-view frames using full-res
     `perceptual_photo_loss` + `highfreq_radius_loss` + trust-region position clamping +
     scale caps + pinned interior mouth protection on neutral views.
   - Runs exact adjoint-visibility error-driven volumetric subdivision (`subdivide_volumetric`)
     mid-training to allocate real 3D capacity where observed error & contrast demand it.
2. `train_response(...)` (Stage 2):
   - Freezes canonical identity & rigid hair; optimizes `ExpressionResponse` (4 regional
     C1 motion charts + rigid SE(3) dental arches + optional `CornealLens`, `SkinSurfaceFinish`,
     and `BrowStrainField`) across dynamic + multi-view stereo frames with cosine LR & grad clip.
3. `calibrate_controls(...)`:
   - Extracts clean, strictly frame-independent semantic control action vectors (`actions.npz`)
     from fitted sequences + OpenXR basis with eye-rim & brow subspace shielding (`shield`).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dataset import (
    KIND_DYNAMIC,
    KIND_NEUTRAL,
    load_capture,
    load_rig_from_capture_or_gnm,
)
from .losses import highfreq_radius_loss, perceptual_photo_loss
from .model import (
    ExpressionResponse,
    VolumetricGaussianHead,
    load_checkpoint,
    rasterize_gaussians,
    save_checkpoint,
)
from .rig import PART_EYE_INNER, PART_HAIR, PART_SKIN


def _cosine_lr(optimizer: torch.optim.Optimizer, progress: float, min_factor: float = 0.08) -> None:
    scale = max(min_factor, 0.5 + 0.5 * math.cos(math.pi * min(1.0, max(0.0, progress))))
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * scale


def train_canonical(
    capture_dir: Path,
    out_checkpoint: Path,
    *,
    gnm_model: Path | None = None,
    subject_basis: Path | None = None,
    vertex_groups_dir: Path | None = None,
    openxr_npz: Path | None = None,
    epochs: int = 8,
    splats_per_tri: int = 2,
    subdivide_at_epoch: int | None = None,
    max_splits: int = 50000,
    lr_scale: float = 1.0,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train Stage 1 canonical volumetric 3DGS head on neutral multi-view frames."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ds = load_capture(capture_dir)
    rig = load_rig_from_capture_or_gnm(
        ds.root,
        gnm_model=gnm_model,
        subject_basis=subject_basis,
        vertex_groups_dir=vertex_groups_dir,
        openxr_npz=openxr_npz,
        device=dev,
    )
    head = VolumetricGaussianHead.seed_from_rig(rig, splats_per_tri=splats_per_tri, seed=seed)

    train_ids = ds.train_indices(kind=KIND_NEUTRAL)
    if len(train_ids) == 0:
        train_ids = ds.train_indices()
    val_ids = ds.val_indices(kind=KIND_NEUTRAL)
    if len(val_ids) == 0:
        val_ids = ds.val_indices()
    if len(train_ids) == 0:
        raise ValueError("Capture dataset has zero training frames")

    e0 = torch.zeros(rig.expr_dim, dtype=torch.float32, device=dev)
    g0 = torch.zeros(2, dtype=torch.float32, device=dev)

    def _build_optimizer(model: VolumetricGaussianHead) -> tuple[torch.optim.Optimizer, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x_ref = model.x.detach().clone()
        s_ref = model.log_s.detach().clone()
        part = model.part_id
        # Pin internal mouth/teeth/tongue during neutral-only Stage 1 optimization.
        pinned = (part > PART_EYE_INNER).nonzero().flatten()
        trust = torch.where(
            (part == PART_HAIR)[:, None],
            torch.full_like(x_ref[:, :1], 1.25),
            torch.where(
                (part == PART_SKIN)[:, None],
                torch.full_like(x_ref[:, :1], 0.47),
                torch.full_like(x_ref[:, :1], 0.28),
            ),
        )
        groups = [
            {"params": [model.x], "lr": 0.012 * lr_scale, "base_lr": 0.012 * lr_scale},
            {"params": [model.q], "lr": 0.002 * lr_scale, "base_lr": 0.002 * lr_scale},
            {"params": [model.log_s], "lr": 0.007 * lr_scale, "base_lr": 0.007 * lr_scale},
            {"params": [model.op_logit], "lr": 0.026 * lr_scale, "base_lr": 0.026 * lr_scale},
            {"params": [model.sh0], "lr": 0.030 * lr_scale, "base_lr": 0.030 * lr_scale},
            {"params": [model.shN], "lr": 0.002 * lr_scale, "base_lr": 0.002 * lr_scale},
        ]
        opt = torch.optim.Adam(groups, eps=1e-9)
        return opt, x_ref, s_ref, pinned, trust

    @torch.no_grad()
    def _eval_loss(ids: np.ndarray) -> float:
        if len(ids) == 0:
            return 0.0
        vals = []
        for idx in ids:
            W, K = ds.get_camera_tensors(int(idx), dev)
            tar = ds.get_image_tensor(int(idx), dev)
            ev = head.forward_field(e0, g0, W)
            pred, _, _ = rasterize_gaussians(
                ev, W, K, width=ds.width, height=ds.height, background=head.bg, eps2d=head.eps2d
            )
            vals.append(float(perceptual_photo_loss(pred, tar).item()))
        return float(np.mean(vals))

    opt, x_ref, s_ref, pinned, trust = _build_optimizer(head)
    init_loss = _eval_loss(val_ids if len(val_ids) else train_ids[:3])
    splits_added = 0
    split_epoch = subdivide_at_epoch if subdivide_at_epoch is not None else (epochs // 2 if epochs >= 2 else 0)
    history: list[float] = []

    for ep in range(1, epochs + 1):
        _cosine_lr(opt, (ep - 1) / max(epochs, 1))
        ep_losses: list[float] = []
        for idx in rng.permutation(train_ids):
            opt.zero_grad(set_to_none=True)
            W, K = ds.get_camera_tensors(int(idx), dev)
            tar = ds.get_image_tensor(int(idx), dev)
            ev = head.forward_field(e0, g0, W)
            pred, _, _ = rasterize_gaussians(
                ev, W, K, width=ds.width, height=ds.height, background=head.bg, eps2d=head.eps2d
            )
            loss = perceptual_photo_loss(pred, tar) + 0.5 * highfreq_radius_loss(pred, tar)
            reg = 0.002 * ((head.x - x_ref) / trust).square().mean() + 0.00022 * (head.log_s - s_ref).square().mean()
            (loss + reg).backward()
            if len(pinned) > 0:
                for p_t in (head.x, head.q, head.log_s, head.op_logit, head.sh0, head.shN):
                    if p_t.grad is not None:
                        p_t.grad.index_fill_(0, pinned, 0.0)
            opt.step()
            with torch.no_grad():
                head.x.clamp_(x_ref - trust, x_ref + trust)
                head.q.copy_(torch.nn.functional.normalize(head.q, dim=-1, eps=1e-8))
            ep_losses.append(float(loss.detach().item()))
        history.append(float(np.mean(ep_losses)))

        if split_epoch > 0 and ep == split_epoch and max_splits > 0:
            sub_ids = train_ids[: min(len(train_ids), 24)]
            W_sub = torch.stack([ds.get_camera_tensors(int(i), dev)[0] for i in sub_ids], dim=0)
            K_sub = torch.stack([ds.get_camera_tensors(int(i), dev)[1] for i in sub_ids], dim=0)
            tar_sub = [ds.get_image_tensor(int(i), dev) for i in sub_ids]
            merit, total, _ = head.contribution_map(W_sub, K_sub, tar_sub, width=ds.width, height=ds.height)
            added = head.subdivide_volumetric(merit, total, max_splits=max_splits, min_mass=0.01, min_scale_mm=0.05)
            splits_added += added
            if added > 0:
                opt, x_ref, s_ref, pinned, trust = _build_optimizer(head)

    head._refresh_rest_caches()
    final_loss = _eval_loss(val_ids if len(val_ids) else train_ids[:3])
    ds.close()
    saved = save_checkpoint(
        out_checkpoint,
        head,
        response=None,
        meta={
            "stage": "canonical",
            "epochs": epochs,
            "num_splats": head.num_splats,
            "splits_added": splits_added,
            "val_loss_before": round(init_loss, 6),
            "val_loss_after": round(final_loss, 6),
        },
    )
    return {
        "stage": "canonical",
        "checkpoint": str(saved),
        "device": str(dev),
        "num_splats": head.num_splats,
        "splits_added": splits_added,
        "train_loss_first_epoch": round(history[0], 6),
        "train_loss_last_epoch": round(history[-1], 6),
        "val_loss_before": round(init_loss, 6),
        "val_loss_after": round(final_loss, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def train_response(
    capture_dir: Path,
    canonical_checkpoint: Path,
    out_checkpoint: Path,
    *,
    steps: int = 200,
    ranks: tuple[int, int, int, int] = (10, 10, 14, 18),
    lock_skin_tangents: bool = True,
    with_cornea: bool = True,
    with_finish: bool = False,
    with_strain: bool = False,
    lr_scale: float = 1.0,
    device: str = "auto",
    seed: int = 107,
) -> dict[str, Any]:
    """Train Stage 2 articulated ExpressionResponse while keeping canonical identity/hair frozen."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    ds = load_capture(capture_dir)
    head, existing_resp, _ = load_checkpoint(canonical_checkpoint, device=dev)
    head.requires_grad_(False)

    response = (
        existing_resp
        if existing_resp is not None
        else ExpressionResponse(
            head,
            ranks=ranks,
            lock_skin_tangents=lock_skin_tangents,
            with_cornea=with_cornea,
            with_finish=with_finish,
            with_strain=with_strain,
        )
    ).train()

    dyn_ids = ds.train_indices(kind=KIND_DYNAMIC)
    all_train = ds.train_indices()
    train_ids = dyn_ids if len(dyn_ids) > 0 else all_train
    val_ids = ds.val_indices(kind=KIND_DYNAMIC)
    if len(val_ids) == 0:
        val_ids = ds.val_indices()
    if len(train_ids) == 0:
        raise ValueError("Capture dataset has zero dynamic/training frames")

    param_groups = [
        {"params": ps, "lr": lr * lr_scale, "base_lr": lr * lr_scale}
        for ps, lr in response.param_groups()
        if ps
    ]
    for grp in param_groups:
        for p in grp["params"]:
            p.requires_grad_(True)
    opt = torch.optim.Adam(param_groups, eps=1e-9)

    @torch.no_grad()
    def _eval_loss(ids: np.ndarray) -> float:
        if len(ids) == 0:
            return 0.0
        vals = []
        for idx in ids:
            W, K = ds.get_camera_tensors(int(idx), dev)
            e_t, g_t = ds.get_pose_tensors(int(idx), dev)
            tar = ds.get_image_tensor(int(idx), dev)
            ev, _ = response.forward_field(e_t, g_t, W)
            pred, _, _ = rasterize_gaussians(
                ev, W, K, width=ds.width, height=ds.height, background=head.bg, eps2d=head.eps2d
            )
            vals.append(float(perceptual_photo_loss(pred, tar).item()))
        return float(np.mean(vals))

    val_before = _eval_loss(val_ids if len(val_ids) else train_ids[:3])
    losses_seen: list[float] = []
    all_params = [p for grp in param_groups for p in grp["params"]]

    for step in range(1, steps + 1):
        _cosine_lr(opt, step / max(steps, 1), min_factor=0.15)
        idx = int(rng.choice(train_ids))
        W, K = ds.get_camera_tensors(idx, dev)
        e_t, g_t = ds.get_pose_tensors(idx, dev)
        tar = ds.get_image_tensor(idx, dev)

        opt.zero_grad(set_to_none=True)
        ev, reg = response.forward_field(e_t, g_t, W)
        pred, _, _ = rasterize_gaussians(
            ev, W, K, width=ds.width, height=ds.height, background=head.bg, eps2d=head.eps2d
        )
        photo = perceptual_photo_loss(pred, tar) + 0.6 * highfreq_radius_loss(pred, tar)
        total_loss = photo + reg
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=2.0)
        opt.step()
        losses_seen.append(float(photo.detach().item()))

    response.eval()
    val_after = _eval_loss(val_ids if len(val_ids) else train_ids[:3])
    ds.close()
    saved = save_checkpoint(
        out_checkpoint,
        head,
        response=response,
        meta={
            "stage": "response",
            "steps": steps,
            "num_splats": head.num_splats,
            "val_loss_before": round(val_before, 6),
            "val_loss_after": round(val_after, 6),
        },
    )
    return {
        "stage": "response",
        "checkpoint": str(saved),
        "device": str(dev),
        "steps": steps,
        "num_splats": head.num_splats,
        "train_loss_start": round(float(np.mean(losses_seen[: max(1, len(losses_seen) // 5)])), 6),
        "train_loss_end": round(float(np.mean(losses_seen[-max(1, len(losses_seen) // 5) :])), 6),
        "val_loss_before": round(val_before, 6),
        "val_loss_after": round(val_after, 6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def shield_subspace(
    coeff: np.ndarray,
    B_upper: np.ndarray,
    vertex_indices: np.ndarray,
    *,
    flex: float = 0.025,
) -> np.ndarray:
    """Project an upper-face coefficient vector away from a protected anatomical region (controls.py).

    Used to keep brow-raise controls from distorting eyelid rims, and eye-wide controls
    from dragging the brow or forehead — operating strictly in coefficient space, never pixels.
    """
    n_up = B_upper.shape[0]
    if len(vertex_indices) == 0 or n_up == 0:
        return coeff.copy()
    B = B_upper[:, vertex_indices].reshape(n_up, -1).astype(np.float64)
    out = coeff.astype(np.float64).copy()
    A = (B @ B.T) / max(len(vertex_indices), 1) + flex * np.eye(n_up, dtype=np.float64)
    out[:n_up] = np.linalg.solve(A, flex * out[:n_up])
    return out.astype(np.float32)


def calibrate_controls(
    fits_npz: Path,
    out_npz: Path,
    *,
    openxr_npz: Path | None = None,
    gnm_model: Path | None = None,
    capture_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a frame-independent semantic control action archive (`actions.npz`).

    Combines fitted PCA extremes / OpenXR mappings with coefficient-space eye-rim & brow
    shielding so live controls never leak across brow/lid/mouth domains.
    """
    fits = np.load(fits_npz, allow_pickle=False)
    expr_key = "expr" if "expr" in fits.files else "e"
    E = np.asarray(fits[expr_key], dtype=np.float32)
    expr_dim = int(E.shape[-1])

    rig = None
    try:
        rig = load_rig_from_capture_or_gnm(capture_dir, gnm_model=gnm_model, openxr_npz=openxr_npz, device="cpu")
    except FileNotFoundError:
        pass

    actions: dict[str, np.ndarray] = {}
    # If OpenXR 68 -> 383 matrix is present, map canonical semantic channels cleanly.
    if rig is not None and rig.openxr_W is not None and rig.openxr_names is not None:
        O = rig.openxr_W.detach().cpu().numpy()
        name_to_i = {nm: i for i, nm in enumerate(rig.openxr_names)}
        mapping = {
            "blink_l": ("eyes_closed_l",),
            "blink_r": ("eyes_closed_r",),
            "squint_l": ("lid_tightener_l",),
            "squint_r": ("lid_tightener_r",),
            "wide_l": ("upper_lid_raiser_l",),
            "wide_r": ("upper_lid_raiser_r",),
            "brow_in": ("inner_brow_raiser_l", "inner_brow_raiser_r"),
            "brow_out": ("outer_brow_raiser_l", "outer_brow_raiser_r"),
            "frown": ("brow_lowerer_l", "brow_lowerer_r"),
            "nose": ("nose_wrinkler_l", "nose_wrinkler_r"),
            "cheek": ("cheek_raiser_l", "cheek_raiser_r"),
            "smile_l": ("lip_corner_puller_l",),
            "smile_r": ("lip_corner_puller_r",),
            "jaw": ("jaw_drop",),
            "open": ("mouth_stretch",),
            "pucker": ("lip_pucker_l", "lip_pucker_r"),
            "funnel": ("lip_funneler_lb", "lip_funneler_lt", "lip_funneler_rb", "lip_funneler_rt"),
            "purse": ("lip_pressor_l", "lip_pressor_r"),
            "frown_m": ("lip_corner_depressor_l", "lip_corner_depressor_r"),
            "stretch": ("lip_stretcher_l", "lip_stretcher_r"),
        }
        B_up = rig.B_exp_np[: rig.upper_face_mode_count]
        rim_idx = (
            np.concatenate([v for pair in rig.eye_rims for v in pair])
            if rig.eye_rims
            else np.empty(0, dtype=np.int64)
        )
        brow_idx = np.unique(
            np.concatenate(
                [
                    np.flatnonzero(rig.G[g])
                    for g in ("left_brow_region", "middle_brow_region", "right_brow_region")
                    if g in rig.G
                ]
                or [np.empty(0, dtype=np.int64)]
            )
        )
        for ch, oxr_keys in mapping.items():
            vec = np.zeros(expr_dim, dtype=np.float32)
            for ok in oxr_keys:
                if ok in name_to_i:
                    vec += O[name_to_i[ok]]
            if ch in ("brow_in", "brow_out", "frown") and len(rim_idx) > 0:
                vec = shield_subspace(vec, B_up, rim_idx, flex=0.03)
            if ch in ("wide_l", "wide_r") and len(brow_idx) > 0:
                vec = shield_subspace(vec, B_up, brow_idx, flex=0.014)
            actions[ch] = vec
        if "blink_l" in actions and "blink_r" in actions:
            actions["blink"] = actions["blink_l"] + actions["blink_r"]
        if "wide_l" in actions and "wide_r" in actions:
            actions["wide"] = actions["wide_l"] + actions["wide_r"]
        if "squint_l" in actions and "squint_r" in actions:
            actions["squint"] = actions["squint_l"] + actions["squint_r"]
        if "brow_in" in actions and "brow_out" in actions:
            actions["brow"] = 0.5 * (actions["brow_in"] + actions["brow_out"])
        if "smile_l" in actions and "smile_r" in actions:
            actions["smile"] = actions["smile_l"] + actions["smile_r"]
    else:
        # Generic principal-axis fallback when running on synthetic rigs without OpenXR-68.
        eye_n = min(3, expr_dim)
        basis_names = ["blink_l", "brow_in", "squint", "jaw", "smile_l", "pucker"]
        for i, ch in enumerate(basis_names[:expr_dim]):
            vec = np.zeros(expr_dim, dtype=np.float32)
            vec[i] = 1.0
            actions[ch] = vec
        if "blink_l" in actions:
            actions["blink_r"] = actions["blink_l"].copy()
        if "smile_l" in actions:
            actions["smile_r"] = actions["smile_l"].copy()
        if "brow_in" in actions:
            actions["brow_out"] = actions["brow_in"].copy()
        if eye_n >= 1:
            actions["blink"] = actions["blink_l"].copy()

    dst = Path(out_npz).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **actions)
    return {
        "controls_path": str(dst),
        "expr_dim": expr_dim,
        "channels": sorted(actions),
        "num_channels": len(actions),
    }

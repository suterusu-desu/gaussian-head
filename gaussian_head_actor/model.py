"""Differentiable PyTorch Volumetric 3DGS Head, Expression Response, Optics, and Rasterizer.

Unified volumetric 3DGS head architecture:
1. `VolumetricGaussianHead(nn.Module)`:
   - Full 3D volumetric Gaussians (nonzero 3rd axis, never flat 2D surfels) bound to `GNMRig`
     triangles with degree-3 Spherical Harmonics, full 3x3 covariance transport
     `L = (J_b @ R) * s`, strict rigid head-bone `PART_HAIR` lock, and continuous cranial gate.
   - Adjoint-visibility error-driven volumetric subdivision (`contribution_map`,
     `subdivide_volumetric`) matching first moment, axial variance, and child optical depth.
2. `ExpressionResponse(nn.Module)`:
   - 4-Region exact-zero-at-neutral C1 expression charts (left orbit, right orbit, midface,
     oral complex) with 2-pass graph-smoothed vertex offsets + material-frame Gaussian residuals
     and pore-locked zero skin tangent option.
   - Rigid SE(3) dental-arch articulation + inner oral/tongue epithelial residual.
   - Optional `CornealLens`, `SkinSurfaceFinish` (strain/compression + bounded view-angle
     residual), and `BrowStrainField` (5x7 smooth Gaussian spline with analytical Jacobian).
3. `rasterize_gaussians`:
   - Uses `gsplat.rendering.rasterization` on CUDA (`covars=cov` full 3D covariance path).
   - Provides a clean differentiable pure-PyTorch CPU splat rasterizer fallback for unit tests
     and CPU-only verification.
4. `InferenceEngine`:
   - Captures a reusable CUDA Graph when on CUDA and verifies bit-exact / tight eager parity.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import luminance_highpass
from .optics import CornealLens
from .rig import (
    GNMRig,
    MAX_WORLD_SCALE_MM,
    PART_CORNEA,
    PART_EYE_INNER,
    PART_HAIR,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_MOUTH_SOCK,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    PART_TONGUE,
    blend_polar_frames,
    cranial_support_weight,
    polar_decompose_3x3,
    quat_to_rotmat,
    rodrigues,
    rotmat_to_quat,
    smoothstep,
    surface_polar_factors,
)

SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def _mv(A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def eval_sh_degree3(sh0: torch.Tensor, shN: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate degree-3 Spherical Harmonics: sh0 (N, 3), shN (N, 15, 3), dirs (N, 3) -> (N, 3)."""
    x, y, z = dirs.unbind(-1)
    result = SH_C0 * sh0
    if shN.shape[1] >= 3:
        result = result + SH_C1 * (
            -y[:, None] * shN[:, 0] + z[:, None] * shN[:, 1] - x[:, None] * shN[:, 2]
        )
    if shN.shape[1] >= 8:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        result = (
            result
            + SH_C2[0] * xy[:, None] * shN[:, 3]
            + SH_C2[1] * yz[:, None] * shN[:, 4]
            + SH_C2[2] * (2.0 * zz - xx - yy)[:, None] * shN[:, 5]
            + SH_C2[3] * xz[:, None] * shN[:, 6]
            + SH_C2[4] * (xx - yy)[:, None] * shN[:, 7]
        )
    if shN.shape[1] >= 15:
        xx, yy, zz = x * x, y * y, z * z
        result = (
            result
            + SH_C3[0] * (y * (3.0 * xx - yy))[:, None] * shN[:, 8]
            + SH_C3[1] * (x * y * z)[:, None] * shN[:, 9]
            + SH_C3[2] * (y * (4.0 * zz - xx - yy))[:, None] * shN[:, 10]
            + SH_C3[3] * (z * (2.0 * zz - 3.0 * xx - 3.0 * yy))[:, None] * shN[:, 11]
            + SH_C3[4] * (x * (4.0 * zz - xx - yy))[:, None] * shN[:, 12]
            + SH_C3[5] * (z * (xx - yy))[:, None] * shN[:, 13]
            + SH_C3[6] * (x * (xx - 3.0 * yy))[:, None] * shN[:, 14]
        )
    return result.clamp(0.0, 2.0)


@dataclass
class EvaluatedField:
    """Deformed 3D volumetric Gaussian field ready for rasterization or auditing."""

    positions: torch.Tensor      # (N, 3) mm
    covariances: torch.Tensor    # (N, 3, 3) mm^2
    opacities: torch.Tensor      # (N,) in [0, 1]
    colors: torch.Tensor         # (N, 3) linear/sRGB
    view_rotations: torch.Tensor # (N, 3, 3) SO(3) material rotation
    support_L: torch.Tensor      # (N, 3, 3) deformed covariance factor L (cov = L L^T)
    vertices: torch.Tensor       # (V, 3) deformed rig vertices in mm
    minor_stretch: torch.Tensor  # (F,)
    major_stretch: torch.Tensor  # (F,)


def _rasterize_cpu_fallback(
    x: torch.Tensor,
    cov: torch.Tensor,
    o: torch.Tensor,
    rgb: torch.Tensor,
    W: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    bg: torch.Tensor,
    eps2d: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Differentiable pure-PyTorch 3D Gaussian alpha-compositing fallback for CPU/CI testing."""
    dev, dtype = x.device, x.dtype
    R_cam = W[:3, :3]
    t_cam = W[:3, 3]
    p_cam = x @ R_cam.T + t_cam
    z = p_cam[:, 2]
    valid = z > 1.0
    if not torch.any(valid):
        out_rgb = bg[None, None, :].expand(height, width, 3).clone()
        return out_rgb, torch.zeros((height, width, 1), device=dev, dtype=dtype), {}

    p_cam = p_cam[valid]
    cov_v = cov[valid]
    o_v = o[valid]
    rgb_v = rgb[valid]
    z = p_cam[:, 2]

    # Front-to-back depth ordering for exact over-compositing.
    order = torch.argsort(z)
    p_cam = p_cam[order]
    cov_v = cov_v[order]
    o_v = o_v[order]
    rgb_v = rgb_v[order]
    z = p_cam[:, 2]

    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    uv_x = fx * p_cam[:, 0] / z + cx
    uv_y = fy * p_cam[:, 1] / z + cy

    # Project 3D covariance into 2D pixel space via EWA Jacobian J_proj.
    inv_z = 1.0 / z
    inv_z2 = inv_z * inv_z
    J_proj = torch.zeros((len(z), 2, 3), device=dev, dtype=dtype)
    J_proj[:, 0, 0] = fx * inv_z
    J_proj[:, 0, 2] = -fx * p_cam[:, 0] * inv_z2
    J_proj[:, 1, 1] = fy * inv_z
    J_proj[:, 1, 2] = -fy * p_cam[:, 1] * inv_z2

    cov_cam = R_cam[None] @ cov_v @ R_cam.T[None]
    cov2d = J_proj @ cov_cam @ J_proj.transpose(-1, -2)
    cov2d = cov2d + torch.eye(2, device=dev, dtype=dtype)[None] * max(eps2d, 0.35)
    det = (cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]).clamp_min(1e-6)
    inv00 = cov2d[:, 1, 1] / det
    inv01 = -cov2d[:, 0, 1] / det
    inv11 = cov2d[:, 0, 0] / det

    gy, gx = torch.meshgrid(
        torch.arange(height, device=dev, dtype=dtype) + 0.5,
        torch.arange(width, device=dev, dtype=dtype) + 0.5,
        indexing="ij",
    )
    dx = gx[None] - uv_x[:, None, None]
    dy = gy[None] - uv_y[:, None, None]
    quad = inv00[:, None, None] * dx * dx + 2.0 * inv01[:, None, None] * dx * dy + inv11[:, None, None] * dy * dy
    alpha_i = (o_v[:, None, None] * torch.exp((-0.5 * quad).clamp(-30.0, 0.0))).clamp(0.0, 0.99)

    one_minus = (1.0 - alpha_i).clamp_min(1e-6)
    # Transmittance T_i = prod_{j < i} (1 - alpha_j)
    cum = torch.cumprod(one_minus, dim=0)
    T_i = torch.cat([torch.ones_like(cum[:1]), cum[:-1]], dim=0)
    weights = T_i * alpha_i  # (M, H, W)

    C_dim = rgb_v.shape[-1]
    accum = torch.einsum("mhw,mc->hwc", weights, rgb_v)
    alpha_tot = weights.sum(dim=0, keepdim=False).clamp(0.0, 1.0)[..., None]
    if C_dim >= 3:
        color = accum[..., :3] + (1.0 - alpha_tot) * bg[None, None, :]
        if C_dim > 3:
            out = torch.cat([color, accum[..., 3:]], dim=-1)
        else:
            out = color
    else:
        out = accum
    return out, alpha_tot, {"radii": None}


def rasterize_gaussians(
    field: EvaluatedField,
    W: torch.Tensor,
    K: torch.Tensor,
    *,
    width: int,
    height: int,
    background: torch.Tensor | tuple[float, float, float] = (0.149, 0.161, 0.180),
    eps2d: float = 0.09,
    extra_features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Rasterize an EvaluatedField via gsplat on CUDA (or differentiable PyTorch fallback on CPU)."""
    x, cov, o, c = field.positions, field.covariances, field.opacities, field.colors
    bg = (
        background.to(device=x.device, dtype=x.dtype)
        if isinstance(background, torch.Tensor)
        else torch.tensor(background, device=x.device, dtype=x.dtype)
    )
    feats = torch.cat([c, extra_features], dim=-1) if extra_features is not None else c

    if x.is_cuda:
        try:
            cuda_dir = os.environ.get("GSPLAT_CUDA_DIR")
            if cuda_dir and "gsplat.csrc" not in sys.modules:
                p_dir = str(Path(cuda_dir).resolve())
                if p_dir not in sys.path:
                    sys.path.insert(0, p_dir)
                sys.modules["gsplat.csrc"] = importlib.import_module("gsplat_cuda")
            from gsplat.rendering import rasterization

            img, alpha, _ = rasterization(
                means=x,
                quats=None,
                scales=None,
                opacities=o,
                colors=feats,
                viewmats=W[None],
                Ks=K[None],
                width=width,
                height=height,
                packed=False,
                eps2d=eps2d,
                near_plane=1.0,
                far_plane=5000.0,
                covars=cov,
            )
            rgb = img[0, :, :, :3] + (1.0 - alpha[0]) * bg
            extra_out = img[0, :, :, 3:] if extra_features is not None else None
            return rgb, alpha[0], extra_out
        except ImportError:
            pass

    out, alpha, _ = _rasterize_cpu_fallback(
        x, cov, o, feats, W, K, width, height, bg, eps2d=eps2d
    )
    extra_out = out[..., 3:] if extra_features is not None else None
    return out[..., :3], alpha, extra_out


class VolumetricGaussianHead(nn.Module):
    """Stage 1 Canonical Volumetric 3D Gaussian Head bound to a `GNMRig`."""

    def __init__(
        self,
        rig: GNMRig,
        x: torch.Tensor,
        q: torch.Tensor,
        s: torch.Tensor,
        o: torch.Tensor,
        sh0: torch.Tensor,
        shN: torch.Tensor,
        binding: torch.Tensor,
        part_id: torch.Tensor,
        parents: torch.Tensor | None = None,
        *,
        eps2d: float = 0.09,
        bg_rgb: tuple[float, float, float] = (38.0 / 255.0, 41.0 / 255.0, 46.0 / 255.0),
    ) -> None:
        super().__init__()
        self.rig = rig
        self.eps2d = float(eps2d)
        dev = rig.device

        self.x = nn.Parameter(x.to(dev, dtype=torch.float32).clone())
        self.q = nn.Parameter(F.normalize(q.to(dev, dtype=torch.float32), dim=-1).clone())
        self.log_s = nn.Parameter(s.to(dev, dtype=torch.float32).clamp_min(1e-3).log().clone())
        self.op_logit = nn.Parameter(
            torch.logit(o.to(dev, dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5)).clone()
        )
        self.sh0 = nn.Parameter(sh0.to(dev, dtype=torch.float32).clone())
        self.shN = nn.Parameter(shN.to(dev, dtype=torch.float32).clone())

        self.register_buffer("binding", binding.to(dev, dtype=torch.long).clone())
        self.register_buffer("part_id", part_id.to(dev, dtype=torch.long).clone())
        self.register_buffer(
            "parents",
            (
                parents.to(dev, dtype=torch.long).clone()
                if parents is not None
                else torch.arange(len(x), dtype=torch.long, device=dev)
            ),
        )
        self.register_buffer("bg", torch.tensor(bg_rgb, dtype=torch.float32, device=dev))
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=dev))
        self.register_buffer(
            "max_scale_tbl", torch.tensor(MAX_WORLD_SCALE_MM, dtype=torch.float32, device=dev)
        )
        self._refresh_rest_caches()

    def _refresh_rest_caches(self) -> None:
        with torch.no_grad():
            dev = self.x.device
            x0 = self.x.detach()
            self.register_buffer("x_rest_ref", x0.clone(), persistent=False)
            self.register_buffer(
                "offset_rest", (x0 - self.rig.T_c[self.binding]).clone(), persistent=False
            )
            self.register_buffer("rot_rest", quat_to_rotmat(self.q.detach()).clone(), persistent=False)
            self.register_buffer("fixed_hair", self.part_id == PART_HAIR, persistent=False)
            self.register_buffer("face_idx", (~self.fixed_hair).nonzero().flatten(), persistent=False)
            self.register_buffer("hair_idx", self.fixed_hair.nonzero().flatten(), persistent=False)

            # Continuous cranial/forehead gate on every splat (0 above hairline/back-of-head, 1 on face).
            coord_gate = cranial_support_weight(
                x0,
                forehead_cutoff_y_mm=self.rig.forehead_cutoff_y_mm,
                forehead_band_mm=self.rig.forehead_band_mm,
                cranial_cutoff_z_mm=self.rig.cranial_cutoff_z_mm,
                cranial_band_mm=self.rig.cranial_band_mm,
            )
            gate = torch.where(self.fixed_hair, torch.zeros_like(coord_gate), coord_gate)
            self.register_buffer("cranial_gate", gate, persistent=False)

            # Split photographed eyeball splats by left/right side.
            mid_x = float(self.rig.V_rest[:, 0].median().item())
            eye_mask = self.part_id == PART_EYE_INNER
            self.register_buffer(
                "eye_right_idx", (eye_mask & (x0[:, 0] <= mid_x)).nonzero().flatten(), persistent=False
            )
            self.register_buffer(
                "eye_left_idx", (eye_mask & (x0[:, 0] > mid_x)).nonzero().flatten(), persistent=False
            )
            self.register_buffer(
                "cornea_idx", (self.part_id == PART_CORNEA).nonzero().flatten(), persistent=False
            )
            # Rest zero-expression slide baseline so neutral stays exact.
            e0 = torch.zeros(self.rig.expr_dim, dtype=torch.float32, device=dev)
            g0 = torch.zeros(2, dtype=torch.float32, device=dev)
            zero_V, _, _ = self.rig.forward(e0, g0, slide_lids=True, rigid_teeth=True)
            self.register_buffer("zero_slide_adj", zero_V - self.rig.V_rest, persistent=False)

    @property
    def num_splats(self) -> int:
        return int(self.x.shape[0])

    def canonical_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return bounded (x, q, s, o, sh0, shN) in canonical rest space."""
        q = F.normalize(self.q, dim=-1, eps=1e-8)
        s_cap = self.max_scale_tbl[self.part_id][:, None]
        s = self.log_s.exp().clamp_min(0.012).minimum(s_cap)
        o = self.op_logit.sigmoid()
        return self.x, q, s, o, self.sh0, self.shN

    def forward_field(
        self,
        expr: torch.Tensor,
        gaze_deg: torch.Tensor | None,
        W: torch.Tensor,
        *,
        joint_rot: torch.Tensor | None = None,
        translation: torch.Tensor | None = None,
        openxr_68: torch.Tensor | None = None,
        vertex_override: torch.Tensor | None = None,
        extra_delta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        blend_neighbors: bool = True,
        slide_lids: bool = True,
    ) -> EvaluatedField:
        """Transport all canonical volumetric 3D Gaussians into deformed head space."""
        if vertex_override is None:
            V, _, _ = self.rig.forward(
                expr,
                gaze_deg,
                joint_rot=joint_rot,
                translation=translation,
                slide_lids=slide_lids,
                rigid_teeth=True,
                openxr_68=openxr_68,
            )
            V = V - self.zero_slide_adj
        else:
            V = vertex_override

        J_tri, U_tri, Tc_def, minor, major = surface_polar_factors(
            V, self.rig.F_idx, self.rig.E_c_inv, self.rig.R_c
        )
        if blend_neighbors:
            J_tri, U_tri = blend_polar_frames(J_tri, U_tri, self.rig.nbr_idx, self.rig.jbs_kernel)

        x0, q0, s0, o0, sh0, shN = self.canonical_params()
        b = self.binding
        gate = self.cranial_gate
        offset = x0 - self.rig.T_c[b]
        R_mat = quat_to_rotmat(q0)
        s = s0
        o = o0
        dc_add = None

        if extra_delta is not None:
            dp, dtheta, dls, dlogit, dc = extra_delta
            offset = offset + dp
            R_mat = R_mat @ rodrigues(dtheta)
            s = (s * dls.exp()).clamp_min(0.012).minimum(self.max_scale_tbl[self.part_id][:, None])
            o = torch.sigmoid(torch.logit(o.clamp(1e-5, 1.0 - 1e-5)) + dlogit)
            dc_add = dc

        J_s = torch.lerp(self.eye3, J_tri[b], gate[:, None, None])
        U_s = torch.lerp(self.eye3, U_tri[b], gate[:, None, None])
        T_s = torch.lerp(self.rig.T_c[b], Tc_def[b], gate[:, None])

        x_def = T_s + _mv(J_s, offset)
        L = (J_s @ R_mat) * s[:, None, :]
        cov = L @ L.transpose(-1, -2)

        # Rotate view directions into material frame for view-consistent degree-3 SH shading.
        Q = U_s @ R_mat @ quat_to_rotmat(q0.detach()).transpose(-1, -2)
        cam_pos = -(W[:3, :3].T @ W[:3, 3])
        view_world = F.normalize(x_def - cam_pos[None, :], dim=-1, eps=1e-8)
        view_mat = _mv(Q.transpose(-1, -2), view_world)
        rgb = eval_sh_degree3(sh0, shN, view_mat)
        if dc_add is not None:
            rgb = (rgb + dc_add).clamp(0.0, 2.0)

        # Exact rigid head-bone invariance on PART_HAIR.
        if len(self.hair_idx) > 0:
            hi = self.hair_idx
            x_def = x_def.index_copy(0, hi, x0[hi])
            Lh = quat_to_rotmat(q0[hi]) * s0[hi, None, :]
            L = L.index_copy(0, hi, Lh)
            cov = cov.index_copy(0, hi, Lh @ Lh.transpose(-1, -2))

        return EvaluatedField(
            positions=x_def,
            covariances=cov,
            opacities=o,
            colors=rgb,
            view_rotations=Q,
            support_L=L,
            vertices=V,
            minor_stretch=minor,
            major_stretch=major,
        )

    @classmethod
    def seed_from_rig(
        cls,
        rig: GNMRig,
        *,
        splats_per_tri: int = 1,
        base_color: tuple[float, float, float] = (0.55, 0.45, 0.40),
        seed: int = 42,
    ) -> "VolumetricGaussianHead":
        """Initialize a volumetric 3DGS head directly on a `GNMRig`'s rest triangles."""
        rng = np.random.default_rng(seed)
        n_tri = rig.num_faces
        k = max(1, int(splats_per_tri))
        binding_np = np.repeat(np.arange(n_tri, dtype=np.int64), k)
        n = len(binding_np)

        V_np = rig.V_rest_np
        F_np = rig.F_np
        v0 = V_np[F_np[binding_np, 0]]
        v1 = V_np[F_np[binding_np, 1]]
        v2 = V_np[F_np[binding_np, 2]]
        if k == 1:
            x_np = (v0 + v1 + v2) / 3.0
        else:
            r1 = np.sqrt(rng.uniform(0.05, 0.95, size=(n, 1)))
            r2 = rng.uniform(0.05, 0.95, size=(n, 1))
            w0 = 1.0 - r1
            w1 = r1 * (1.0 - r2)
            w2 = r1 * r2
            x_np = (w0 * v0 + w1 * v1 + w2 * v2).astype(np.float32)

        dev = rig.device
        binding = torch.as_tensor(binding_np, dtype=torch.long, device=dev)
        part_id = rig.tri_part[binding]
        q = rotmat_to_quat(rig.R_c[binding])
        kc = (rig.k_c[binding] * (0.55 / np.sqrt(k))).clamp(0.08, 2.5)
        # Volumetric 3D Gaussian: nonzero third axis (0.36 * tangent scale), never flat 2DGS.
        s = torch.stack([kc, kc, (0.36 * kc).clamp_min(0.025)], dim=-1)
        o = torch.full((n,), 0.75, dtype=torch.float32, device=dev)
        sh0 = torch.tensor(base_color, dtype=torch.float32, device=dev)[None].repeat(n, 1) / SH_C0
        shN = torch.zeros((n, 15, 3), dtype=torch.float32, device=dev)
        return cls(
            rig=rig,
            x=torch.as_tensor(x_np, dtype=torch.float32, device=dev),
            q=q,
            s=s,
            o=o,
            sh0=sh0,
            shN=shN,
            binding=binding,
            part_id=part_id,
        )

    def contribution_map(
        self,
        W_list: torch.Tensor,
        K_list: torch.Tensor,
        targets: list[torch.Tensor],
        *,
        width: int,
        height: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact adjoint transmittance * opacity error & high-frequency fluctuation map (detail.py)."""
        dev = self.x.device
        n = self.num_splats
        total = torch.zeros((n, 4), dtype=torch.float32, device=dev)
        peak = torch.zeros(n, dtype=torch.float32, device=dev)
        e0 = torch.zeros(self.rig.expr_dim, dtype=torch.float32, device=dev)
        g0 = torch.zeros(2, dtype=torch.float32, device=dev)

        for W, K, tar in zip(W_list, K_list, targets):
            v = torch.zeros((n, 4), dtype=torch.float32, device=dev, requires_grad=True)
            with torch.no_grad():
                ev = self.forward_field(e0, g0, W)
            rgb, _, feat = rasterize_gaussians(
                ev, W, K, width=width, height=height, background=self.bg, eps2d=self.eps2d, extra_features=v
            )
            assert feat is not None
            y = rgb.detach()
            b = luminance_highpass(y) - luminance_highpass(tar)
            err_px = (y - tar).abs().mean(dim=-1)
            w_adj = torch.stack([torch.ones_like(err_px), err_px, b, b.abs()], dim=-1)
            grad = torch.autograd.grad(feat, v, w_adj)[0]
            total = total + grad
            peak = torch.maximum(peak, grad[:, 1])

        mass = total[:, 0].clamp_min(1e-6)
        err = total[:, 1] / mass
        fluct = (total[:, 3] - total[:, 2].abs()).clamp_min(0.0) / mass
        merit = (err + 0.025 * peak.clamp_min(0.0).sqrt() + 1.7 * fluct) * (mass / (mass + 4.0)).pow(0.38)
        return merit, total, peak

    @torch.no_grad()
    def subdivide_volumetric(
        self,
        merit: torch.Tensor,
        total: torch.Tensor,
        *,
        max_splits: int = 20000,
        min_mass: float = 0.05,
        min_scale_mm: float = 0.128,
        max_scale_mm: float = 3.5,
        shrink: float = 0.77,
    ) -> int:
        """Split highest-merit splats along longest axis matching first moment & axial variance."""
        x, q, s, o, sh0, shN = self.canonical_params()
        longest, axis = s.max(dim=-1)
        eligible = (
            (total[:, 0] > min_mass)
            & (longest > min_scale_mm)
            & (longest < max_scale_mm)
            & (o > 0.075)
            & (self.part_id != PART_CORNEA)
        )
        idx = eligible.nonzero().flatten()
        if len(idx) == 0 or max_splits <= 0:
            return 0
        rank = merit[idx] * longest[idx].clamp(0.2, 1.3).pow(0.2)
        k_count = min(int(max_splits), len(idx))
        sel = idx[rank.topk(k_count).indices]

        axis3 = F.one_hot(axis[sel], 3).to(x.dtype)
        off = _mv(quat_to_rotmat(q[sel]), s[sel] * axis3)
        offset_factor = float((1.0 - shrink * shrink) ** 0.5)
        child_s = s[sel] * (1.0 - (1.0 - shrink) * axis3)
        child_o = 1.0 - (1.0 - o[sel]).clamp_min(1e-5).pow(0.5 / shrink)

        x_new = torch.cat([x, x[sel] + off * offset_factor], dim=0)
        x_new[sel] = x[sel] - off * offset_factor
        q_new = torch.cat([q, q[sel]], dim=0)
        s_new = torch.cat([s, child_s], dim=0)
        s_new[sel] = child_s
        o_new = torch.cat([o, child_o], dim=0)
        o_new[sel] = child_o
        sh0_new = torch.cat([sh0, sh0[sel]], dim=0)
        shN_new = torch.cat([shN, shN[sel]], dim=0)

        self.x = nn.Parameter(x_new)
        self.q = nn.Parameter(q_new)
        self.log_s = nn.Parameter(s_new.clamp_min(1e-3).log())
        self.op_logit = nn.Parameter(torch.logit(o_new.clamp(1e-5, 1.0 - 1e-5)))
        self.sh0 = nn.Parameter(sh0_new)
        self.shN = nn.Parameter(shN_new)
        self.register_buffer("binding", torch.cat([self.binding, self.binding[sel]], dim=0))
        self.register_buffer("part_id", torch.cat([self.part_id, self.part_id[sel]], dim=0))
        self.register_buffer("parents", torch.cat([self.parents, self.parents[sel]], dim=0))
        self._refresh_rest_caches()
        return k_count


class _ZeroAtNeutralMap(nn.Module):
    """Residual linear + 2-layer SiLU MLP strictly equal to zero at e == 0."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, device: torch.device | None = None) -> None:
        super().__init__()
        self.direct = nn.Linear(in_dim, out_dim, bias=False, device=device)
        self.hidden = nn.Sequential(
            nn.Linear(in_dim, hidden, device=device),
            nn.SiLU(),
            nn.Linear(hidden, hidden, device=device),
            nn.SiLU(),
            nn.Linear(hidden, out_dim, bias=False, device=device),
        )
        self.register_buffer("neutral", torch.zeros(in_dim, device=device), persistent=False)

    def forward(self, e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.hidden(torch.stack([e, self.neutral])).unbind(0)
        raw = self.direct(e) + a - b
        return 1.4 * torch.tanh(raw), raw.square().mean()


class _RegionBranch(nn.Module):
    """Single anatomical motion chart producing vertex + material-frame Gaussian residuals."""

    def __init__(
        self,
        splat_mask: torch.Tensor,
        vert_mask: torch.Tensor,
        in_dim: int,
        rank: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        s_idx = (splat_mask > 0.002).nonzero().flatten()
        v_idx = (vert_mask > 0.0001).nonzero().flatten()
        self.register_buffer("splat_idx", s_idx)
        self.register_buffer("vert_idx", v_idx)
        self.register_buffer("ws", splat_mask[s_idx, None])
        self.register_buffer("wv", vert_mask[v_idx, None])
        self.mapper = _ZeroAtNeutralMap(in_dim, rank, hidden=64, device=device)
        self.offset = nn.Parameter(torch.zeros((rank, len(v_idx) * 3), device=device))
        self.detail = nn.Parameter(torch.zeros((rank, len(s_idx) * 11), device=device))

    def forward(self, signal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, reg = self.mapper(signal)
        dv = (z @ self.offset).view(-1, 3) * self.wv if len(self.vert_idx) > 0 else signal.new_zeros((0, 3))
        dx = (z @ self.detail).view(-1, 11) * self.ws if len(self.splat_idx) > 0 else signal.new_zeros((0, 11))
        return dv, dx, reg, z


class SkinSurfaceFinish(nn.Module):
    """Material-frame skin residual driven by displacement, tangent compression & local view (surface.py)."""

    def __init__(self, head: VolumetricGaussianHead) -> None:
        super().__init__()
        dev = head.x.device
        p = head.part_id
        skin = (
            (p == PART_SKIN)
            | (p == PART_LID_UPPER)
            | (p == PART_LID_LOWER)
            | (p == PART_LIP_UPPER)
            | (p == PART_LIP_LOWER)
        )
        X = head.x.detach()
        g = head.cranial_gate
        sel = (skin & (g > 0.002)).nonzero().flatten()
        self.register_buffer("sel", sel)
        self.register_buffer("g", g[sel, None])
        self.register_buffer("x0", X[sel])
        self.register_buffer("s0", head.log_s.detach().exp()[sel])
        self.register_buffer("front", torch.tensor([[0.0, 0.0, -1.0]], device=dev))
        self.register_buffer("span", torch.tensor([[0.52, 0.52, 0.34]], device=dev))
        self.register_buffer("tone", torch.tensor([[0.65, 0.10, -0.61]], device=dev))

        dim = len(sel)
        self.shading = nn.Parameter(torch.zeros((dim, 3), device=dev))
        self.adjust = nn.Parameter(torch.zeros((dim, 7), device=dev))
        self.lobes = nn.Parameter(torch.zeros((dim, 5), device=dev))
        self.state = nn.Parameter(torch.zeros((dim, 4), device=dev))

    def forward(
        self,
        x: torch.Tensor,
        cov: torch.Tensor,
        o: torch.Tensor,
        c: torch.Tensor,
        W: torch.Tensor,
        L: torch.Tensor,
        Q: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        k = self.sel
        if len(k) == 0:
            return x, cov, o, c, x.new_zeros(())
        X = x[k]
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = F.normalize(cam[None, :] - X, dim=-1, eps=1e-8)
        support = L[k]
        local = _mv(Q[k].transpose(1, 2), view)
        d = (X - self.x0).norm(dim=-1, keepdim=True)
        stretch = (support.square().sum(dim=1).clamp_min(1e-10).sqrt() / self.s0.clamp_min(1e-3)).log()

        drive = (d / 4.2).tanh() * self.g
        compression = (-stretch[:, :2].mean(dim=1, keepdim=True) * 2.7).tanh() * self.g
        lam = self.state.tanh()
        factor = (1.0 + drive * lam[:, :1] * 0.55) * self.g
        r = self.adjust.tanh() * factor
        delta = r[:, :3] * self.span
        dx = _mv(support, delta)
        dx = dx / (1.0 + dx.square().sum(dim=1, keepdim=True) / (0.37 ** 2)).sqrt()

        active = support * (0.45 * r[:, None, 3:6]).exp()
        C = active @ active.transpose(1, 2)
        odds = (2.55 * r[:, 6]).exp()
        opacity = o[k] * odds / (1.0 + o[k] * (odds - 1.0))

        diffuse = self.shading.tanh()
        gray = diffuse.mean(dim=1, keepdim=True)
        rgb = 0.30 * gray + 0.124 * (diffuse - gray)
        sh = self.lobes.tanh()
        diff = local - self.front
        directional = (diff * sh[:, :3]).sum(dim=1, keepdim=True) * 0.122 + 0.08 * (
            diff[:, :1] * diff[:, 1:2] * sh[:, 3:4]
            + (diff[:, :1].square() - diff[:, 1:2].square()) * sh[:, 4:5]
        )
        chroma = 0.051 * self.tone * lam[:, 3:4] * drive
        color = (
            c[k]
            + factor * (rgb + directional)
            + self.g * (0.132 * lam[:, 1:2] * drive + 0.13 * lam[:, 2:3] * compression + chroma)
        ).clamp(0.0, 2.0)

        reg = (
            0.0029 * delta.square().mean()
            + 0.0018 * r[:, 3:].square().mean()
            + 0.00093 * diffuse.square().mean()
            + 0.0016 * sh.square().mean()
            + 0.00052 * lam.square().mean()
        )
        return (
            x.index_copy(0, k, X + dx),
            cov.index_copy(0, k, C),
            o.index_copy(0, k, opacity),
            c.index_copy(0, k, color),
            reg,
        )


class BrowStrainField(nn.Module):
    """Smooth 5x7 normalized Gaussian spline over the frontalis brow region with Jacobian transport."""

    def __init__(self, head: VolumetricGaussianHead, rank: int = 8) -> None:
        super().__init__()
        dev = head.x.device
        X = head.x.detach()
        mid_x = float(head.rig.V_rest[:, 0].median().item())
        yk = torch.linspace(-46.0, -14.0, 5, device=dev)
        xk = torch.linspace(mid_x - 28.0, mid_x + 28.0, 7, device=dev)
        gy, gx = torch.meshgrid(yk, xk, indexing="ij")
        knots = torch.stack([gx, gy], dim=-1).reshape(35, 2)

        x_c, y_c = X[:, 0], X[:, 1]
        wx = smoothstep((40.0 - (x_c - mid_x).abs()) / 13.0)
        wy = smoothstep((22.0 - (y_c + 30.0).abs()) / 10.0)
        support = wx * wy * (head.part_id == PART_SKIN).to(X.dtype) * head.cranial_gate
        ids = (support > 0.002).nonzero().flatten()

        D = X[ids, :2, None] - knots.T[None]
        sigma = torch.tensor([6.4, 4.45], device=dev)[None, :, None]
        a = F.softmax(-0.5 * (D / sigma).square().sum(dim=1), dim=1)
        p = -D / sigma.square()
        da = a[:, None, :] * (p - (p * a[:, None, :]).sum(dim=2, keepdim=True))
        w = support[ids, None]
        W_mat = torch.cat([(w * a)[:, None, :], w[:, None, :] * da], dim=1)

        in_dim = max(1, head.rig.upper_face_mode_count)
        self.in_dim = in_dim
        self.register_buffer("ids", ids)
        self.register_buffer("W", W_mat.reshape(-1, 35).contiguous())
        self.register_buffer("S", w)
        self.register_buffer("unit", torch.tensor([0.95, 1.12, 0.75], device=dev))
        self.register_buffer("detail", torch.tensor([0.16, 0.20, 0.21], device=dev))
        self.register_buffer("eye3", torch.eye(3, device=dev))
        self.mapper = nn.Sequential(
            nn.Linear(in_dim, 32, bias=False, device=dev),
            nn.SiLU(),
            nn.Linear(32, rank, bias=False, device=dev),
        )
        self.spline = nn.Parameter(torch.zeros((rank, 105), device=dev))
        self.texture = nn.Parameter(torch.zeros((rank, len(ids) * 9), device=dev))

    def forward(
        self,
        x: torch.Tensor,
        cov: torch.Tensor,
        o: torch.Tensor,
        c: torch.Tensor,
        expr: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        if len(self.ids) == 0:
            return (x, cov, o, c), x.new_zeros(())
        effort = expr[: self.in_dim]
        # Exact zero at neutral because mapper has bias=False and SiLU(0) == 0.
        t = self.mapper(effort).tanh()
        nodes = (t @ self.spline).tanh().view(35, 3) * self.unit
        field = (self.W @ nodes).view(-1, 3, 3)
        grad = field[:, 1:].transpose(1, 2)
        norm = grad.square().sum(dim=(1, 2), keepdim=True).clamp_min(0.36).sqrt()
        J = self.eye3 + F.pad(grad * (0.60 / norm), (0, 1))

        i = self.ids
        local = (t @ self.texture).view(-1, 9).tanh() * self.S
        delta = local[:, :3] * self.detail
        d = local[:, 3:6]
        shear = local[:, 6]
        a = F.pad(shear[:, None, None], (0, 2, 1, 1))
        R = J + torch.diag_embed(0.17 * d) + 0.13 * a
        P = x[i] + field[:, 0, :] + delta
        C = R @ cov[i] @ R.transpose(1, 2)
        v = o[i]
        scale = (local[:, 7] * 1.41).exp()
        opacity = v * scale / (1.0 + v * (scale - 1.0))
        color = (c[i] * (0.32 * local[:, 8:9]).exp()).clamp(0.0, 2.0)

        grid = nodes.view(5, 7, 3)
        variation = torch.diff(grid, dim=1).square().mean() + torch.diff(grid, dim=0).square().mean()
        reg = 0.0041 * variation + 0.0029 * nodes.square().mean() + 0.0062 * local.square().mean()
        return (
            x.index_copy(0, i, P),
            cov.index_copy(0, i, C),
            o.index_copy(0, i, opacity),
            c.index_copy(0, i, color),
        ), reg


def _regional_masks(positions: torch.Tensor, midline_x: float) -> torch.Tensor:
    """Smooth 4-region anatomical partition: [left_orbit, right_orbit, midface, oral]."""
    x = positions[:, 0] - midline_x
    y = positions[:, 1]
    top = 1.0 - smoothstep((y - 12.0) / 22.0)
    bottom = smoothstep((y - 28.0) / 25.0)
    edge = smoothstep((x.abs() - 6.0) / 13.0)
    left = smoothstep((x + 2.0) / 4.0)
    return torch.stack([left * edge * top, (1.0 - left) * edge * top, (1.0 - edge * top) * (1.0 - bottom), bottom], dim=1)


def _vertex_neighborhood(V_count: int, F_np: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lists = [set() for _ in range(V_count)]
    for a, b, c in F_np:
        ia, ib, ic = int(a), int(b), int(c)
        lists[ia].update((ib, ic))
        lists[ib].update((ia, ic))
        lists[ic].update((ia, ib))
    max_len = max((len(s) for s in lists), default=1)
    max_len = max(1, max_len)
    ids = np.zeros((V_count, max_len), dtype=np.int64)
    w = np.zeros((V_count, max_len), dtype=np.float32)
    for i, adj in enumerate(lists):
        nbrs = sorted(adj) if adj else [i]
        ids[i, : len(nbrs)] = nbrs
        w[i, : len(nbrs)] = 1.0 / len(nbrs)
    return torch.as_tensor(ids, dtype=torch.long, device=device), torch.as_tensor(w, dtype=torch.float32, device=device)[:, :, None]


class ExpressionResponse(nn.Module):
    """Stage 2/3 Articulated Volumetric 3DGS Expression Response.

    Combines:
    - 4 exact-zero-at-neutral regional expression charts (L orbit, R orbit, midface, oral)
      with 2-pass graph-smoothed vertex residuals + material-frame Gaussian residuals
      (zero-tangent-slide dermal pore lock optional).
    - Rigid SE(3) dental-arch projection preventing individual-tooth shear.
    - Optional `CornealLens` (meridional Snell refraction on real eye Gaussians),
      `SkinSurfaceFinish`, and `BrowStrainField`.
    """

    def __init__(
        self,
        head: VolumetricGaussianHead,
        *,
        ranks: tuple[int, int, int, int] = (10, 10, 14, 18),
        lock_skin_tangents: bool = True,
        with_cornea: bool = True,
        with_finish: bool = False,
        with_strain: bool = False,
    ) -> None:
        super().__init__()
        self.head = head
        self.lock_skin_tangents = bool(lock_skin_tangents)
        self.config = {
            "ranks": list(ranks),
            "lock_skin_tangents": bool(lock_skin_tangents),
            "with_cornea": bool(with_cornea),
            "with_finish": bool(with_finish),
            "with_strain": bool(with_strain),
        }
        r = head.rig
        dev = head.x.device
        adj, wt = _vertex_neighborhood(r.num_vertices, r.F_np, dev)
        self.register_buffer("adj", adj)
        self.register_buffer("wt", wt)
        self.register_buffer("warmth", torch.tensor([[0.54, -0.15, -0.49]], device=dev))

        X = head.x.detach()
        V = r.V_rest
        p = head.part_id
        mid_x = float(V[:, 0].median().item())

        # Opaque / rigid parts excluded from soft skin residual charts.
        opaque = (p == PART_EYE_INNER) | (p == PART_CORNEA) | (p == PART_TEETH_UPPER) | (p == PART_TEETH_LOWER) | (p == PART_HAIR)
        oral = (p == PART_MOUTH_SOCK) | (p == PART_TONGUE)
        splat_gate = head.cranial_gate * (~opaque).to(X.dtype)
        v_gate = r.cranial_weights.clone()
        for excl in ("eyes", "teeth", "ears"):
            if excl in r.G:
                v_gate = v_gate * torch.as_tensor(~r.G[excl], dtype=V.dtype, device=dev)

        rest_w = _regional_masks(X, mid_x) * splat_gate[:, None]
        rest_v = _regional_masks(V, mid_x) * v_gate[:, None]
        if torch.any(oral):
            rest_w[oral, :3] = 0.0
            rest_w[oral, 3] = 1.0

        # Detail scale limits per splat (tighter on exterior skin, wider on lids/lips/oral).
        mobile_ap = (p == PART_LID_UPPER) | (p == PART_LID_LOWER) | (p == PART_LIP_UPPER) | (p == PART_LIP_LOWER) | oral
        detail_scale = torch.where(
            mobile_ap[:, None],
            torch.tensor([[0.42, 0.42, 0.32, 0.30, 0.30, 0.25, 0.31, 0.31, 0.32, 0.22, 0.22]], device=dev),
            torch.tensor([[0.085, 0.085, 0.12, 0.24, 0.24, 0.12, 0.10, 0.10, 0.18, 0.12, 0.12]], device=dev),
        )
        self.register_buffer("detail_scale", detail_scale)
        self.register_buffer("is_skin", p == PART_SKIN)
        self.register_buffer("disp_scale", torch.full((r.num_vertices, 1), 3.5, device=dev))

        # Expression feature slices adapted to either full 383-D GNM or compact synthetic rigs.
        E = r.expr_dim
        if E >= 383:
            self.slices = (slice(0, 100), slice(100, 200), slice(0, 350), slice(200, 382))
            norm = torch.tensor([1.45] * 350 + [7.5] * 32 + [1.45] * (E - 382), dtype=torch.float32, device=dev)
        else:
            half = max(1, E // 2)
            self.slices = (slice(0, half), slice(0, half), slice(0, E), slice(half, E))
            norm = torch.ones(E, dtype=torch.float32, device=dev)
        self.register_buffer("expr_norm", norm)

        # Sparse skin control vertices per region so charts also see geometric displacement.
        skin_verts = (
            np.flatnonzero(r.G["skin_exterior"])
            if "skin_exterior" in r.G
            else np.arange(r.num_vertices, dtype=np.int64)
        )
        stride = max(1, len(skin_verts) // 48)
        ctrl_pool = skin_verts[::stride]
        self.branches = nn.ModuleList()
        self._num_branches = len(ranks)
        for i, rank in enumerate(ranks):
            sl = self.slices[i]
            sel = torch.as_tensor(ctrl_pool[:24], dtype=torch.long, device=dev)
            self.register_buffer(f"control_pts_{i}", sel)
            in_dim = (sl.stop - sl.start) + 3 * len(sel)
            self.branches.append(_RegionBranch(rest_w[:, i], rest_v[:, i], in_dim, rank, dev))

        enamel_idx = ((p == PART_TEETH_UPPER) | (p == PART_TEETH_LOWER)).nonzero().flatten()
        self.register_buffer("enamel_idx", enamel_idx)
        self.register_buffer(
            "enamel_scale",
            torch.where((p[enamel_idx] == PART_TEETH_LOWER)[:, None], 1.0, 0.7)
            if len(enamel_idx) > 0
            else torch.empty((0, 1), dtype=torch.float32, device=dev),
        )
        # Exact-zero-at-init bounded maxilla anchor & canonical rigid enamel tone.
        self.maxilla_offset = nn.Parameter(torch.zeros(3, dtype=torch.float32, device=dev))
        self.enamel_tone = nn.Parameter(torch.zeros((len(enamel_idx), 9), dtype=torch.float32, device=dev))

        self.lens = (
            CornealLens(r, head.eye_right_idx, head.eye_left_idx, X)
            if with_cornea and (len(head.eye_right_idx) + len(head.eye_left_idx) > 0)
            else None
        )
        self.finish = SkinSurfaceFinish(head) if with_finish else None
        self.strain = BrowStrainField(head) if with_strain else None

    def correct(
        self, V0: torch.Tensor, e: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        r = self.head.rig
        e_n = e / self.expr_norm
        d_geom = V0 - r.V_rest

        dv = torch.zeros_like(V0)
        delta = self.head.x.new_zeros((self.head.num_splats, 11))
        reg = e.new_zeros(())

        for i, branch in enumerate(self.branches):
            sl = self.slices[i]
            sel = getattr(self, f"control_pts_{i}")
            geom = d_geom[sel].flatten() / (3.8 if i < 3 else 6.0)
            sig = torch.cat([e_n[sl], geom], dim=0)
            dv0, dx0, pen, _ = branch(sig)
            if len(branch.vert_idx) > 0:
                dv = dv.index_add(0, branch.vert_idx, dv0)
            if len(branch.splat_idx) > 0:
                delta = delta.index_add(0, branch.splat_idx, dx0)
            reg = reg + 5e-5 * pen

        dv = self.disp_scale * torch.tanh(dv)
        mean = dv
        for _ in range(2):
            mean = (dv[self.adj] * self.wt).sum(dim=1)
            dv = torch.lerp(dv, mean, 0.43)

        V = V0 + dv
        # Pin maxilla strictly rigidly to rest + bounded rigid offset (prevents smoothing gum drift)
        # and project mandible onto closest rigid SE(3) with overbite guard.
        if len(r.upper_teeth_idx) >= 3:
            maxilla_shift = 2.0 * torch.tanh(self.maxilla_offset)
            V = V.index_copy(0, r.upper_teeth_idx, r.V_rest[r.upper_teeth_idx] + maxilla_shift[None, :])
        if len(r.lower_teeth_idx) >= 3:
            V = self._rigidify(V, r.lower_teeth_idx, prevent_overbite=True)

        delta = torch.tanh(delta) * self.head.cranial_gate[:, None]
        local_disp = delta[:, :3] * self.detail_scale[:, :3]
        if self.lock_skin_tangents:
            # Zero (du, dv) tangential slide on exterior skin so high-frequency pores stay anchored.
            mask_tan = (~self.is_skin).to(local_disp.dtype)[:, None]
            local_disp = torch.cat([local_disp[:, :2] * mask_tan, local_disp[:, 2:3]], dim=-1)
        disp = _mv(r.R_c[self.head.binding], local_disp)
        dr = delta[:, 3:6] * self.detail_scale[:, 3:6]
        ds = F.pad(delta[:, 6:8] * self.detail_scale[:, 6:8], (0, 1))
        dlogit = delta[:, 8] * 1.8
        dc = delta[:, 9:10] * torch.where(self.detail_scale[:, 9:10] > 0.2, 0.32, 0.235)
        dc = dc + delta[:, 10:11] * self.detail_scale[:, 10:11] * self.warmth

        # Canonical pose-independent enamel correction (exact zero at init, zero swimming).
        enamel_reg = e.new_zeros(())
        if len(self.enamel_idx) > 0:
            ei = self.enamel_idx
            tooth = torch.tanh(self.enamel_tone)
            disp = disp.index_add(0, ei, tooth[:, :3] * (0.85 * self.enamel_scale))
            ds = ds.index_add(0, ei, 0.39 * tooth[:, 3:6])
            dlogit = dlogit.index_add(0, ei, tooth[:, 6] * 4.1)
            dc = dc.index_add(0, ei, 0.57 * tooth[:, 7:8] + 0.095 * tooth[:, 8:9] * self.warmth)
            enamel_reg = 0.0019 * tooth.square().mean() + 0.0005 * self.maxilla_offset.square().mean()

        bend = (mean - dv).square().sum(dim=-1).mean()
        reg = reg + 0.0016 * dv.square().mean() + 0.041 * bend + 0.003 * delta.square().mean() + enamel_reg
        return V, (disp, dr, ds, dlogit, dc), reg

    def _rigidify(self, V: torch.Tensor, idx: torch.Tensor, *, prevent_overbite: bool = False) -> torch.Tensor:
        ref = self.head.rig.V_rest[idx]
        cur = V[idx]
        ref_c = ref.mean(dim=0)
        cur_c = cur.mean(dim=0)
        if prevent_overbite:
            # Smooth C-infinity overbite ceiling: exact 0.000 mm shift at neutral (dy=0),
            # near-identity for jaw opening (dy>0), clamps illegal upward penetration (dy < -0.5 mm).
            # Precompute softplus(-0.5, beta=12) as a Python scalar so CUDA Graph capture never does H2D.
            dy = cur_c[1] - ref_c[1]
            c0 = math.log1p(math.exp(-6.0)) / 12.0
            safe_dy = dy + F.softplus(-dy - 0.5, beta=12.0) - c0
            cur_c = torch.stack([cur_c[0], ref_c[1] + safe_dy, cur_c[2]])
        R, _ = polar_decompose_3x3(((cur - cur_c).T @ (ref - ref_c)).unsqueeze(0), assume_proper=True)
        return V.index_copy(0, idx, (ref - ref_c) @ R[0].T + cur_c)

    def forward_field(
        self,
        expr: torch.Tensor,
        gaze_deg: torch.Tensor | None,
        W: torch.Tensor,
        *,
        joint_rot: torch.Tensor | None = None,
        translation: torch.Tensor | None = None,
        openxr_68: torch.Tensor | None = None,
    ) -> tuple[EvaluatedField, torch.Tensor]:
        V0, _, _ = self.head.rig.forward(
            expr,
            gaze_deg,
            joint_rot=joint_rot,
            translation=translation,
            slide_lids=True,
            rigid_teeth=True,
            openxr_68=openxr_68,
        )
        V0 = V0 - self.head.zero_slide_adj
        V, extra, reg = self.correct(V0, expr)
        ev = self.head.forward_field(expr, gaze_deg, W, vertex_override=V, extra_delta=extra)

        x, cov, o, c = ev.positions, ev.covariances, ev.opacities, ev.colors
        if self.lens is not None:
            (x, cov, o, c), lens_pen = self.lens(x, cov, o, c, V, W)
            reg = reg + lens_pen
        if self.strain is not None:
            (x, cov, o, c), strain_pen = self.strain(x, cov, o, c, expr)
            reg = reg + strain_pen
        if self.finish is not None:
            x, cov, o, c, fin_pen = self.finish(x, cov, o, c, W, ev.support_L, ev.view_rotations)
            reg = reg + fin_pen

        return (
            EvaluatedField(
                positions=x,
                covariances=cov,
                opacities=o,
                colors=c,
                view_rotations=ev.view_rotations,
                support_L=ev.support_L,
                vertices=V,
                minor_stretch=ev.minor_stretch,
                major_stretch=ev.major_stretch,
            ),
            reg,
        )

    def param_groups(self) -> list[tuple[list[nn.Parameter], float]]:
        groups: list[tuple[list[nn.Parameter], float]] = [
            ([b.offset for b in self.branches], 0.0020),
            ([b.detail for b in self.branches], 0.0031),
            ([p for b in self.branches for p in b.mapper.parameters()], 0.0010),
            ([self.maxilla_offset], 0.0015),
        ]
        if len(self.enamel_idx) > 0:
            groups.append(([self.enamel_tone], 0.012))
        if self.lens is not None:
            groups.extend(self.lens.param_groups())
        if self.finish is not None:
            groups.append(([self.finish.shading], 0.018))
            groups.append(([self.finish.adjust], 0.011))
            groups.append(([self.finish.lobes, self.finish.state], 0.008))
        if self.strain is not None:
            groups.append(([self.strain.spline], 0.0082))
            groups.append(([self.strain.texture], 0.016))
            groups.append((list(self.strain.mapper.parameters()), 0.0011))
        return groups


def save_checkpoint(
    path: Path,
    head: VolumetricGaussianHead,
    response: ExpressionResponse | None = None,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a self-contained native volumetric 3DGS checkpoint (.pt)."""
    dst = Path(path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rig = head.rig
    x, q, s, o, sh0, shN = head.canonical_params()
    payload: dict[str, Any] = {
        "format": "gaussian-head.checkpoint/1",
        "meta": meta or {},
        "rig": {
            "V_rest": rig.V_rest_np,
            "F": rig.F_np,
            "B_exp": rig.B_exp_np,
            "W_lbs": rig.W_lbs_np,
            "parents": rig.parents,
            "J_rest": rig.J_rest_np,
            "tri_part": rig.tri_part_np,
            "mirror": rig.mirror_np,
            "vertex_groups": rig.G,
            "forehead_cutoff_y_mm": rig.forehead_cutoff_y_mm,
            "forehead_band_mm": rig.forehead_band_mm,
            "cranial_cutoff_z_mm": rig.cranial_cutoff_z_mm,
            "cranial_band_mm": rig.cranial_band_mm,
            "upper_face_mode_count": rig.upper_face_mode_count,
            "openxr_names": rig.openxr_names,
            "openxr_W": rig.openxr_W.detach().cpu().numpy() if rig.openxr_W is not None else None,
            "openxr_basis_cap": (
                rig.openxr_basis_cap.detach().cpu().numpy() if rig.openxr_basis_cap is not None else None
            ),
        },
        "head": {
            "x": x.detach().cpu(),
            "q": q.detach().cpu(),
            "s": s.detach().cpu(),
            "o": o.detach().cpu(),
            "sh0": sh0.detach().cpu(),
            "shN": shN.detach().cpu(),
            "binding": head.binding.detach().cpu(),
            "part_id": head.part_id.detach().cpu(),
            "parents": head.parents.detach().cpu(),
            "eps2d": head.eps2d,
            "bg": head.bg.detach().cpu().tolist(),
        },
        "response_config": response.config if response is not None else None,
        "response_state": (
            {k: v.detach().cpu() for k, v in response.state_dict().items() if not k.startswith("head.")}
            if response is not None
            else None
        ),
    }
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(dst)
    return dst


def load_checkpoint(
    path: Path, *, device: str | torch.device = "cpu"
) -> tuple[VolumetricGaussianHead, ExpressionResponse | None, dict[str, Any]]:
    """Load a native `gaussian-head.checkpoint/1` `.pt` file onto CPU or CUDA."""
    dev = torch.device(device)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != "gaussian-head.checkpoint/1":
        raise ValueError(f"Unsupported checkpoint format: {ck.get('format')!r}")
    rd = ck["rig"]
    rig = GNMRig(
        V_rest=rd["V_rest"],
        F_np=rd["F"],
        B_exp=rd["B_exp"],
        W_lbs=rd["W_lbs"],
        parents=rd["parents"],
        J_rest=rd["J_rest"],
        vertex_groups=rd["vertex_groups"],
        tri_part_id=rd["tri_part"],
        mirror_indices=rd.get("mirror"),
        openxr_names=rd.get("openxr_names"),
        openxr_W=rd.get("openxr_W"),
        openxr_basis_cap=rd.get("openxr_basis_cap"),
        forehead_cutoff_y_mm=rd["forehead_cutoff_y_mm"],
        forehead_band_mm=rd["forehead_band_mm"],
        cranial_cutoff_z_mm=rd["cranial_cutoff_z_mm"],
        cranial_band_mm=rd["cranial_band_mm"],
        upper_face_mode_count=rd["upper_face_mode_count"],
        attenuate_cranial=False,  # Already applied in saved B_exp.
        device=dev,
    )
    hd = ck["head"]
    head = VolumetricGaussianHead(
        rig=rig,
        x=hd["x"],
        q=hd["q"],
        s=hd["s"],
        o=hd["o"],
        sh0=hd["sh0"],
        shN=hd["shN"],
        binding=hd["binding"],
        part_id=hd["part_id"],
        parents=hd["parents"],
        eps2d=hd.get("eps2d", 0.09),
        bg_rgb=tuple(hd.get("bg", (0.149, 0.161, 0.180))),
    ).eval()

    response = None
    if ck.get("response_config") is not None and ck.get("response_state") is not None:
        cfg = ck["response_config"]
        response = ExpressionResponse(
            head,
            ranks=tuple(cfg["ranks"]),
            lock_skin_tangents=cfg.get("lock_skin_tangents", True),
            with_cornea=cfg.get("with_cornea", True),
            with_finish=cfg.get("with_finish", False),
            with_strain=cfg.get("with_strain", False),
        ).eval()
        missing, unexpected = response.load_state_dict(ck["response_state"], strict=False)
        bad_missing = [k for k in missing if not k.startswith("head.")]
        if bad_missing or unexpected:
            raise ValueError(f"Checkpoint state mismatch: missing={bad_missing}, unexpected={unexpected}")
    return head, response, ck.get("meta", {})


class InferenceEngine:
    """Fast live inference surface with optional CUDA Graph capture and eager parity check."""

    def __init__(
        self,
        head: VolumetricGaussianHead,
        response: ExpressionResponse | None = None,
        *,
        use_cuda_graph: bool = True,
    ) -> None:
        self.head = head.eval()
        self.response = response.eval() if response is not None else None
        self.device = head.x.device
        self._graph: Any = None
        self._buf_e = torch.zeros(head.rig.expr_dim, dtype=torch.float32, device=self.device)
        self._buf_g = torch.zeros(2, dtype=torch.float32, device=self.device)
        self._buf_W = torch.eye(4, dtype=torch.float32, device=self.device)
        self._cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_cuda_graph and self.device.type == "cuda":
            self._capture_graph()

    @torch.no_grad()
    def _eval_raw(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.response is not None:
            ev, _ = self.response.forward_field(e, g, W)
        else:
            ev = self.head.forward_field(e, g, W)
        return ev.positions, ev.covariances, ev.opacities, ev.colors

    @torch.no_grad()
    def _capture_graph(self) -> None:  # pragma: no cover - CUDA-only
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._eval_raw(self._buf_e, self._buf_g, self._buf_W)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._cached = self._eval_raw(self._buf_e, self._buf_g, self._buf_W)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        # Verify CUDA Graph vs eager parity.
        graph.replay()
        eager = self._eval_raw(self._buf_e, self._buf_g, self._buf_W)
        assert self._cached is not None
        max_err = max(float((a - b).abs().max().item()) for a, b in zip(self._cached, eager))
        if max_err >= 1e-3:
            raise RuntimeError(f"CUDA Graph vs eager parity drift too large: {max_err}")
        self._graph = graph

    @torch.no_grad()
    def render(
        self,
        expr: np.ndarray | torch.Tensor,
        gaze_deg: np.ndarray | torch.Tensor,
        W: np.ndarray | torch.Tensor,
        K: np.ndarray | torch.Tensor,
        *,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Render a single uint8 (H, W, 3) RGB frame cleanly."""
        e_t = torch.as_tensor(expr, dtype=torch.float32, device=self.device)
        g_t = torch.as_tensor(gaze_deg, dtype=torch.float32, device=self.device)
        W_t = torch.as_tensor(W, dtype=torch.float32, device=self.device)
        K_t = torch.as_tensor(K, dtype=torch.float32, device=self.device)

        if self._graph is not None and self._cached is not None:
            self._buf_e.copy_(e_t)
            self._buf_g.copy_(g_t)
            self._buf_W.copy_(W_t)
            self._graph.replay()
            x, cov, o, c = self._cached
            ev = EvaluatedField(x, cov, o, c, self.head.eye3, self.head.eye3, self.head.rig.V_rest, e_t, e_t)
        else:
            if self.response is not None:
                ev, _ = self.response.forward_field(e_t, g_t, W_t)
            else:
                ev = self.head.forward_field(e_t, g_t, W_t)

        rgb, _, _ = rasterize_gaussians(
            ev, W_t, K_t, width=width, height=height, background=self.head.bg, eps2d=self.head.eps2d
        )
        return (rgb.clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()

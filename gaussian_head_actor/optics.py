"""Differentiable PyTorch meridional Snell corneal refraction and wet ocular optics (mm).

Operates strictly on real photographed ocular Gaussians (PART_EYE_INNER), never replacing
photographed eyes with synthetic procedural spheres or painted catchlights:
- Back-projects observed frontal apparent iris/pupil splats into physical anterior-chamber
  space (`backproject_in_cornea`) with exact 3x3 Jacobian.
- Traces physical material points through the curved air/tear corneal boundary (eta ~= 1.336)
  to a finite-distance camera pinhole via stationary optical length (`trace_corneal_bundle`),
  carrying the exact analytical 3x3 Jacobian into 3D Gaussian covariances.
- `CornealLens(nn.Module)` provides learnable per-eye corneal curvature/chamber calibration,
  material-frame ocular refinement, and view-dependent iris photometry with smooth grazing
  and caustic fallback.
- Includes differentiable analytical eyelid-margin cast-shadow AO and world-locked
  spherical-Gaussian wet corneal specular reflections.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rig import CORNEAL_APEX_INDEX, LIMBUS_POINT_INDEX, SCLERA_SIDE_INDICES, smoothstep


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1, keepdim=True)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.square().sum(dim=-1, keepdim=True).clamp_min(1e-14).sqrt()


def _outer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a.unsqueeze(-1) * b.unsqueeze(-2)


def decompose_meridian(
    axis: torch.Tensor, points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split sphere-relative points into axial depth z, radial distance r, and unit tangent t."""
    z = _dot(axis, points)
    u = points - z * axis
    r = _norm(u)
    return z, r, u / r


def _meridional_optics(
    theta: torch.Tensor,
    b: torch.Tensor,
    d: torch.Tensor,
    R: torch.Tensor,
    index: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Meridional Snell ray intersection radius and d(radius)/d(theta) holding b constant."""
    st = theta.sin()
    ct = theta.cos()
    length = ((d - R * ct).square() + (R * st).square()).sqrt()
    m = d / (index * length)
    sin_beta = m * st
    cos_beta = (1.0 - sin_beta.square()).clamp_min(1e-6).sqrt()
    beta_prime = m * (ct - d * R * st.square() / length.square()) / cos_beta
    sn = st * cos_beta - ct * sin_beta
    cs = ct * cos_beta + st * sin_beta
    tan_g = sn / cs.clamp_min(1e-5)
    h = R * ct - b
    rad = R * st - h * tan_g
    slope = R * (ct + st * tan_g) - h * (1.0 + tan_g.square()) * (1.0 - beta_prime)
    return rad, slope, tan_g, st, ct


def backproject_in_cornea(
    apparent_rel: torch.Tensor,
    optical_axis: torch.Tensor,
    cornea_radius: torch.Tensor,
    ior: torch.Tensor | float,
    physical_depth: torch.Tensor,
    axial_deriv: float = 0.24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Back-project frontal apparent eye-splat coordinates into physical anterior-chamber space."""
    eye3 = torch.eye(3, device=apparent_rel.device, dtype=apparent_rel.dtype)
    _, r, t = decompose_meridian(optical_axis, apparent_rel)
    st = (r / cornea_radius).clamp(0.0, 0.983)
    ct = (1.0 - st.square()).sqrt()
    sb = st / ior
    cb = (1.0 - sb.square()).sqrt()
    tan_g = (st * cb - ct * sb) / (ct * cb + st * sb)
    h = cornea_radius * ct - physical_depth
    k = 1.0 - ct / (ior * cb)
    a = r - h * tan_g
    da = 1.0 + st * tan_g / ct - h * (1.0 + tan_g.square()) * k / (cornea_radius * ct)
    perp = eye3 - _outer(optical_axis, optical_axis) - _outer(t, t)
    J = (
        _outer(t, t * da + optical_axis * (axial_deriv * tan_g))
        + _outer(optical_axis, optical_axis * axial_deriv)
        + perp * (a / r).unsqueeze(-1)
    )
    return optical_axis * physical_depth + t * a, J


def trace_corneal_bundle(
    material_rel: torch.Tensor,
    view_dir: torch.Tensor,
    cam_dist: torch.Tensor,
    cornea_radius: torch.Tensor,
    ior: torch.Tensor | float = 1.336,
    *,
    depth_mix: torch.Tensor | float = 0.38,
    iterations: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Trace physical iris/pupil points to a finite-distance pinhole at view_dir * cam_dist.

    Returns (virtual_pos, J, normal, slope, transverse_residual).
    """
    eye3 = torch.eye(3, device=material_rel.device, dtype=material_rel.dtype)
    b, a, t = decompose_meridian(view_dir, material_rel)
    theta = (
        (a / ((cornea_radius + (ior - 1.0) * b) / ior).clamp_min(0.5))
        .clamp(0.0, 0.967)
        .asin()
    )
    for _ in range(iterations):
        pred, slope, _, _, _ = _meridional_optics(theta, b, cam_dist, cornea_radius, ior)
        theta = (theta - (pred - a) / slope.clamp_min(0.32)).clamp(0.0, 1.48)
    pred, slope, tan_g, st, ct = _meridional_optics(theta, b, cam_dist, cornea_radius, ior)

    grad = (t - tan_g * view_dir) / slope.clamp_min(0.32)
    u = cornea_radius * st
    w = cornea_radius * ct
    bp = b + depth_mix * (w - b)
    ratio = (cam_dist - bp) / (cam_dist - w)
    ap = u * ratio

    db = (1.0 - depth_mix) * view_dir - (depth_mix * u) * grad
    da = w * ratio * grad - u / (cam_dist - w) * (db + u * ratio * grad)
    J = (
        _outer(view_dir, db)
        + _outer(t, da)
        + (eye3 - _outer(view_dir, view_dir) - _outer(t, t)) * (ap / a).unsqueeze(-1)
    )
    virtual_pos = t * ap + view_dir * bp
    normal = view_dir * ct + t * st
    return virtual_pos, J, normal, slope, (pred - a).abs()


def refract_ocular_gaussians(
    positions: torch.Tensor,
    covariances: torch.Tensor,
    cornea_center: torch.Tensor,
    optical_axis: torch.Tensor,
    camera_pos: torch.Tensor,
    *,
    cornea_radius_mm: float = 7.8,
    ior: float = 1.336,
    limbus_cos: float = 0.65,
    iris_radius_mm: float = 6.15,
    depth_mix: float = 0.46,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stateless refraction of real eye Gaussians behind a curved anterior corneal cap."""
    C = cornea_center.reshape(1, 3)
    n = F.normalize(optical_axis.reshape(1, 3), dim=-1, eps=1e-8)
    cam = camera_pos.reshape(1, 3)

    rel = positions - C
    axis_z, rad, _ = decompose_meridian(n, rel)
    inside = smoothstep((iris_radius_mm - rad) / 1.62) * smoothstep(
        (axis_z - (cornea_radius_mm - 3.6)) / 1.8
    )

    R_arr = positions.new_full((len(positions), 1), cornea_radius_mm)
    depth = R_arr - 2.53 + 0.24 * (axis_z - R_arr + 1.41)
    material, J_back = backproject_in_cornea(rel, n, R_arr, ior, depth, axial_deriv=0.24)

    cam_vec = cam - C
    dist = _norm(cam_vec).expand(len(positions), 1)
    view = (cam_vec / _norm(cam_vec)).expand(len(positions), 3)

    virt, J_fwd, surf_n, slope, miss = trace_corneal_bundle(
        material, view, dist, R_arr, ior, depth_mix=depth_mix
    )
    trust = (
        smoothstep((_dot(surf_n, n) - limbus_cos + 0.17) / 0.16)
        * smoothstep((slope - 0.36) / 1.45)
        * smoothstep((1.45 - miss) / 1.4)
        * smoothstep((_dot(view, n) + 0.05) / 0.39)
    )
    mix = inside * trust
    eye3 = torch.eye(3, device=positions.device, dtype=positions.dtype)
    E = torch.lerp(eye3, J_fwd @ J_back, mix[:, :, None])
    S_out = E @ covariances @ E.transpose(-1, -2)
    X_out = torch.lerp(positions, C + virt, mix)
    return X_out, S_out, mix[:, 0]


def eyelid_margin_ao(
    eye_positions: torch.Tensor,
    upper_lid_y_mm: torch.Tensor | float,
    lower_lid_y_mm: torch.Tensor | float,
    *,
    upper_falloff_mm: float = 3.2,
    lower_falloff_mm: float = 1.6,
    min_ao: float = 0.42,
) -> torch.Tensor:
    """Analytical cast-shadow ambient occlusion on wet sclera/iris near eyelid margins."""
    y = eye_positions[:, 1]
    dist_upper = (y - upper_lid_y_mm).clamp_min(0.0)
    dist_lower = (lower_lid_y_mm - y).clamp_min(0.0)
    occ_u = torch.exp(-dist_upper / max(upper_falloff_mm, 1e-4))
    occ_l = 0.45 * torch.exp(-dist_lower / max(lower_falloff_mm, 1e-4))
    return 1.0 - (1.0 - min_ao) * (occ_u + occ_l).clamp(0.0, 1.0)


def corneal_specular_lobe(
    normals: torch.Tensor,
    view_dirs: torch.Tensor,
    light_dir: torch.Tensor,
    *,
    sharpness: float = 180.0,
    intensity: float = 0.85,
) -> torch.Tensor:
    """World-locked spherical-Gaussian wet corneal catchlight with Schlick tear-film Fresnel."""
    N = F.normalize(normals, dim=-1, eps=1e-8)
    V = F.normalize(view_dirs, dim=-1, eps=1e-8)
    L = F.normalize(light_dir.reshape(1, 3), dim=-1, eps=1e-8)
    H = F.normalize(V + L, dim=-1, eps=1e-8)
    ndoth = _dot(N, H).clamp(0.0, 1.0)
    ndotl = _dot(N, L).clamp(0.0, 1.0)
    vdoth = _dot(V, H).clamp(0.0, 1.0)
    fresnel = 0.025 + 0.975 * (1.0 - vdoth).pow(5)
    lobe = torch.exp(sharpness * (ndoth - 1.0))
    return (intensity * fresnel * lobe * (ndotl > 0.0).to(N.dtype))[:, 0]


class CornealLens(nn.Module):
    """Differentiable ocular refraction & photometry module operating on real eye Gaussians.

    Implements physically based ocular refraction and specular shading:
    - Anchors per-eye corneal geometry to GNM's sclera side markers, corneal apex, and limbus.
    - Learns bounded per-eye curvature/chamber-depth calibration, local ocular material-frame
      corrections, and view/gaze-conditioned iris illumination (zero frame-ID overfitting).
    - Refracts only iris/pupil splats behind the anterior limbus cap via `trace_corneal_bundle`
      with exact anisotropic covariance transport.
    """

    def __init__(
        self,
        rig: Any,
        eye_right_idx: torch.Tensor,
        eye_left_idx: torch.Tensor,
        rest_positions: torch.Tensor,
    ) -> None:
        super().__init__()
        dev = rest_positions.device
        globe = torch.cat([eye_right_idx, eye_left_idx], dim=0)
        self.split = int(len(eye_right_idx))
        self.register_buffer("idx", globe)
        eye_side = torch.cat(
            [
                torch.zeros(len(eye_right_idx), dtype=torch.long, device=dev),
                torch.ones(len(eye_left_idx), dtype=torch.long, device=dev),
            ],
            dim=0,
        )
        self.register_buffer("eye", eye_side)

        if rig.has_gnm_eye_markers:
            names = ("right", "left")
            sclera = torch.tensor([SCLERA_SIDE_INDICES[n] for n in names], dtype=torch.long, device=dev)
            apex = torch.tensor([CORNEAL_APEX_INDEX[n] for n in names], dtype=torch.long, device=dev)
            limbus = torch.tensor([LIMBUS_POINT_INDEX[n] for n in names], dtype=torch.long, device=dev)
            V0 = rig.V_rest
            c0 = V0[sclera].mean(dim=1)
            n0 = F.normalize(V0[apex] - c0, dim=-1, eps=1e-8)
            r_cor = torch.full((2, 1), 7.8, dtype=torch.float32, device=dev)
            C0 = V0[apex] - n0 * r_cor
            limb_cos = ((F.normalize(V0[limbus] - C0, dim=-1, eps=1e-8)) * n0).sum(dim=-1, keepdim=True)
            self.use_gnm_markers = True
            self.register_buffer("sclera_idx", sclera)
            self.register_buffer("apex_idx", apex)
        else:
            # Generic fallback centers for synthetic/non-GNM rigs.
            self.use_gnm_markers = False
            c_r = rest_positions[eye_right_idx].mean(dim=0) if len(eye_right_idx) else rest_positions.new_tensor([-30.0, 0.0, -45.0])
            c_l = rest_positions[eye_left_idx].mean(dim=0) if len(eye_left_idx) else rest_positions.new_tensor([30.0, 0.0, -45.0])
            c0 = torch.stack([c_r, c_l], dim=0)
            n0 = rest_positions.new_tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
            r_cor = torch.full((2, 1), 7.8, dtype=torch.float32, device=dev)
            # Place corneal sphere center ~5.3 mm behind anterior iris splats so axis_z ~= 5.3 mm.
            C0 = c0 - n0 * 5.3
            limb_cos = torch.full((2, 1), 0.65, dtype=torch.float32, device=dev)
            self.register_buffer("fallback_center", C0)
            self.register_buffer("fallback_axis", n0)

        self.register_buffer("R_base", r_cor)
        self.register_buffer("limbus_cos", limb_cos)
        self.register_buffer("eye3", torch.eye(3, dtype=torch.float32, device=dev))
        self.register_buffer("axisp", torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=dev))
        self.register_buffer("bent", torch.tensor([0.95, 1.0, 1.08], device=dev))
        self.register_buffer("sym", torch.tensor([[-1.0], [1.0]], device=dev))

        if len(globe) > 0:
            axis = n0[eye_side]
            z, rad, _ = decompose_meridian(axis, rest_positions[globe] - C0[eye_side])
            q = smoothstep((6.15 - rad) / 1.62) * smoothstep((z - (r_cor[eye_side] - 3.6)) / 1.8)
            center = (q[:, 0] > 1e-4).nonzero().flatten()
            self.register_buffer("center", center)
            self.register_buffer("fraction", q[center])
            self.register_buffer("side", eye_side[center])
        else:
            self.register_buffer("center", torch.empty(0, dtype=torch.long, device=dev))
            self.register_buffer("fraction", torch.empty((0, 1), dtype=torch.float32, device=dev))
            self.register_buffer("side", torch.empty(0, dtype=torch.long, device=dev))

        # Exact-zero-at-init learnable parameters.
        self.curvature = nn.Parameter(torch.zeros((2, 3), dtype=torch.float32, device=dev))
        self.ocular = nn.Parameter(torch.zeros((len(globe), 9), dtype=torch.float32, device=dev))
        self.adapt = nn.Sequential(
            nn.Linear(10, 40, device=dev),
            nn.SiLU(),
            nn.Linear(40, 12, device=dev),
            nn.Tanh(),
        )
        self.gain = nn.Parameter(torch.zeros((12, len(globe)), dtype=torch.float32, device=dev))

    def forward(
        self,
        x: torch.Tensor,
        cov: torch.Tensor,
        o: torch.Tensor,
        c: torch.Tensor,
        V: torch.Tensor,
        W: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        if len(self.idx) == 0:
            return (x, cov, o, c), x.new_zeros(())

        if self.use_gnm_markers:
            center = V[self.sclera_idx].mean(dim=1)
            n = F.normalize(V[self.apex_idx] - center, dim=-1, eps=1e-8)
            apex_pos = V[self.apex_idx]
        else:
            center = self.fallback_center
            n = self.fallback_axis
            apex_pos = center + n * self.R_base

        axis = F.normalize(torch.linalg.cross(n, self.axisp, dim=-1), dim=-1, eps=1e-8)
        second = torch.linalg.cross(axis, n, dim=-1)
        local = torch.stack([axis, second, n], dim=-1)
        cam = -(W[:3, :3].T @ W[:3, 3])
        calibration = self.curvature.tanh()
        radius = self.R_base + 0.62 * calibration[:, 0:1]
        C = apex_pos - n * radius
        view = F.normalize(cam - C, dim=-1, eps=1e-8)
        D = _norm(cam - C)

        feats = torch.cat([n, view, view * n, self.sym], dim=-1)
        ac = self.adapt(feats) @ self.gain
        illum = torch.cat([ac[0, : self.split], ac[1, self.split :]], dim=0)[:, None]
        gain = 0.29 * torch.tanh(illum)

        ix = self.idx
        eye = self.eye
        y = self.ocular.tanh()
        X = x[ix] + 0.39 * (local[eye] @ y[:, :3, None]).squeeze(-1)
        S = cov[ix] * torch.exp(0.73 * y[:, 3:4, None])
        opacity = torch.sigmoid(torch.logit(o[ix].clamp(1e-5, 1.0 - 1e-5)) + 2.6 * y[:, 4])
        tone = 0.52 * y[:, 5:6] + 0.14 * y[:, 6:9]
        L = (c[ix] + tone + gain * self.bent).clamp(0.0, 1.5)

        if len(self.center) > 0:
            q = self.center
            s = self.side
            N = n[s]
            R = radius[s]
            incident = view[s]
            dist = D[s]
            rel = X[q] - C[s]
            axis_z = _dot(rel, N)
            eta = 1.336
            depth = R - (2.53 + 0.48 * calibration[s, 1:2]) + 0.24 * (axis_z - R + 1.41)
            material, J_back = backproject_in_cornea(rel, N, R, eta, depth, axial_deriv=0.24)
            ref = 0.46 + 0.16 * calibration[s, 2:3]
            Y, J_fwd, surf_n, slope, miss = trace_corneal_bundle(
                material, incident, dist, R, eta, depth_mix=ref
            )
            trust = (
                smoothstep((_dot(surf_n, N) - self.limbus_cos[s] + 0.17) / 0.16)
                * smoothstep((slope - 0.36) / 1.45)
                * smoothstep((1.45 - miss) / 1.4)
                * smoothstep((_dot(incident, N) + 0.05) / 0.39)
            )
            mix = self.fraction * trust
            E = torch.lerp(self.eye3, J_fwd @ J_back, mix[:, :, None])
            S = S.index_copy(0, q, E @ S[q] @ E.transpose(-1, -2))
            X = X.index_copy(0, q, torch.lerp(X[q], C[s] + Y, mix))

        penalty = (
            0.00051 * y.square().mean()
            + 0.00028 * self.gain.square().mean()
            + 0.00017 * calibration.square().mean()
        )
        return (
            x.index_copy(0, ix, X),
            cov.index_copy(0, ix, S),
            o.index_copy(0, ix, opacity),
            c.index_copy(0, ix, L),
        ), penalty

    def param_groups(self) -> list[tuple[list[nn.Parameter], float]]:
        return [
            ([self.ocular], 0.012),
            ([self.gain], 0.006),
            ([self.curvature], 0.0042),
            (list(self.adapt.parameters()), 0.002),
        ]

"""Trainable surface chart for a volumetric parent. Full hair covariance is kept in field.npz."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from scipy.spatial import cKDTree

from scipy.spatial.transform import Rotation
from ..volumetric.base_rig import (
    OfficialGNMRig, quat_to_rotmat,rotmat_to_quat,polar_decompose_3x3, BaseAvatarState, rodrigues, so3_log,
    PART_SKIN, PART_HAIR, PART_LID_UPPER, PART_LID_LOWER,
    PART_LIP_UPPER, PART_LIP_LOWER, PART_EYE_INNER, PART_CORNEA,
    PART_TEETH_UPPER, PART_TEETH_LOWER
)

BG_RGB = np.array([38.0, 41.0, 46.0], dtype=np.float32) / 255.0

# GeoAvatar (ICCV 2025) regional regularization table (in k_f units)
REG_EPS_POS = torch.tensor([
    0.85,  # 0 SKIN
    6.00,  # 1 HAIR (unconstrained wisps)
    0.35,  # 2 LID_UPPER
    0.35,  # 3 LID_LOWER
    0.35,  # 4 LIP_UPPER
    0.35,  # 5 LIP_LOWER
    0.15,  # 6 EYE_INNER
    0.10,  # 7 CORNEA
    0.45,  # 8 MOUTH_SOCK
    0.25,  # 9 TEETH_UPPER
    0.25,  # 10 TEETH_LOWER
    0.55,  # 11 TONGUE
    4.00,  # 12 LASH
], dtype=torch.float32)

REG_EPS_SCALE = torch.tensor([
    0.65, 1.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.55, 0.60, 0.45, 0.45, 0.60, 1.00
], dtype=torch.float32)

REG_LAM_POS = torch.tensor([
    0.015, 0.001, 0.05, 0.05, 0.05, 0.05, 0.10, 0.10, 0.03, 0.08, 0.08, 0.02, 0.002
], dtype=torch.float32)

# Surface mask M_surf: 1.0 for tight 2DGS surfaces, 0.0 for volumetric hair/cornea/lashes
PART_IS_SURF = torch.tensor([
    1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0
], dtype=torch.float32)

MAX_WORLD_SCALE_MM = torch.tensor([
    1.25,   # 0 SKIN (Step-0 p50=0.43, p99=0.75 mm)
    12.50,  # 1 HAIR (static volumetric wisps preserved untouched)
    0.95,
    0.95,
    1.00,
    1.00,
    1.25,
    1.45,
    1.80,
    1.35,
    1.35,
    1.45,
    1.20,   # 12 LASH
], dtype=torch.float32)

MAX_DEFORM_SCALE_MM = torch.tensor([
    1.55,   # 0 SKIN
    12.50,  # 1 HAIR (rigid head-bone, zero expression stretch)
    1.15,   # 2 LID_UPPER
    1.15,   # 3 LID_LOWER
    1.45,   # 4 LIP_UPPER
    1.45,   # 5 LIP_LOWER
    1.35,   # 6 EYE_INNER
    1.55,   # 7 CORNEA
    2.00,
    1.45,   # 9 TEETH_UPPER
    1.45,   # 10 TEETH_LOWER
    1.75,   # 11 TONGUE
    1.35,   # 12 LASH
], dtype=torch.float32)

def deform_2d_surfels_exact(J_b: torch.Tensor, p_local_world: torch.Tensor, T_def: torch.Tensor,
                            R_c_splat: torch.Tensor, s_uv: torch.Tensor,
                            s_cap_def: torch.Tensor = None):
    """
    Exact SurFhead 2D surfel deformation under affine Jacobian J_b:
    - Center: T_def + J_b @ p_local_world
    - Normal: normalize(J_b^{-T} n_c)
    - Tangent axes & scales: closed-form 2x2 metric diagonalization matching J_b Sigma_c J_b^T,
      plus stretch-ratio & world-scale clamping
      and exact tangential compression strain eps_comp for analytical wrinkle shading.
    """
    means = T_def + torch.einsum('nij,nj->ni', J_b, p_local_world)
    t_u_c, t_v_c, n_c = R_c_splat.unbind(-1)
    a = torch.einsum('nij,nj->ni', J_b, t_u_c * s_uv[:, 0:1])
    b = torch.einsum('nij,nj->ni', J_b, t_v_c * s_uv[:, 1:2])

    n_def = F_nn.normalize(torch.linalg.cross(a, b, dim=-1), dim=-1, eps=1e-8)

    g11 = (a * a).sum(dim=-1)
    g22 = (b * b).sum(dim=-1)
    g12 = (a * b).sum(dim=-1)
    delta = torch.sqrt((g11 - g22).square() + 4.0 * g12.square() + 1e-12)
    s_u_raw = torch.sqrt((0.5 * (g11 + g22 + delta)).clamp_min(1e-8))
    s_v_raw = torch.sqrt((0.5 * (g11 + g22 - delta)).clamp_min(1e-8))

    # Tangential compression strain eps_comp in [0, 0.75] for sharp analytical wrinkle AO
    s_min_c = torch.minimum(s_uv[:, 0], s_uv[:, 1]).clamp_min(1e-5)
    eps_comp = F_nn.relu(1.0 - s_v_raw / s_min_c).clamp(0.0, 0.75)

    s_max_c = torch.maximum(s_uv[:, 0], s_uv[:, 1]).clamp_min(1e-5)
    s_u = s_u_raw.clamp(s_min_c * 0.45, s_max_c * 2.2)
    s_v = s_v_raw.clamp(s_min_c * 0.45, s_max_c * 2.2)
    if s_cap_def is not None:
        s_u = torch.minimum(s_u, s_cap_def)
        s_v = torch.minimum(s_v, s_cap_def)

    # A circular footprint has no distinguished tangent direction.
    # atan2(0,0) would poison gradients on freshly seeded circular splats.
    isotropic = ((g11 - g22).square() + 4*g12.square()) < 1e-12
    psi = 0.5 * torch.atan2(torch.where(isotropic,0.,2.0*g12), torch.where(isotropic,1.,g11-g22))
    t_u = F_nn.normalize(torch.cos(psi)[:, None] * a + torch.sin(psi)[:, None] * b, dim=-1, eps=1e-8)
    t_v = F_nn.normalize(torch.linalg.cross(n_def, t_u, dim=-1), dim=-1, eps=1e-8)
    R_def = torch.stack([t_u, t_v, n_def], dim=-1)
    quats = rotmat_to_quat(R_def)
    # 3rd scale component is ignored by 2DGS; keep constant tiny positive
    scales = torch.stack([s_u, s_v, torch.full_like(s_u, 1e-4)], dim=-1)
    return means, quats, scales, n_def, eps_comp

class SurfHeadAvatar(nn.Module):
    """Jointly optimize triangle-local parameters and optical constants."""
    _lid_ao_side = BaseAvatarState._lid_ao_side
    _corneal_refraction_shift = BaseAvatarState._corneal_refraction_shift

    def __init__(self, rig: OfficialGNMRig, field, *, volumetric=False):
        super().__init__()
        self.volumetric = volumetric
        self.rig = rig
        dev = rig.device

        n_dyn = int(field['count'])
        n_tot = len(field['x'])
        kd = field['kind']

        x_np = field['x'].copy().astype(np.float32)
        q_np = field['q'].copy().astype(np.float32)
        s_np = field['s'].copy().astype(np.float32)
        o_np = field['o'].copy().astype(np.float32)
        c_np = field['c'].copy().astype(np.float32)
        H_np = field['H'].copy().astype(np.float32)
        face_np = field['face'].copy().astype(np.int64)
        # Re-bind static hair/ears [n_dyn:] to nearest skin_exterior/ears triangle so hair tracks head/neck LBS cleanly
        V_rest = rig.V_rest_np
        F_np = rig.F_np
        tri_c = V_rest[F_np].mean(1)
        hair_face_ids = np.flatnonzero((rig.tri_part_np == PART_SKIN) | (rig.tri_part_np == PART_HAIR))
        _, nn_idx = cKDTree(tri_c[hair_face_ids]).query(x_np[n_dyn:])
        face_np[n_dyn:] = hair_face_ids[nn_idx]

        # Assign exact anatomical part_id to every inherited splat
        keep_mask = (kd != 4)
        x_np = x_np[keep_mask]
        q_np = q_np[keep_mask]
        s_np = s_np[keep_mask]
        o_np = o_np[keep_mask]
        c_np = c_np[keep_mask]
        H_np = H_np[keep_mask]
        face_np = face_np[keep_mask]
        kd_kept = kd[keep_mask]
        is_hair_static = np.arange(n_tot)[keep_mask] >= n_dyn

        part_np = rig.tri_part_np[face_np].copy()
        part_np[is_hair_static] = PART_HAIR
        part_np[kd_kept == 3] = PART_EYE_INNER
        # Re-anchor any kind==3 eye splat to its nearest eye_interiors triangle so eye splats always ride official eye LBS
        eye_int_faces = np.flatnonzero(rig.tri_part_np == PART_EYE_INNER)
        sel_eye = np.flatnonzero(part_np == PART_EYE_INNER)
        _, nn_e = cKDTree(tri_c[eye_int_faces]).query(x_np[sel_eye])
        face_np[sel_eye] = eye_int_faces[nn_e]

        covered_eye = np.isin(eye_int_faces, face_np[sel_eye])
        missing_eye = eye_int_faces[~covered_eye]
        eye_cols = c_np[sel_eye]
        bright_sclera = eye_cols[(eye_cols.mean(1) > 0.55) & (o_np[sel_eye] > 0.5)]
        if not len(eye_cols):
            raise ValueError('Missing photographed eye points')
        if len(bright_sclera)<20:
            bright_sclera = eye_cols[eye_cols.mean(1) >= np.quantile(eye_cols.mean(1),.8)]
        sclera_rgb = np.median(bright_sclera, axis=0)
        extra_lists = []
        if len(missing_eye) > 0:
            n_m = len(missing_eye)
            pts_m = tri_c[missing_eye]
            n_tri = rig.n_c.cpu().numpy()[missing_eye]
            k_tri = rig.k_c.cpu().numpy()[missing_eye]
            # Build orientation quaternion aligning +z with outward triangle normal
            x_ax = np.cross(np.array([[0.0, 1.0, 0.001]]), n_tri)
            x_ax /= np.maximum(1e-8, np.linalg.norm(x_ax, axis=1, keepdims=True))
            y_ax = np.cross(n_tri, x_ax)
            R_m = np.stack([x_ax, y_ax, n_tri], axis=-1)
            q_m = Rotation.from_matrix(R_m).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
            s_m = np.stack([k_tri * 0.55, k_tri * 0.55, np.full(n_m, 1e-4)], axis=-1).astype(np.float32)
            extra_lists.append((pts_m, q_m, s_m, np.full(n_m, 0.92, np.float32),
                                np.broadcast_to(sclera_rgb, (n_m, 3)).copy(), np.zeros((n_m, 15, 3), np.float32),
                                missing_eye, np.full(n_m, PART_EYE_INNER, np.int64)))

        # Populate GNM v4's exact official outer wet cornea dome (corneas.npz + anterior wet sclera_exteriors)
        cornea_faces = np.flatnonzero(rig.tri_part_np == PART_CORNEA)
        c_pts = tri_c[cornea_faces]
        side_c = (c_pts[:, 0] > 4.0).astype(int)
        eye_ctr_c = np.where(side_c[:, None] == 0, rig.J_rest_np[3], rig.J_rest_np[2])
        c_norm = c_pts - eye_ctr_c
        c_norm /= np.maximum(1e-8, np.linalg.norm(c_norm, axis=1, keepdims=True))
        if 'corneas' in rig.G:
            is_true_cornea = rig.G['corneas'][F_np[cornea_faces]].any(1)
            front_c = is_true_cornea | (c_norm[:, 2] < -0.55)
        else:
            front_c = c_norm[:, 2] < -0.25
        cornea_faces = cornea_faces[front_c]
        c_pts = c_pts[front_c]
        c_norm = c_norm[front_c]
        k_cor = rig.k_c.cpu().numpy()[cornea_faces]
        x_c = np.cross(np.array([[0.0, 1.0, 0.001]]), c_norm)
        x_c /= np.maximum(1e-8, np.linalg.norm(x_c, axis=1, keepdims=True))
        y_c = np.cross(c_norm, x_c)
        q_cor = Rotation.from_matrix(np.stack([x_c, y_c, c_norm], axis=-1)).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
        s_cor = np.stack([k_cor * 0.65, k_cor * 0.65, np.full(len(cornea_faces), 1e-4)], axis=-1).astype(np.float32)
        extra_lists.append((c_pts, q_cor, s_cor, np.full(len(cornea_faces), 0.12, np.float32),
                            np.zeros((len(cornea_faces), 3), np.float32), np.zeros((len(cornea_faces), 15, 3), np.float32),
                            cornea_faces, np.full(len(cornea_faces), PART_CORNEA, np.int64)))

        if extra_lists:
            x_np = np.concatenate([x_np] + [e[0] for e in extra_lists], axis=0)
            q_np = np.concatenate([q_np] + [e[1] for e in extra_lists], axis=0)
            s_np = np.concatenate([s_np] + [e[2] for e in extra_lists], axis=0)
            o_np = np.concatenate([o_np] + [e[3] for e in extra_lists], axis=0)
            c_np = np.concatenate([c_np] + [e[4] for e in extra_lists], axis=0)
            H_np = np.concatenate([H_np] + [e[5] for e in extra_lists], axis=0)
            face_np = np.concatenate([face_np] + [e[6] for e in extra_lists], axis=0)
            part_np = np.concatenate([part_np] + [e[7] for e in extra_lists], axis=0)

        T_c_np = rig.T_c.cpu().numpy()[face_np]
        k_c_np = rig.k_c.cpu().numpy()[face_np]
        R_c_np = rig.R_c.cpu().numpy()[face_np]  # (N, 3, 3)

        mu_local = np.einsum('nji,nj->ni', R_c_np, x_np - T_c_np) / np.maximum(1e-5, k_c_np[:, None])
        R_world_splat = Rotation.from_quat(q_np[:, [1, 2, 3, 0]]).as_matrix()
        R_local_splat = np.einsum('nji,njk->nik', R_c_np, R_world_splat)
        q_local = Rotation.from_matrix(R_local_splat).as_quat()[:, [3, 0, 1, 2]].astype(np.float32)
        # 2DGS planar scales in local k_f-normalized units (take top-2 axes for hair, XY for already-tangent skin)
        s_uv_local = np.clip(s_np[:, :2] / np.maximum(1e-5, k_c_np[:, None]), 0.015, 6.0)
        log_s_local = np.log(s_uv_local).astype(np.float32)
        op_logit = np.log(np.clip(o_np, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(o_np, 1e-4, 1.0 - 1e-4))).astype(np.float32)

        C0 = 0.28209479177387814
        sh0 = (c_np / C0)[:, None, :].astype(np.float32)

        # Learnable Gaussian parameters
        self.mu_local = nn.Parameter(torch.as_tensor(mu_local, dtype=torch.float32, device=dev))
        self.q_local = nn.Parameter(torch.as_tensor(q_local, dtype=torch.float32, device=dev))
        self.log_s_local = nn.Parameter(torch.as_tensor(log_s_local, dtype=torch.float32, device=dev))  # (N, 2)
        self.op_logit = nn.Parameter(torch.as_tensor(op_logit, dtype=torch.float32, device=dev))
        self.sh0 = nn.Parameter(torch.as_tensor(sh0, dtype=torch.float32, device=dev))
        self.shN = nn.Parameter(torch.as_tensor(H_np, dtype=torch.float32, device=dev))

        # Non-learnable topology buffers (updated cleanly by binding-inherited densification)
        self.register_buffer('binding', torch.as_tensor(face_np, dtype=torch.long, device=dev))
        self.register_buffer('part_id', torch.as_tensor(part_np, dtype=torch.long, device=dev))
        self.register_buffer('vis_ema', torch.zeros(len(face_np), dtype=torch.float32, device=dev))
        self.register_buffer('bg', torch.as_tensor(BG_RGB, dtype=torch.float32, device=dev))
        self.register_buffer('eps_pos_tbl', REG_EPS_POS.to(dev))
        self.register_buffer('eps_scale_tbl', REG_EPS_SCALE.to(dev))
        self.register_buffer('lam_pos_tbl', REG_LAM_POS.to(dev))
        self.register_buffer('is_surf_tbl', PART_IS_SURF.to(dev))
        self.register_buffer('max_scale_tbl', MAX_WORLD_SCALE_MM.to(dev))
        self.register_buffer('max_def_scale_tbl', MAX_DEFORM_SCALE_MM.to(dev), persistent=False)
        self.register_buffer('sclera_target', torch.as_tensor(sclera_rgb, dtype=torch.float32, device=dev))
        self.register_buffer('mu_init', self.mu_local.detach().clone())
        self.register_buffer('ls_init', self.log_s_local.detach().clone())
        self.register_buffer('sh0_init', self.sh0.detach().clone())

        # SurFhead JBS 1-ring neighbor blend logit (initialized w_self ~ 0.85)
        self.jbs_self_logit = nn.Parameter(torch.tensor(2.2, dtype=torch.float32, device=dev))

        # World-locked Spherical Gaussian wet corneal specular lobes (K_SG = 4, Fresnel F0 = 0.025)
        # Studio overhead/frontal softbox directions in capture coords (+X right, +Y down, -Z forward)
        init_dirs = np.array([
            [-0.25, -0.35, -0.90],
            [ 0.25, -0.35, -0.90],
            [ 0.00, -0.55, -0.83],
            [ 0.00,  0.10, -0.99],
        ], dtype=np.float32)
        init_dirs /= np.linalg.norm(init_dirs, axis=1, keepdims=True)
        self.sg_dirs = nn.Parameter(torch.as_tensor(init_dirs, dtype=torch.float32, device=dev))
        self.sg_log_amp = nn.Parameter(torch.full((4, 3), -1.2, dtype=torch.float32, device=dev))
        self.sg_log_sharp = nn.Parameter(torch.tensor([4.8, 4.8, 3.6, 5.5], dtype=torch.float32, device=dev))

        # Analytical eyelid-margin clearance Lid AO parameters (gentle initial shadow band)
        self.lid_ao_w = nn.Parameter(torch.tensor([-1.1, -2.0], dtype=torch.float32, device=dev))
        self.lid_ao_log_sig = nn.Parameter(torch.tensor([0.5, 0.3], dtype=torch.float32, device=dev))  # ~1.6mm, ~1.3mm

        if self.volumetric:
            # The attached free-space population is fixed throughout growth.
            self.register_buffer('free_scales', torch.as_tensor(s_np[part_np == PART_HAIR],
                                  dtype=torch.float32, device=dev), persistent=False)
        self.rebuild_index_buffers()
        print(f'SurfHeadAvatar initialized: N={len(face_np)} splats '
              f'(skin={(part_np==PART_SKIN).sum()}, hair={(part_np==PART_HAIR).sum()}, '
              f'eye_in={(part_np==PART_EYE_INNER).sum()}, cornea={(part_np==PART_CORNEA).sum()}, '
              f'lids={((part_np==PART_LID_UPPER)|(part_np==PART_LID_LOWER)).sum()}, '
              f'lips={((part_np==PART_LIP_UPPER)|(part_np==PART_LIP_LOWER)).sum()}, '
              f'teeth={((part_np==PART_TEETH_UPPER)|(part_np==PART_TEETH_LOWER)).sum()})')

    def rebuild_index_buffers(self):
        """Precompute static LongTensor indices for rigid hair, dynamic face, inner eyes & cornea (zero runtime syncs)."""
        eye_idx = torch.nonzero(self.part_id == PART_EYE_INNER, as_tuple=False).reshape(-1)
        if self.volumetric:
            free = torch.nonzero(self.part_id == PART_HAIR, as_tuple=False).reshape(-1)
            self.register_buffer('free_idx', free.contiguous(), persistent=False)
        tri_c_x = self.rig.T_c[self.binding[eye_idx], 0]
        self.register_buffer('eye_right_idx', eye_idx[tri_c_x <= 4.0].contiguous(), persistent=False)
        self.register_buffer('eye_left_idx', eye_idx[tri_c_x > 4.0].contiguous(), persistent=False)
        self.register_buffer(
            'cornea_idx',
            torch.nonzero(self.part_id == PART_CORNEA, as_tuple=False).reshape(-1).contiguous(),
            persistent=False,
        )
        # 4-Zone Rigid Hair Binding: ALL PART_HAIR splats + dark upper-forehead bangs wisps (y < -36mm, lum < 0.22)
        with torch.no_grad():
            b = self.binding
            x_rest = self.rig.T_c[b] + torch.einsum('nij,nj->ni', self.rig.R_c[b], self.mu_local * self.rig.k_c[b][:, None])
            dc_lum = (0.28209479177387814 * self.sh0[:, 0]).mean(dim=-1)
            is_bangs_wisp = (self.part_id == PART_SKIN) & ((x_rest[:, 1] < -45.) | ((x_rest[:, 1] < -36.) & (dc_lum < .40)))
            is_rigid_hair = (self.part_id == PART_HAIR) | is_bangs_wisp
            hair_idx = torch.nonzero(is_rigid_hair, as_tuple=False).reshape(-1).contiguous()
            face_idx = torch.nonzero(~is_rigid_hair, as_tuple=False).reshape(-1).contiguous()
            # Smooth lower-neck blend weight for long hair below occipital base (y > 95mm)
            t_nk = ((x_rest[hair_idx, 1] - 95.0) / 30.0).clamp(0.0, 1.0)
            hair_neck_w = (t_nk * t_nk * (3.0 - 2.0 * t_nk)).contiguous()
        self.register_buffer('hair_idx', hair_idx, persistent=False)
        self.register_buffer('face_idx', face_idx, persistent=False)
        self.register_buffer('hair_neck_w', hair_neck_w, persistent=False)
        # Ensure post-deform scale table exists even when loading older checkpoints
        if not hasattr(self, 'max_def_scale_tbl'):
            self.register_buffer('max_def_scale_tbl', MAX_DEFORM_SCALE_MM.to(self.binding.device), persistent=False)

    def compute_jbs(self, V_def: torch.Tensor):
        """Exact SurFhead Jacobian Blend Skinning (polar decomposition + same-part 1-ring blend)."""
        E_def, T_def, k_def, _ = self.rig.triangle_frames(V_def)
        J_f = E_def @ self.rig.E_c_inv  # (F, 3, 3)
        U_f, P_f = polar_decompose_3x3(J_f)
        # Same-part 1-ring blend weights (slot 0 = self, slots 1..5 = same-part neighbors)
        logits = torch.zeros_like(self.rig.nbr_mask)
        logits[:, 0] = self.jbs_self_logit
        logits = logits.masked_fill(self.rig.nbr_mask < 0.5, -1e9)
        w = torch.softmax(logits, dim=-1)  # (F, 6)

        # Blend rotations in tangent space of U_self: U_b = U_self @ exp(sum_i w_i log(U_self^T U_i))
        nbr = self.rig.nbr_idx  # (F, 6)
        U_nbr = U_f[nbr]        # (F, 6, 3, 3)
        P_nbr = P_f[nbr]        # (F, 6, 3, 3)
        dR = torch.einsum('fij,fkil->fkjl', U_f, U_nbr)  # U_self^T @ U_i
        dlog = (w[..., None] * so3_log(dR)).sum(dim=1)   # (F, 3)
        U_b = U_f @ rodrigues(dlog)
        P_b = (w[..., None, None] * P_nbr).sum(dim=1)
        J_b = U_b @ P_b
        return J_b, U_b, T_def, k_def

    def forward_field(self, expr: torch.Tensor, gaze_deg: torch.Tensor, W: torch.Tensor,
                      joint_rot: torch.Tensor = None, translation: torch.Tensor = None,
                      sh_degree: int = 3, slide_lids: bool = True, neutral_fast: bool = False,
                      deltas=None, openxr_68: torch.Tensor = None):
        """Evaluate posed 2DGS surfels + rigid head-bone hair + canonical SH + Snell cornea refraction + Lid AO + Stage 2."""
        V_def, t_world, R_world = self.rig.forward(
            expr, gaze_deg, joint_rot, translation, slide_lids=slide_lids, openxr_68=openxr_68
        )
        b = self.binding
        k_c = self.rig.k_c[b]
        R_c = self.rig.R_c[b]
        N = len(b)

        delta_reg = expr.new_tensor(0.0)
        mu_use = self.mu_local
        ls_use = self.log_s_local
        R_c_splat_base = R_c @ quat_to_rotmat(self.q_local)
        R_c_splat = R_c_splat_base
        R_drot = None
        d_rgb_dc = None
        if deltas is not None and not neutral_fast:
            e_for_deltas = self.rig.openxr_to_expr(openxr_68) if openxr_68 is not None else expr
            d_mu, d_rot, d_ls, d_rgb_dc, delta_reg = deltas.evaluate(e_for_deltas, N)
            mu_use = mu_use + d_mu
            ls_use = ls_use + d_ls
            R_drot = rodrigues(d_rot)
            R_c_splat = R_c_splat_base @ R_drot

        p_local_world = torch.einsum('nij,nj->ni', R_c, mu_use * k_c[:, None])
        s_uv_raw = ls_use.clamp(-4.5, 2.5).exp() * k_c[:, None]
        s_cap = self.max_scale_tbl[self.part_id][:, None]
        s_uv_c = torch.minimum(s_uv_raw, s_cap)

        eps_comp = None
        if neutral_fast:
            means = self.rig.T_c[b] + p_local_world
            quats = rotmat_to_quat(R_c_splat)
            scales = torch.cat([s_uv_c, torch.full_like(s_uv_c[:, :1], 1e-4)], dim=-1)
            n_def = R_c_splat[:, :, 2]
            U_splat = None
        else:
            J_b, U_b, T_def, _ = self.compute_jbs(V_def)
            f_idx = self.face_idx
            h_idx = self.hair_idx
            bf = b[f_idx]
            s_cap_def_f = self.max_def_scale_tbl[self.part_id[f_idx]]
            m_f, q_f, sc_f, n_f, ec_f = deform_2d_surfels_exact(
                J_b[bf], p_local_world[f_idx], T_def[bf], R_c_splat[f_idx], s_uv_c[f_idx],
                s_cap_def=s_cap_def_f,
            )

            bh = b[h_idx]
            x_rest_h = self.rig.T_c[bh] + p_local_world[h_idx]
            R_head = R_world[1]
            t_head = t_world[1] - R_head @ self.rig.J_rest[1]
            R_neck = R_world[0]
            t_neck = t_world[0] - R_neck @ self.rig.J_rest[0]
            wn = self.hair_neck_w[:, None]
            m_h = (1.0 - wn) * (x_rest_h @ R_head.T + t_head[None, :]) + wn * (x_rest_h @ R_neck.T + t_neck[None, :])
            R_def_h = torch.einsum('ij,njk->nik', R_head, R_c_splat[h_idx])
            q_h = rotmat_to_quat(R_def_h)
            sc_h = torch.cat([s_uv_c[h_idx], torch.full_like(s_uv_c[h_idx, :1], 1e-4)], dim=-1)
            n_h = R_def_h[:, :, 2]

            means = torch.empty((N, 3), device=V_def.device, dtype=V_def.dtype)
            means = means.index_copy(0, f_idx, m_f).index_copy(0, h_idx, m_h)
            quats = torch.empty((N, 4), device=V_def.device, dtype=V_def.dtype)
            quats = quats.index_copy(0, f_idx, q_f).index_copy(0, h_idx, q_h)
            scales = torch.empty((N, 3), device=V_def.device, dtype=V_def.dtype)
            scales = scales.index_copy(0, f_idx, sc_f).index_copy(0, h_idx, sc_h)
            n_def = torch.empty((N, 3), device=V_def.device, dtype=V_def.dtype)
            n_def = n_def.index_copy(0, f_idx, n_f).index_copy(0, h_idx, n_h)
            U_splat = torch.empty((N, 3, 3), device=V_def.device, dtype=V_def.dtype)
            U_splat = U_splat.index_copy(0, f_idx, U_b[bf]).index_copy(0, h_idx, R_head[None].expand(len(h_idx), 3, 3))
            eps_comp = torch.zeros(N, device=V_def.device, dtype=V_def.dtype).index_copy(0, f_idx, ec_f)

        opacities = self.op_logit.sigmoid()

        # Camera center in world (capture) space: W maps world->cam (x_cam = R_w x + t_w => C = -R_w^T t_w)
        cam_pos = -(W[:3, :3].T @ W[:3, 3])

        if len(self.eye_right_idx) > 0 or len(self.eye_left_idx) > 0:
            means = means.clone()
            for side_name, idx_s in (('right', self.eye_right_idx), ('left', self.eye_left_idx)):
                if len(idx_s) > 0:
                    means[idx_s] = means[idx_s] + self._corneal_refraction_shift(means[idx_s], V_def, cam_pos, side_name)

        view_dir = F_nn.normalize(means - cam_pos[None, :], dim=-1, eps=1e-8)  # cam -> splat (gsplat convention)
        local_dir = view_dir if U_splat is None else torch.einsum('nji,nj->ni', U_splat, view_dir)
        if R_drot is not None:
            v_loc = torch.einsum('nji,nj->ni', R_c_splat_base, local_dir)
            v_rot = torch.einsum('nji,nj->ni', R_drot, v_loc)
            local_dir = torch.einsum('nij,nj->ni', R_c_splat_base, v_rot)

        sh_all = torch.cat([self.sh0, self.shN], dim=1)  # (N, 16, 3)
        from gsplat.cuda._wrapper import spherical_harmonics
        colors = spherical_harmonics(sh_degree, local_dir, sh_all)
        if d_rgb_dc is not None:
            colors = colors + d_rgb_dc
        if deltas is not None and eps_comp is not None and hasattr(deltas, 'compression_ao'):
            colors = colors * deltas.compression_ao(eps_comp, N)
        colors = colors.clamp(0.0, 2.0)

        eye_deg = min(sh_degree, 1)
        if len(self.eye_right_idx) > 0 or len(self.eye_left_idx) > 0:
            colors = colors.clone()
            for side_i, idx_s in ((0, self.eye_right_idx), (1, self.eye_left_idx)):
                if len(idx_s) == 0:
                    continue
                eye_rgb = spherical_harmonics(eye_deg, local_dir[idx_s], sh_all[idx_s]).clamp(0.0, 1.5)
                ao = self._lid_ao_side(means[idx_s], V_def, side_i)
                colors[idx_s] = eye_rgb * ao

        if len(self.cornea_idx) > 0:
            c_idx = self.cornea_idx
            wo = -view_dir[c_idx]  # splat -> cam
            nc = n_def[c_idx]
            ndotv = (nc * wo).sum(dim=-1, keepdim=True)
            nc = torch.where(ndotv < 0, -nc, nc)
            ndotv = ndotv.abs().clamp(0.0, 1.0)
            refl = F_nn.normalize(2.0 * ndotv * nc - wo, dim=-1, eps=1e-8)
            fresnel = 0.025 + 0.975 * (1.0 - ndotv).pow(5)
            sg_mu = F_nn.normalize(self.sg_dirs, dim=-1, eps=1e-8)  # (K, 3)
            sg_amp = self.sg_log_amp.clamp(-6.0, 3.0).exp()         # (K, 3)
            sg_lam = self.sg_log_sharp.clamp(1.0, 7.0).exp()        # (K,)
            dots = (refl @ sg_mu.T).clamp(-1.0, 1.0)                # (M, K)
            lobes = torch.exp(sg_lam[None, :] * (dots - 1.0))       # (M, K)
            spec = (fresnel * (lobes @ sg_amp)).clamp(0.0, 4.0)     # (M, 3)
            spec_lum = spec.mean(dim=-1)
            cor_op = (0.015 + spec_lum * 0.85).clamp(0.01, 0.95)
            opacities = opacities.clone()
            opacities[c_idx] = cor_op
            colors = colors.clone()
            colors[c_idx] = (spec / cor_op[:, None]).clamp(0.0, 4.0)

        # Photometric supervision covers the neck. No presentation fade belongs
        # in a training field, even when the inspection background is dark.
        if self.volumetric:
            from .volume_parent import thickness
            scales = thickness(scales, self.free_idx, self.free_scales)

        return means, quats, scales, opacities, colors, V_def, delta_reg

    def render(self, expr: torch.Tensor, gaze_deg: torch.Tensor, W: torch.Tensor, K: torch.Tensor,
               res: int = 720, sh_degree: int = 3, distloss: bool = True, absgrad: bool = True,
               bg_override: torch.Tensor = None, joint_rot: torch.Tensor = None,
               translation: torch.Tensor = None, slide_lids: bool = True, neutral_fast: bool = False,
               deltas=None, openxr_68: torch.Tensor = None):
        """Project active material and its visibility-weighted geometric evidence together."""
        means, quats, scales, opacities, colors, V_def, delta_reg = self.forward_field(
            expr, gaze_deg, W, joint_rot=joint_rot, translation=translation,
            sh_degree=sh_degree, slide_lids=slide_lids, neutral_fast=neutral_fast,
            deltas=deltas, openxr_68=openxr_68
        )
        m_surf = self.is_surf_tbl[self.part_id][:, None]  # (N, 1)
        if self.volumetric:
            from .volume_parent import draw
            bg = self.bg if bg_override is None else bg_override
            packet = draw(means, quats, scales, opacities, colors, W, K, res, bg, m_surf,
                          regularize=distloss, absgrad=absgrad)
            return dict(packet, V_def=V_def, delta_reg=delta_reg, geometry=(means, quats, scales, opacities))
        feat = torch.cat([colors, m_surf], dim=-1)         # (N, 4)

        from gsplat.rendering import rasterization_2dgs
        renders, alphas, render_normals, surf_normals, render_distort, render_median, meta = rasterization_2dgs(
            means, quats, scales, opacities, feat[None],
            W[None], K[None], res, res,
            packed=False, eps2d=0.15, near_plane=1.0, far_plane=5000.0,
            render_mode='RGB+ED', absgrad=absgrad, distloss=distloss,
        )
        # renders: (1, H, W, 5) -> RGB (3) + M_surf (1) + ED (1)
        bg = self.bg if bg_override is None else bg_override
        rgb = renders[0, :, :, :3] + (1.0 - alphas[0]) * bg[None, None, :]
        surf_mask = renders[0, :, :, 3].clamp(0.0, 1.0).detach()
        rn_out = render_normals[0] if render_normals.ndim == 4 else render_normals
        sn_out = surf_normals[0] if (surf_normals is not None and surf_normals.ndim == 4) else surf_normals
        dist_out = None
        if render_distort is not None:
            dist_out = render_distort[0, :, :, 0] if render_distort.ndim == 4 else render_distort[:, :, 0]
        return {
            'rgb': rgb,
            'alpha': alphas[0, :, :, 0],
            'surf_mask': surf_mask,
            'render_normals': rn_out,
            'surf_normals': sn_out,
            'distort': dist_out,
            'meta': meta,
            'opacities': opacities,
            'V_def': V_def,
            'delta_reg': delta_reg,
            'geometry': (means, quats, scales, opacities),
        }

    def regularization_losses(self, out: dict, use_dist: bool = True, use_normal: bool = True):
        """GeoAvatar regional visible-only L_pos/L_scale + masked 2DGS L_d/L_n + eye/lid/sclera priors."""
        meta = out['meta']
        radii = meta['radii'][0]
        if radii.ndim == 2:
            vis = (radii.max(dim=-1).values > 0)
        else:
            vis = (radii > 0)

        # Update visibility EMA for posterior sclera diffusion
        with torch.no_grad():
            self.vis_ema.mul_(0.99).add_(vis.float() * 0.01)

        losses = {}
        # 1. Regional visible-only GaussianAvatars position & scale regularization
        if vis.any():
            pv = self.part_id[vis]
            eps_p = self.eps_pos_tbl[pv]
            eps_s = self.eps_scale_tbl[pv]
            lam_p = self.lam_pos_tbl[pv]
            mu_norm = self.mu_local[vis].norm(dim=-1)
            l_pos = (lam_p * F_nn.relu(mu_norm - eps_p).square()).mean()
            s_loc = self.log_s_local[vis].clamp(-4.5, 2.5).exp()
            s_world_vis = s_loc * self.rig.k_c[self.binding[vis]][:, None]
            s_cap_vis = self.max_scale_tbl[pv][:, None] * 0.85
            l_scale = F_nn.relu(s_loc - eps_s[:, None]).square().mean() + 2.0 * F_nn.relu(s_world_vis - s_cap_vis).square().mean()
            # Keep non-hair surface normal offset |mu_z| tight
            is_s = self.is_surf_tbl[pv] > 0.5
            l_nz = (F_nn.relu(self.mu_local[vis][is_s, 2].abs() - 0.25).square()).mean() if is_s.any() else mu_norm.new_tensor(0.0)
            losses['pos'] = l_pos + 0.05 * l_nz
            losses['scale'] = 0.5 * l_scale
        else:
            z = self.mu_local.new_tensor(0.0)
            losses['pos'] = z
            losses['scale'] = z

        if len(self.mu_init) == len(self.binding):
            skin_v = (self.part_id == PART_SKIN) & vis
            if skin_v.any():
                losses['pore_anchor'] = (
                    0.04 * (self.log_s_local[skin_v] - self.ls_init[skin_v]).square().mean()
                    + 0.02 * (self.sh0[skin_v] - self.sh0_init[skin_v]).square().mean()
                    + 0.02 * (self.mu_local[skin_v] - self.mu_init[skin_v]).square().mean()
                )

        sm = out['surf_mask']
        sm_sum = sm.sum().clamp_min(1.0)
        if use_dist and out['distort'] is not None:
            losses['dist'] = 0.008 * (sm * out['distort']).sum() / sm_sum
        if use_normal and out['render_normals'] is not None and out['surf_normals'] is not None:
            rn = F_nn.normalize(out['render_normals'], dim=-1, eps=1e-8)
            sn = F_nn.normalize(out['surf_normals'].detach(), dim=-1, eps=1e-8)
            dot = (rn * sn).sum(dim=-1).clamp(-1.0, 1.0)
            losses['normal'] = 0.015 * (sm * (1.0 - dot)).sum() / sm_sum

        # 3. SurFhead anti-hollow inner eye + opaque closed eyelid prior
        op = out['opacities']
        eye_in = (self.part_id == PART_EYE_INNER) & vis
        if eye_in.any():
            losses['eye_opa'] = 0.08 * (1.0 - op[eye_in]).square().mean()
        lids = ((self.part_id == PART_LID_UPPER) | (self.part_id == PART_LID_LOWER)) & vis
        if lids.any():
            losses['lid_opa'] = 0.04 * (1.0 - op[lids]).square().mean()

        low_vis_eye = (self.part_id == PART_EYE_INNER) & (self.vis_ema < 0.03)
        if low_vis_eye.any():
            C0 = 0.28209479177387814
            eye_dc = C0 * self.sh0[low_vis_eye, 0, :]
            losses['sclera'] = 0.03 * (eye_dc - self.sclera_target[None, :]).square().mean()

        return losses

"""Trainable regional expression residuals for a fixed parent topology."""
from gaussian_head_actor.limits import FACE_LIMIT
import torch
import torch.nn as nn
import numpy as np

from ..volumetric.base_rig import (
    RegionalMLP, PART_SKIN, PART_HAIR, PART_LID_UPPER, PART_LID_LOWER,
    PART_LIP_UPPER, PART_LIP_LOWER, PART_EYE_INNER, PART_CORNEA,
    PART_MOUTH_SOCK, PART_TEETH_UPPER, PART_TEETH_LOWER, PART_TONGUE,
)
from .field_model import SurfHeadAvatar
class BlockDiagonalDeltas(nn.Module):
    """
    5 disjoint regional basis pools bound directly to frozen Stage 1 splats:
      0: Left periocular / L-brow / L-lid   <- expr[0:100],   K=16
      1: Right periocular / R-brow / R-lid  <- expr[100:200], K=16
      2: Forehead / glabella / upper nose   <- expr[0:200],   K=12
      3: Lower face / cheeks / lips / sock  <- expr[200:350], K=20
      4: Tongue                             <- expr[350:382], K=8
    """

    def __init__(self, model: SurfHeadAvatar):
        super().__init__()
        rig = model.rig
        dev = rig.device
        N = len(model.binding)
        G = rig.G
        F = rig.F_np
        V = rig.V_rest_np
        part = model.part_id.cpu().numpy()
        face = model.binding.cpu().numpy()
        tri_c = V[F].mean(1)[face]

        # Smooth spatial border taper w_border in [0, 1]:
        dx_c = np.abs(tri_c[:, 0] - 4.0)
        wx = np.clip((55.0 - dx_c) / 12.0, 0.0, 1.0)
        wz = np.clip((-20.0 - tri_c[:, 2]) / 14.0, 0.0, 1.0)
        wy = np.clip((90.0 - tri_c[:, 1]) / 14.0, 0.0, 1.0)
        w_border = (wx * wx * (3.0 - 2.0 * wx)) * (wz * wz * (3.0 - 2.0 * wz)) * (wy * wy * (3.0 - 2.0 * wy))
        is_interior_organ = np.isin(part, (PART_LID_UPPER, PART_LID_LOWER, PART_LIP_UPPER, PART_LIP_LOWER, PART_MOUTH_SOCK, PART_TONGUE))
        w_border = np.where(is_interior_organ, 1.0, w_border).astype(np.float32)

        # Classify each dynamic splat into one of the 5 disjoint regions (or -1 for strictly rigid)
        reg = np.full(N, -1, dtype=np.int64)
        rigid_parts = (PART_HAIR, PART_EYE_INNER, PART_CORNEA, PART_TEETH_UPPER, PART_TEETH_LOWER)
        is_rigid = np.isin(part, rigid_parts) | ((~is_interior_organ) & (w_border < 1e-3))
        if hasattr(model, 'hair_idx'):
            is_rigid[model.hair_idx.cpu().numpy()] = True

        # Region 4: Tongue
        reg[part == PART_TONGUE] = 4
        # Region 3: Lower face (cheeks, parotid tapered smoothly via w_border, nasolabial, lips, mouth sock, chin)
        lower_v = (
            G['lower_lip_region'] | G['upper_lip_region'] | G['chin_region'] |
            G['left_cheek_region'] | G['right_cheek_region'] |
            G['left_zygomatic_region'] | G['right_zygomatic_region'] |
            G['left_parotid_region'] | G['right_parotid_region'] |
            G['mouth_sock'] | G['upper_lip'] | G['lower_lip']
        )
        is_lower_tri = lower_v[F].any(1)[face] | np.isin(part, (PART_LIP_UPPER, PART_LIP_LOWER, PART_MOUTH_SOCK))
        reg[(~is_rigid) & (reg < 0) & (is_lower_tri | ((tri_c[:, 1] > 26.0) & (tri_c[:, 1] < 92.0) & (tri_c[:, 2] < -20.0)))] = 3

        # Region 2: Forehead / middle brow / upper nose bridge (shared L+R eye basis)
        mid_v = G['forehead_region'] | G['middle_brow_region'] | G['nose_region']
        is_mid_tri = mid_v[F].any(1)[face] & (np.abs(tri_c[:, 0] - 4.0) < 22.0) & (tri_c[:, 1] <= 34.0)
        reg[(~is_rigid) & (reg < 0) & is_mid_tri] = 2

        upper_rem = (~is_rigid) & (reg < 0) & (tri_c[:, 1] <= 34.0)
        reg[upper_rem & (tri_c[:, 0] > 4.0)] = 0
        reg[upper_rem & (tri_c[:, 0] <= 4.0)] = 1

        # Store per-region index tables and compact per-splat basis tensors
        # Channels per basis k: [d_mu(3), d_rot_tan(3), d_log_s(2), d_rgb_dc(3)] = 11 channels
        specs = [
            (0, 100, 16, slice(0, 100),   3.5),
            (1, 100, 16, slice(100, 200), 3.5),
            (2, 200, 12, slice(0, 200),   3.5),
            (3, 150, 20, slice(200, 350), 3.5),
            (4,  32,  8, slice(350, 382), 14.0),
        ]
        self.specs = specs
        self.mlps = nn.ModuleList([
            RegionalMLP(in_d, k_d, hidden=128, scale_in=s_in).to(dev)
            for (_, in_d, k_d, _, s_in) in specs
        ])
        self.comp_ao_logit = nn.Parameter(torch.full((4,), -2.2, dtype=torch.float32, device=dev))
        self.bases = nn.ParameterList()
        self.reg_indices = []
        for r_id, _, k_d, _, _ in specs:
            idx_np = np.flatnonzero(reg == r_id)
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
            w_r = torch.as_tensor(w_border[idx_np], dtype=torch.float32, device=dev)[:, None]
            is_sk = (part[idx_np] == PART_SKIN)
            mu_amp = np.where(is_sk[:, None], np.array([[0.0, 0.0, 0.10]], np.float32), np.array([[0.22, 0.22, 0.22]], np.float32))
            ls_amp = np.where(is_sk[:, None], 0.05, 0.09).astype(np.float32)
            self.reg_indices.append(idx)
            self.register_buffer(f'idx_{r_id}', idx)
            self.register_buffer(f'w_{r_id}', w_r)
            self.register_buffer(f'mu_amp_{r_id}', torch.as_tensor(mu_amp, dtype=torch.float32, device=dev))
            self.register_buffer(f'ls_amp_{r_id}', torch.as_tensor(ls_amp, dtype=torch.float32, device=dev))
            self.register_buffer(f'sk_{r_id}', torch.as_tensor(is_sk.astype(np.float32), dtype=torch.float32, device=dev)[:, None])
            b = nn.Parameter(torch.randn(len(idx), k_d, 11, device=dev) * 0.01)
            self.bases.append(b)

        counts = [len(idx) for idx in self.reg_indices]
        print(f'BlockDiagonalDeltas ready: region counts L_eye={counts[0]}, R_eye={counts[1]}, '
              f'mid={counts[2]}, lower={counts[3]}, tongue={counts[4]} (rigid/zero={int((reg < 0).sum())})')

    def compression_ao(self, eps_comp: torch.Tensor, N: int) -> torch.Tensor:
        """Analytical tangential compression-strain crease AO on facial skin (zero blur, zero gaze bleed!)."""
        ao = torch.ones((N, 1), device=eps_comp.device, dtype=eps_comp.dtype)
        gammas = self.comp_ao_logit.sigmoid() * 0.45  # bounded [0, 0.45]
        for r_id in range(4):
            idx = getattr(self, f'idx_{r_id}')
            if len(idx) == 0:
                continue
            w_r = getattr(self, f'w_{r_id}')
            sk_r = getattr(self, f'sk_{r_id}')
            dark = (gammas[r_id] * eps_comp[idx, None] * w_r * sk_r).clamp(0.0, 0.40)
            ao = ao.index_add(0, idx, -dark)
        return ao.clamp(0.55, 1.0)

    def evaluate(self, expr: torch.Tensor, N: int):
        """Return per-splat (d_mu, d_rot, d_log_s, d_rgb_dc) + L2/smoothness penalty. Gaze is NOT an argument!"""
        # Use the same facial bound as the geometry rig and deployed charts.
        e = torch.cat([
            expr[:350].clamp(-FACE_LIMIT, FACE_LIMIT),
            expr[350:382].clamp(-14.0, 14.0),
            expr[382:].clamp(-3.5, 3.5),
        ], dim=0)
        dev = e.device
        d_mu = torch.zeros(N, 3, device=dev)
        d_rot = torch.zeros(N, 3, device=dev)
        d_ls = torch.zeros(N, 2, device=dev)
        d_rgb = torch.zeros(N, 3, device=dev)
        reg_loss = e.new_tensor(0.0)
        mlp_reg_tot = e.new_tensor(0.0)

        for r_id, _, _, sl, _ in self.specs:
            idx = getattr(self, f'idx_{r_id}')
            if len(idx) == 0:
                continue
            w_r = getattr(self, f'w_{r_id}')
            mu_amp = getattr(self, f'mu_amp_{r_id}')
            ls_amp = getattr(self, f'ls_amp_{r_id}')
            psi, m_reg = self.mlps[r_id](e[sl])             # (K_r,), scalar
            B = self.bases[r_id]                            # (M_r, K_r, 11)
            delta = torch.einsum('k,mkc->mc', psi, B)       # (M_r, 11)
            mu_r = torch.tanh(delta[:, 0:3]) * mu_amp * w_r
            rot_r = torch.tanh(delta[:, 3:6]) * 0.35 * w_r
            ls_r = torch.tanh(delta[:, 6:8]) * ls_amp * w_r
            rgb_r = torch.tanh(delta[:, 8:11]) * 0.20 * w_r
            d_mu = d_mu.index_add(0, idx, mu_r)
            d_rot = d_rot.index_add(0, idx, rot_r)
            d_ls = d_ls.index_add(0, idx, ls_r)
            d_rgb = d_rgb.index_add(0, idx, rgb_r)
            reg_loss = reg_loss + (mu_r.square().mean() + 0.5 * rgb_r.square().mean()
                                   + 0.2 * rot_r.square().mean() + 0.6 * ls_r.square().mean())
            mlp_reg_tot = mlp_reg_tot + m_reg
        return d_mu, d_rot, d_ls, d_rgb, reg_loss * 2e-3 + mlp_reg_tot

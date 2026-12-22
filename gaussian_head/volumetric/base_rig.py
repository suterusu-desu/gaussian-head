"""Official GNM v3/v4 kinematic rig, base avatar state, block-diagonal deltas, and cranial cage."""

from __future__ import annotations

from gaussian_head.limits import FACE_LIMIT
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from .context import AssetContext

# Official Google Apache-2.0 eyeball anatomy markers (eyeball_collision.py)
SCLERA_SIDE_INDICES = {"left": (17094, 17067), "right": (17480, 17453)}
CORNEAL_APEX_INDEX = {"left": 17303, "right": 17689}
LIMBUS_POINT_INDEX = {"left": 17179, "right": 17565}

# Official Google Apache-2.0 full 5x19 sticky_lips interior lip contact grid
STICKY_UPPER_LIP_GRID = [
    10791, 10799, 10800, 10801, 10806, 10807, 10779, 10778, 10710, 12272, 4582, 4650, 4651, 4679, 4678, 4673, 4672, 4671, 4663,
    10797, 10798, 10802, 10803, 10805, 10804, 10777, 10776, 10709, 12285, 4581, 4648, 4649, 4676, 4677, 4675, 4674, 4670, 4669,
    10746, 10750, 10767, 10765, 10762, 10758, 10752, 10755, 10708, 12282, 4580, 4627, 4624, 4630, 4634, 4637, 4639, 4622, 4618,
    10747, 10749, 10768, 10764, 10761, 10759, 10753, 10754, 10707, 12275, 4579, 4626, 4625, 4631, 4633, 4636, 4640, 4621, 4619,
    11892, 11894, 11906, 11904, 11902, 11900, 11897, 11896, 11880, 12277, 5752, 5768, 5769, 5772, 5774, 5776, 5778, 5766, 5764,
]
STICKY_LOWER_LIP_GRID = [
    4697, 4682, 4683, 4685, 4687, 4690, 4691, 4643, 4642, 4575, 12284, 10703, 10770, 10771, 10819, 10818, 10815, 10813, 10811,
    4680, 4681, 4684, 4686, 4688, 4689, 4692, 4645, 4644, 4576, 12271, 10704, 10772, 10773, 10820, 10817, 10816, 10814, 10812,
    4655, 4656, 4657, 4658, 4659, 4660, 4661, 4647, 4646, 4577, 12280, 10705, 10774, 10775, 10789, 10788, 10787, 10786, 10785,
    4617, 4620, 4623, 4641, 4638, 4635, 4632, 4628, 4629, 4578, 12281, 10706, 10757, 10756, 10760, 10763, 10766, 10769, 10751,
    5763, 5765, 5767, 5779, 5777, 5775, 5773, 5770, 5771, 5753, 12265, 11881, 11899, 11898, 11901, 11903, 11905, 11907, 11895,
]

PART_SKIN = 0
PART_HAIR = 1
PART_LID_UPPER = 2
PART_LID_LOWER = 3
PART_LIP_UPPER = 4
PART_LIP_LOWER = 5
PART_EYE_INNER = 6
PART_CORNEA = 7
PART_MOUTH_SOCK = 8
PART_TEETH_UPPER = 9
PART_TEETH_LOWER = 10
PART_TONGUE = 11
PART_LASH = 12
NUM_PARTS = 13


def rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    """Exact Rodrigues rotation matrix for (..., 3) axis-angle vectors with small-angle guard."""
    theta2 = (axis_angle * axis_angle).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    wx, wy, wz = axis_angle.unbind(-1)
    z = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    I = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand_as(K)
    return I + a[..., None] * K + b[..., None] * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Closed-form logarithm SO(3) -> so(3) axis-angle (..., 3) via atan2."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    vee = (
        torch.stack(
            [
                R[..., 2, 1] - R[..., 1, 2],
                R[..., 0, 2] - R[..., 2, 0],
                R[..., 1, 0] - R[..., 0, 1],
            ],
            dim=-1,
        )
        * 0.5
    )
    sin_sq = (vee * vee).sum(dim=-1)
    sin_t = torch.sqrt(sin_sq + 1e-12)
    cos_t = (trace - 1.0) * 0.5
    theta = torch.atan2(sin_t, cos_t.clamp(-1.0, 1.0))
    scale = torch.where(sin_sq < 1e-7, 1.0 + sin_sq / 6.0, theta / sin_t)
    return vee * scale[..., None]


def inv_3x3_closed(M: torch.Tensor) -> torch.Tensor:
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    c00 = e * i - f * h
    c01 = -(d * i - f * g)
    c02 = d * h - e * g
    c10 = -(b * i - c * h)
    c11 = a * i - c * g
    c12 = -(a * h - b * g)
    c20 = b * f - c * e
    c21 = -(a * f - c * d)
    c22 = a * e - b * d
    det = a * c00 + b * c01 + c * c02
    inv_det = 1.0 / torch.where(det.abs() < 1e-7, torch.ones_like(det), det)
    adj = torch.stack(
        [
            torch.stack([c00, c10, c20], dim=-1),
            torch.stack([c01, c11, c21], dim=-1),
            torch.stack([c02, c12, c22], dim=-1),
        ],
        dim=-2,
    )
    return adj * inv_det[..., None, None]


def det_3x3_closed(M: torch.Tensor) -> torch.Tensor:
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    q = F_nn.normalize(q, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)], dim=-1),
            torch.stack([2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)], dim=-1),
            torch.stack([2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    q0 = torch.stack([1.0 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], dim=-1)
    q1 = torch.stack([m21 - m12, 1.0 + m00 - m11 - m22, m01 + m10, m02 + m20], dim=-1)
    q2 = torch.stack([m02 - m20, m01 + m10, 1.0 - m00 + m11 - m22, m12 + m21], dim=-1)
    q3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1.0 - m00 - m11 + m22], dim=-1)
    qs = torch.stack([q0, q1, q2, q3], dim=-2)
    norms = (qs * qs).sum(dim=-1)
    best = norms.argmax(dim=-1)
    idx = best[..., None, None].expand(*best.shape, 1, 4)
    q = torch.gather(qs, -2, idx).squeeze(-2)
    return F_nn.normalize(q, dim=-1, eps=1e-8)


def polar_decompose_3x3(J: torch.Tensor, iters: int = 5):
    det = det_3x3_closed(J)
    bad = det <= 1e-4
    eye = torch.eye(3, device=J.device, dtype=J.dtype).expand_as(J)
    J = torch.where(bad[..., None, None], eye, J)
    U = J
    for _ in range(iters):
        U_inv_T = inv_3x3_closed(U).transpose(-1, -2)
        U = 0.5 * (U + U_inv_T)
    P_raw = U.transpose(-1, -2) @ J
    P = 0.5 * (P_raw + P_raw.transpose(-1, -2))
    return U, P


def ordered_eye_rims(V: np.ndarray, F: np.ndarray, G: dict[str, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ordered upper and lower eyelid margin polylines for each eye."""
    ext_f = F[G["skin_exterior"][F].all(1)]
    sock_f = F[G["eye_sockets"][F].all(1)]
    rim = np.intersect1d(np.unique(ext_f), np.unique(sock_f))
    result = []
    for side in range(2):
        ids = rim[(V[rim, 0] > 4.0) == side]
        f_b = F[(G["eye_sockets"][F].sum(1) >= 1) & (G["skin_exterior"][F].sum(1) >= 2)]
        edges = []
        id_set = set(ids.tolist())
        for tri in f_b:
            in_rim = [int(v) for v in tri if int(v) in id_set]
            if len(in_rim) == 2:
                edges.append(tuple(sorted(in_rim)))
        edges_arr = np.array(sorted(set(edges)), dtype=np.int64)
        cur = int(ids[V[ids, 0].argmin()])
        path = [cur]
        visited = {cur}
        while len(path) < len(ids):
            nbrs = edges_arr[(edges_arr == cur).any(1)].ravel()
            nxt = [int(x) for x in nbrs if int(x) not in visited]
            if not nxt:
                break
            cur = nxt[0]
            visited.add(cur)
            path.append(cur)
        path_arr = np.array(path, dtype=np.int64)
        cut = int(np.argmax(V[path_arr, 0]))
        p1 = path_arr[: cut + 1]
        p2 = np.concatenate([[path_arr[0]], path_arr[cut:][::-1]])
        upper, lower = sorted([p1, p2], key=lambda p: V[p, 1].mean())
        result.append((upper, lower))
    return result


class OfficialGNMRig:
    """Official google/GNM v3/v4 FK, LBS, OpenXR mapping, and two-sphere lid sliding."""

    def __init__(self, ctx: AssetContext, device: torch.device | str = "cuda"):
        self.ctx = ctx
        self.device = torch.device(device)
        m = np.load(ctx.resolve_gnm_model())
        s = np.load(ctx.resolve_subject())

        self.F_np = m["triangles"].astype(np.int64)
        self.G: dict[str, np.ndarray] = dict(zip(m["vertex_group_names"], m["vertex_groups"] > 0.5))
        vg_dir = ctx.resolve_vertex_groups_dir()
        if vg_dir is not None and vg_dir.is_dir():
            for p in sorted(vg_dir.glob("*.npz")):
                d = np.load(p)
                name = p.stem
                if name in d.files:
                    self.G[name] = d[name] > 0.5

        self.contact = None
        contact = False
        if ctx.rest_mesh is not None and ctx.rest_mesh.is_file():
            with np.load(ctx.rest_mesh, allow_pickle=False) as rm:
                contact = bool(rm.get("surface_contact", False))
                self.V_rest_np = rm["rest"].astype(np.float32)
        else:
            self.V_rest_np = s["v"].astype(np.float32)

        self.B_exp_np = s["basis"].astype(np.float32).copy()
        self.W_lbs_np = m["skinning_weights"].astype(np.float32)
        self.parents = m["joint_parent_indices"].astype(np.int64).tolist()
        self.J_reg_np = m["joint_regressor"].astype(np.float32)
        self.J_rest_np = (self.J_reg_np @ self.V_rest_np).astype(np.float32)
        self.tri_uvs_np = m["triangle_uvs"].astype(np.float32)
        self.mirror_np = m["mirror_indices"].astype(np.int64)

        self.openxr_names = None
        self.openxr_W = None
        self.openxr_basis_cap = None
        self.openxr_eye_close_mask = None
        oxr_path = ctx.resolve_openxr_map()
        if oxr_path is not None and oxr_path.is_file():
            oxr = np.load(oxr_path, allow_pickle=False)
            self.openxr_names = [str(x) for x in oxr["names"]]
            self.openxr_W = torch.as_tensor(oxr["W"], dtype=torch.float32, device=self.device)
            self.openxr_basis_cap = torch.as_tensor(
                oxr["basis_cap"].reshape(68, -1), dtype=torch.float32, device=self.device
            )
            ec_mask = np.zeros(len(self.openxr_names), dtype=np.float32)
            for nm in ("eyes_closed_l", "eyes_closed_r"):
                if nm in self.openxr_names:
                    ec_mask[self.openxr_names.index(nm)] = 1.0
            self.openxr_eye_close_mask = torch.as_tensor(ec_mask, dtype=torch.float32, device=self.device)

        self.eye_rims = ordered_eye_rims(self.V_rest_np, self.F_np, self.G)
        self.tri_part_np = self._classify_triangles()
        self.nbr_idx_np, self.nbr_mask_np = self._build_jbs_adjacency(max_deg=6)

        dev = self.device
        self.eyelid_keepabove: dict[str, torch.Tensor] = {}
        self.eyelid_shrinkwrap: dict[str, torch.Tensor] = {}
        for side in ("right", "left"):
            side_mask = (
                self.G[side]
                if side in self.G
                else ((self.V_rest_np[:, 0] > 4.0) if side == "left" else (self.V_rest_np[:, 0] <= 4.0))
            )
            ka = (
                np.flatnonzero(side_mask & self.G["eyelid_keepabove"])
                if "eyelid_keepabove" in self.G
                else np.array([], dtype=np.int64)
            )
            sw = (
                np.flatnonzero(side_mask & self.G["eyelid_shrinkwrap"])
                if "eyelid_shrinkwrap" in self.G
                else np.array([], dtype=np.int64)
            )
            self.eyelid_keepabove[side] = torch.as_tensor(ka, dtype=torch.long, device=dev)
            self.eyelid_shrinkwrap[side] = torch.as_tensor(sw, dtype=torch.long, device=dev)

        self.F = torch.as_tensor(self.F_np, dtype=torch.long, device=dev)
        self.V_rest = torch.as_tensor(self.V_rest_np, dtype=torch.float32, device=dev)
        self.B_exp = torch.as_tensor(self.B_exp_np.reshape(383, -1), dtype=torch.float32, device=dev)
        self.W_lbs = torch.as_tensor(self.W_lbs_np, dtype=torch.float32, device=dev)
        self.J_rest = torch.as_tensor(self.J_rest_np, dtype=torch.float32, device=dev)
        self.tri_part = torch.as_tensor(self.tri_part_np, dtype=torch.long, device=dev)
        self.nbr_idx = torch.as_tensor(self.nbr_idx_np, dtype=torch.long, device=dev)
        self.nbr_mask = torch.as_tensor(self.nbr_mask_np, dtype=torch.float32, device=dev)
        self.eye_rim_tensors = [
            (torch.as_tensor(u, dtype=torch.long, device=dev), torch.as_tensor(lo, dtype=torch.long, device=dev))
            for (u, lo) in self.eye_rims
        ]
        self.sticky_up = torch.as_tensor(STICKY_UPPER_LIP_GRID, dtype=torch.long, device=dev)
        self.sticky_lo = torch.as_tensor(STICKY_LOWER_LIP_GRID, dtype=torch.long, device=dev)

        E_c, T_c, k_c, n_c = self.triangle_frames(self.V_rest)
        self.E_c_inv = torch.linalg.inv(E_c)
        self.T_c = T_c
        self.k_c = k_c
        self.n_c = n_c
        v0, v1, _ = self.V_rest[self.F].unbind(1)
        c1 = F_nn.normalize(v1 - v0, dim=-1, eps=1e-8)
        c2 = torch.linalg.cross(n_c, c1, dim=-1)
        self.R_c = torch.stack([c1, c2, n_c], dim=-1)

        self._build_dental_arch_barrier()
        if contact:
            from .tissue_contact import SurfaceContact
            # Registration and material playback already use this cage. Match
            # them while learning the parent so a blink cannot train scalp motion.
            self.B_exp = upper_basis(self, ctx.resolve_subject())
            self.B_exp_np = self.B_exp.reshape(383, -1, 3).cpu().numpy()
            self.contact = SurfaceContact(self.V_rest, self.F_np, self.G)

    def _build_dental_arch_barrier(self) -> None:
        G, V0, F_np = self.G, self.V_rest_np, self.F_np
        dev = self.device
        m_lip_u = G["upper_lip"] | G["upper_lip_region"]
        m_lip_l = G["lower_lip"] | G["lower_lip_region"]
        m_msock = G["mouth_sock"]
        m_teeth_u = G["upper_teeth_and_gums"]
        m_teeth_l = G["lower_teeth_and_gums"]
        m_ext = (m_lip_u | m_lip_l) & (~m_msock)

        tu_idx = np.flatnonzero(m_teeth_u)
        tl_idx = np.flatnonzero(m_teeth_l)
        tu_pts = V0[tu_idx]
        cx0 = float(0.5 * (tu_pts[:, 0].min() + tu_pts[:, 0].max()))
        cz0 = float(tu_pts[:, 2].mean() + 14.0)

        def front_arch_verts(v_idx):
            pts = V0[v_idx]
            dx, dz = pts[:, 0] - cx0, pts[:, 2] - cz0
            r = np.sqrt(dx * dx + dz * dz)
            ang = np.arctan2(dx, -dz)
            keep = []
            abins = np.linspace(-1.3, 1.3, 25)
            ybins = np.linspace(pts[:, 1].min(), pts[:, 1].max(), 5)
            for ia in range(24):
                for iy in range(4):
                    sel = (
                        (ang >= abins[ia])
                        & (ang < abins[ia + 1])
                        & (pts[:, 1] >= ybins[iy])
                        & (pts[:, 1] <= ybins[iy + 1])
                        & (pts[:, 2] < cz0 - 5.0)
                    )
                    if sel.any():
                        sub = np.flatnonzero(sel)
                        keep.append(v_idx[sub[np.argmax(r[sub])]])
            return np.unique(keep)

        arch_idx = np.unique(np.concatenate([front_arch_verts(tu_idx), front_arch_verts(tl_idx)]))
        ext_idx = np.flatnonzero(m_ext)

        adj = [set() for _ in range(len(V0))]
        for a, b, c in F_np:
            adj[a].add(b); adj[a].add(c)
            adj[b].add(a); adj[b].add(c)
            adj[c].add(a); adj[c].add(b)
        ext_ring = set(ext_idx.tolist())
        ms_set = set(np.flatnonzero(m_msock).tolist())
        for _ in range(3):
            nxt = set()
            for v in ext_ring:
                for u in adj[v]:
                    if u not in ms_set:
                        nxt.add(u)
            ext_ring |= nxt
        ring_arr = np.array(sorted(ext_ring), dtype=np.int64)
        r_map = {v: i for i, v in enumerate(ring_arr)}
        M = len(ring_arr)
        nbr_idx = np.zeros((M, 8), dtype=np.int64)
        nbr_w = np.zeros((M, 8), dtype=np.float32)
        for i, v in enumerate(ring_arr):
            nbs = [r_map[u] for u in adj[v] if u in r_map][:8]
            if nbs:
                nbr_idx[i, : len(nbs)] = nbs
                nbr_w[i, : len(nbs)] = 1.0 / len(nbs)
            else:
                nbr_idx[i, 0] = i
                nbr_w[i, 0] = 1.0

        self.dental_cx0 = cx0
        self.dental_cz0 = cz0
        self.dental_ext_idx = torch.as_tensor(ext_idx, dtype=torch.long, device=dev)
        self.dental_arch_idx = torch.as_tensor(arch_idx, dtype=torch.long, device=dev)
        self.dental_ring_idx = torch.as_tensor(ring_arr, dtype=torch.long, device=dev)
        self.dental_nbr_idx = torch.as_tensor(nbr_idx, dtype=torch.long, device=dev)
        self.dental_nbr_w = torch.as_tensor(nbr_w, dtype=torch.float32, device=dev)

        re0, _, _, ra0, w0 = self._eval_dental_arch(self.V_rest)
        rest_gap = torch.where(w0 > 0.05, re0[:, None] - ra0[None, :], torch.full_like(w0, 99.0)).min(dim=1).values
        self.dental_lip_clear = torch.where(
            rest_gap < 50.0, (rest_gap * 0.92).clamp(0.0, 3.2), torch.zeros_like(rest_gap)
        ).contiguous()

    def _eval_dental_arch(self, V_bind: torch.Tensor):
        pe = V_bind[self.dental_ext_idx]
        pa = V_bind[self.dental_arch_idx]
        dxe = pe[:, 0] - self.dental_cx0
        dze = pe[:, 2] - self.dental_cz0
        re = torch.sqrt(dxe * dxe + dze * dze + 1e-8)
        ae = torch.atan2(dxe, -dze)
        dxa = pa[:, 0] - self.dental_cx0
        dza = pa[:, 2] - self.dental_cz0
        ra = torch.sqrt(dxa * dxa + dza * dza + 1e-8)
        aa = torch.atan2(dxa, -dza)
        w_a = 1.0 - (((ae[:, None] - aa[None, :]).abs() - 0.08) / 0.16).clamp(0.0, 1.0)
        w_y = 1.0 - (((pe[:, 1:2] - pa[None, :, 1]).abs() - 3.0) / 5.0).clamp(0.0, 1.0)
        return re, dxe, dze, ra, w_a * w_y

    def slide_lips_over_dental_arch(self, V_bind: torch.Tensor) -> torch.Tensor:
        re, dxe, dze, ra, w = self._eval_dental_arch(V_bind)
        pen = (w * F_nn.relu(ra[None, :] + self.dental_lip_clear[:, None] - re[:, None])).max(dim=1).values
        push_x = pen * (dxe / re)
        push_z = pen * (dze / re)
        dV = torch.zeros_like(V_bind)
        dV[self.dental_ext_idx, 0] = push_x
        dV[self.dental_ext_idx, 2] = push_z
        for _ in range(3):
            sub = dV[self.dental_ring_idx]
            avg = (sub[self.dental_nbr_idx] * self.dental_nbr_w[:, :, None]).sum(dim=1)
            dV[self.dental_ring_idx] = 0.5 * sub + 0.5 * avg
        dV[self.dental_ext_idx, 0] = torch.where(
            pen > 0.0,
            torch.maximum(dV[self.dental_ext_idx, 0].abs(), push_x.abs()) * torch.sign(dxe),
            dV[self.dental_ext_idx, 0],
        )
        dV[self.dental_ext_idx, 2] = torch.where(
            pen > 0.0, torch.minimum(dV[self.dental_ext_idx, 2], push_z), dV[self.dental_ext_idx, 2]
        )
        return V_bind + dV

    def _classify_triangles(self) -> np.ndarray:
        F, G, V = self.F_np, self.G, self.V_rest_np
        part = np.full(len(F), PART_SKIN, dtype=np.int64)
        part[G["ears"][F].any(1)] = PART_HAIR
        part[G["mouth_sock"][F].any(1)] = PART_MOUTH_SOCK
        part[G["upper_teeth_and_gums"][F].all(1)] = PART_TEETH_UPPER
        part[G["lower_teeth_and_gums"][F].all(1)] = PART_TEETH_LOWER
        part[G["tongue"][F].all(1)] = PART_TONGUE
        part[G["eye_interiors"][F].all(1)] = PART_EYE_INNER
        part[G["eye_exteriors"][F].all(1)] = PART_CORNEA
        part[G["upper_lip"][F].any(1) & (part == PART_SKIN)] = PART_LIP_UPPER
        part[G["lower_lip"][F].any(1) & (part == PART_SKIN)] = PART_LIP_LOWER
        eye_y = 0.5 * (self.J_rest_np[2, 1] + self.J_rest_np[3, 1])
        tri_c = V[F].mean(1)
        is_sock = G["eye_sockets"][F].any(1) & (part == PART_SKIN)
        part[is_sock & (tri_c[:, 1] <= eye_y)] = PART_LID_UPPER
        part[is_sock & (tri_c[:, 1] > eye_y)] = PART_LID_LOWER
        return part

    def _build_jbs_adjacency(self, max_deg: int = 6):
        F = self.F_np
        part = self.tri_part_np
        edge_to_tris: dict[tuple[int, int], list[int]] = {}
        for fi, (a, b, c) in enumerate(F):
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_to_tris.setdefault(key, []).append(fi)
        nbrs = [[] for _ in range(len(F))]
        for tris in edge_to_tris.values():
            if len(tris) == 2:
                i, j = tris
                if part[i] == part[j]:
                    nbrs[i].append(j)
                    nbrs[j].append(i)
        idx = np.zeros((len(F), max_deg), dtype=np.int64)
        mask = np.zeros((len(F), max_deg), dtype=np.float32)
        for fi in range(len(F)):
            idx[fi, 0] = fi
            mask[fi, 0] = 1.0
            for k, nb in enumerate(nbrs[fi][: max_deg - 1]):
                idx[fi, k + 1] = nb
                mask[fi, k + 1] = 1.0
        return idx, mask

    def triangle_frames(self, V: torch.Tensor):
        v0, v1, v2 = V[self.F].unbind(1)
        e1 = v1 - v0
        e2 = v2 - v0
        cross = torch.linalg.cross(e1, e2, dim=-1)
        cross_norm = cross.norm(dim=-1).clamp_min(1e-7)
        e1_norm = e1.norm(dim=-1).clamp_min(1e-7)
        n = cross / cross_norm[:, None]
        k = 0.5 * (e1_norm + cross_norm / e1_norm)
        E = torch.stack([e1, e2, n * k[:, None]], dim=-1)
        T = (v0 + v1 + v2) / 3.0
        return E, T, k, n

    def _two_sphere_surface_offsets(
        self,
        V_world: torch.Tensor,
        side: str,
        check_idx: torch.Tensor,
        detach_eye: bool = False,
    ):
        V_eye = V_world.detach() if detach_eye else V_world
        s0, s1 = SCLERA_SIDE_INDICES[side]
        p_s0 = V_eye[s0]
        p_s1 = V_eye[s1]
        p_apex = V_eye[CORNEAL_APEX_INDEX[side]]
        p_limb = V_eye[LIMBUS_POINT_INDEX[side]]

        sclera_center = 0.5 * (p_s0 + p_s1)
        sclera_radius = (p_s0 - p_s1).norm().clamp_min(1e-4) * 0.5
        cornea_vec = p_apex - sclera_center
        cornea_offset = cornea_vec.norm().clamp_min(1e-4)
        cornea_bulge = F_nn.relu(cornea_offset - sclera_radius)
        opt_axis = cornea_vec / cornea_offset

        limb_vec = p_limb - sclera_center
        limb_axis = limb_vec / limb_vec.norm().clamp_min(1e-4)
        limb_cos = (opt_axis * limb_axis).sum().clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        limb_ang = torch.acos(limb_cos).clamp_min(1e-4)

        chk_vec = V_world[check_idx] - sclera_center[None, :]
        chk_dist = chk_vec.norm(dim=-1).clamp_min(1e-4)
        chk_dir = chk_vec / chk_dist[:, None]
        chk_cos = (chk_dir * opt_axis[None, :]).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        chk_ang = torch.acos(chk_cos)

        bulge_cos = torch.cos((chk_ang / limb_ang).clamp(0.0, 1.0) * torch.pi)
        bulge = 0.5 * (1.0 + bulge_cos) * cornea_bulge
        surf_r = torch.where(chk_cos > limb_cos, sclera_radius + bulge, sclera_radius.expand_as(chk_dist))
        return chk_dir, chk_dist, surf_r

    def openxr_to_expr(self, weights_68: torch.Tensor) -> torch.Tensor:
        assert self.openxr_W is not None, "openxr68_to_gnm383.npz missing"
        return weights_68 @ self.openxr_W

    def forward(
        self,
        expr: torch.Tensor,
        gaze_deg: torch.Tensor | None = None,
        joint_rot: torch.Tensor | None = None,
        translation: torch.Tensor | None = None,
        slide_lids: bool = True,
        openxr_68: torch.Tensor | None = None,
    ):
        if openxr_68 is not None and self.openxr_basis_cap is not None and self.openxr_W is not None:
            ec = openxr_68 * self.openxr_eye_close_mask
            rest = openxr_68 * (1.0 - self.openxr_eye_close_mask)
            e_oxr = self.openxr_to_expr(rest)
            e_cl = torch.cat([e_oxr[:350].clamp(-FACE_LIMIT, FACE_LIMIT), e_oxr[350:382].clamp(-14.0, 14.0), e_oxr[382:].clamp(-3.5, 3.5)], dim=0)
            V_bind = self.V_rest + (e_cl @ self.B_exp).view(-1, 3) + (ec @ self.openxr_basis_cap).view(-1, 3)
            V_bind = self.slide_lips_over_dental_arch(V_bind)
        else:
            e = torch.cat([expr[:350].clamp(-FACE_LIMIT, FACE_LIMIT), expr[350:382].clamp(-14.0, 14.0), expr[382:].clamp(-3.5, 3.5)], dim=0)
            V_bind = self.V_rest + (e @ self.B_exp).view(-1, 3)

        if joint_rot is None:
            rot = torch.zeros(4, 3, device=self.device, dtype=V_bind.dtype)
        else:
            rot = joint_rot.clone()
        if gaze_deg is not None:
            rad = gaze_deg * (torch.pi / 180.0)
            g_vec = torch.stack([rad[1], -rad[0], torch.zeros_like(rad[0])])
            rot[2] = rot[2] + g_vec
            rot[3] = rot[3] + g_vec

        R_loc = rodrigues(rot)
        t_zero = torch.zeros(3, device=self.device, dtype=V_bind.dtype) if translation is None else translation
        J = self.J_rest
        R_w = [None] * 4
        t_w = [None] * 4
        for j in range(4):
            p = self.parents[j]
            if p < 0:
                R_w[j] = R_loc[j]
                t_w[j] = J[j] + t_zero
            else:
                R_w[j] = R_w[p] @ R_loc[j]
                t_w[j] = R_w[p] @ (J[j] - J[p]) + t_w[p]
        R_world = torch.stack(R_w, dim=0)
        t_world = torch.stack(t_w, dim=0)

        t_b2w = t_world - torch.einsum("jkl,jl->jk", R_world, J)
        R_v = torch.einsum("jv,jkl->vkl", self.W_lbs, R_world)
        t_v = torch.einsum("jv,jk->vk", self.W_lbs, t_b2w)
        V_world = torch.einsum("vkl,vl->vk", R_v, V_bind) + t_v

        if slide_lids:
            delta_lid = torch.zeros_like(V_world)
            for side in ("right", "left"):
                idx = self.eyelid_keepabove[side]
                if len(idx) == 0:
                    continue
                chk_dir, chk_dist, surf_r = self._two_sphere_surface_offsets(V_world, side, idx, detach_eye=True)
                r_min = surf_r + 0.55
                push = F_nn.softplus((r_min - chk_dist) * 4.0) * 0.25
                delta_lid = delta_lid.index_add(0, idx, chk_dir * push[:, None])
            V_world = V_world + delta_lid

        if self.contact is not None:
            V_world = self.contact.tuck(V_world)
            if slide_lids:
                V_world = self.contact.globe(V_world, R_world[1, :, 2])
        return V_world, t_world, R_world


class RegionalMLP(nn.Module):
    """Smooth linear + regularized soft-residual basis predictor, strictly zero at neutral."""

    def __init__(self, in_dim: int, k_out: int, hidden: int = 128, scale_in: float = 3.5):
        super().__init__()
        self.scale_in = float(scale_in)
        self.lin = nn.Linear(in_dim, k_out, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, k_out),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("z0", torch.zeros(in_dim))

    def forward(self, z: torch.Tensor):
        z_n = z / self.scale_in
        lin_raw = self.lin(z_n)
        nl_raw = self.net(z_n) - self.net(self.z0)
        raw = lin_raw + 0.35 * nl_raw
        psi = 1.5 * torch.tanh(raw / 1.5)
        mlp_reg = 2e-4 * raw.square().mean() + 4e-4 * nl_raw.square().mean()
        return psi, mlp_reg


class BlockDiagonalDeltas(nn.Module):
    """5 disjoint regional basis pools bound directly to parent surface splats."""

    SPECS = [
        (0, 100, 16, slice(0, 100), 3.5),
        (1, 100, 16, slice(100, 200), 3.5),
        (2, 200, 12, slice(0, 200), 3.5),
        (3, 150, 20, slice(200, 350), 3.5),
        (4, 32, 8, slice(350, 382), 14.0),
    ]

    def __init__(self, state_dict: dict[str, torch.Tensor], device: torch.device | str = "cuda"):
        super().__init__()
        dev = torch.device(device)
        self.specs = list(self.SPECS)
        self.mlps = nn.ModuleList(
            [RegionalMLP(in_d, k_d, hidden=128, scale_in=s_in).to(dev) for (_, in_d, k_d, _, s_in) in self.specs]
        )
        self.comp_ao_logit = nn.Parameter(torch.full((4,), -2.2, dtype=torch.float32, device=dev))
        self.bases = nn.ParameterList()
        self.reg_indices = []
        for r_id, _, k_d, _, _ in self.specs:
            idx = state_dict[f"idx_{r_id}"].to(dev)
            w_r = state_dict[f"w_{r_id}"].to(dev)
            mu_amp = state_dict[f"mu_amp_{r_id}"].to(dev)
            ls_amp = state_dict[f"ls_amp_{r_id}"].to(dev)
            sk_r = state_dict[f"sk_{r_id}"].to(dev)
            self.reg_indices.append(idx)
            self.register_buffer(f"idx_{r_id}", idx)
            self.register_buffer(f"w_{r_id}", w_r)
            self.register_buffer(f"mu_amp_{r_id}", mu_amp)
            self.register_buffer(f"ls_amp_{r_id}", ls_amp)
            self.register_buffer(f"sk_{r_id}", sk_r)
            self.bases.append(nn.Parameter(torch.empty((len(idx), k_d, 11), dtype=torch.float32, device=dev)))
        self.load_state_dict(state_dict, strict=True)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def compression_ao(self, eps_comp: torch.Tensor, N: int) -> torch.Tensor:
        ao = torch.ones((N, 1), device=eps_comp.device, dtype=eps_comp.dtype)
        gammas = self.comp_ao_logit.sigmoid() * 0.45
        for r_id in range(4):
            idx = getattr(self, f"idx_{r_id}")
            if len(idx) == 0:
                continue
            w_r = getattr(self, f"w_{r_id}")
            sk_r = getattr(self, f"sk_{r_id}")
            dark = (gammas[r_id] * eps_comp[idx, None] * w_r * sk_r).clamp(0.0, 0.40)
            ao = ao.index_add(0, idx, -dark)
        return ao.clamp(0.55, 1.0)

    def evaluate(self, expr: torch.Tensor, N: int):
        e = torch.cat(
            [expr[:350].clamp(-FACE_LIMIT, FACE_LIMIT), expr[350:382].clamp(-14.0, 14.0), expr[382:].clamp(-3.5, 3.5)],
            dim=0,
        )
        dev = e.device
        d_mu = torch.zeros(N, 3, device=dev)
        d_rot = torch.zeros(N, 3, device=dev)
        d_ls = torch.zeros(N, 2, device=dev)
        d_rgb = torch.zeros(N, 3, device=dev)
        reg_loss = e.new_tensor(0.0)
        mlp_reg_tot = e.new_tensor(0.0)
        for r_id, _, _, sl, _ in self.specs:
            idx = getattr(self, f"idx_{r_id}")
            if len(idx) == 0:
                continue
            w_r = getattr(self, f"w_{r_id}")
            mu_amp = getattr(self, f"mu_amp_{r_id}")
            ls_amp = getattr(self, f"ls_amp_{r_id}")
            psi, m_reg = self.mlps[r_id](e[sl])
            B = self.bases[r_id]
            delta = torch.einsum("k,mkc->mc", psi, B)
            mu_r = torch.tanh(delta[:, 0:3]) * mu_amp * w_r
            rot_r = torch.tanh(delta[:, 3:6]) * 0.35 * w_r
            ls_r = torch.tanh(delta[:, 6:8]) * ls_amp * w_r
            rgb_r = torch.tanh(delta[:, 8:11]) * 0.20 * w_r
            d_mu = d_mu.index_add(0, idx, mu_r)
            d_rot = d_rot.index_add(0, idx, rot_r)
            d_ls = d_ls.index_add(0, idx, ls_r)
            d_rgb = d_rgb.index_add(0, idx, rgb_r)
            reg_loss = reg_loss + (
                mu_r.square().mean() + 0.5 * rgb_r.square().mean() + 0.2 * rot_r.square().mean() + 0.6 * ls_r.square().mean()
            )
            mlp_reg_tot = mlp_reg_tot + m_reg
        return d_mu, d_rot, d_ls, d_rgb, reg_loss * 2e-3 + mlp_reg_tot


class BaseAvatarState(nn.Module):
    """Lightweight parent-splat state loaded directly from stage2.pt (zero legacy training deps)."""

    def __init__(
        self, rig: OfficialGNMRig, ckpt: dict, device: torch.device | str = "cuda", *, training: bool = False,
    ):
        super().__init__()
        self.rig = rig
        dev = torch.device(device)
        msd = ckpt["model"]
        self.register_buffer("binding", ckpt["binding"].to(dev))
        self.register_buffer("part_id", ckpt["part_id"].to(dev))
        self.register_buffer("mu_local", msd["mu_local"].to(dev))
        self.register_buffer("bg", msd["bg"].to(dev))
        self.register_buffer("jbs_self_logit", msd["jbs_self_logit"].to(dev))
        self.register_buffer("lid_ao_w", msd["lid_ao_w"].to(dev))
        self.register_buffer("lid_ao_log_sig", msd["lid_ao_log_sig"].to(dev))
        if training:
            # The fitted parent is frozen. Canonical optimization makes its own
            # world-space leaves. Playback only needs the compact state above.
            n = len(self.binding)
            shapes = {
                "q_local": (n, 4), "log_s_local": (n, 2), "op_logit": (n,),
                "sh0": (n, 1, 3), "shN": (n, 15, 3),
            }
            for key, shape in shapes.items():
                t = msd.get(key)
                if not isinstance(t, torch.Tensor) or t.shape != shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                    raise ValueError(f"Expected finite stage2 {key} with shape {shape} and dtype float32")
                self.register_buffer(key, t.detach().to(dev))
            caps = msd.get("max_scale_tbl")
            if (not isinstance(caps, torch.Tensor) or caps.ndim != 1 or caps.dtype != torch.float32
                    or not torch.isfinite(caps).all() or (caps <= 0).any()
                    or (self.part_id < 0).any() or (self.part_id >= len(caps)).any()):
                raise ValueError("Expected positive stage2 max_scale_tbl covering every parent part")
            self.register_buffer("max_scale_tbl", caps.detach().to(dev))
        self.rebuild_index_buffers()
        self.eval()

    def rebuild_index_buffers(self) -> None:
        eye_idx = torch.nonzero(self.part_id == PART_EYE_INNER, as_tuple=False).reshape(-1)
        tri_c_x = self.rig.T_c[self.binding[eye_idx], 0]
        self.register_buffer("eye_right_idx", eye_idx[tri_c_x <= 4.0].contiguous(), persistent=False)
        self.register_buffer("eye_left_idx", eye_idx[tri_c_x > 4.0].contiguous(), persistent=False)
        self.register_buffer(
            "cornea_idx",
            torch.nonzero(self.part_id == PART_CORNEA, as_tuple=False).reshape(-1).contiguous(),
            persistent=False,
        )

    def _lid_ao_side(self, pts: torch.Tensor, V_def: torch.Tensor, side_i: int) -> torch.Tensor:
        w_up = self.lid_ao_w[0].sigmoid() * 0.75
        w_lo = self.lid_ao_w[1].sigmoid() * 0.45
        sig_up, sig_lo = self.lid_ao_log_sig.exp().clamp(0.5, 8.0).unbind(0)
        u_idx, l_idx = self.rig.eye_rim_tensors[side_i]
        d_up = torch.cdist(pts, V_def[u_idx]).min(dim=1).values
        d_lo = torch.cdist(pts, V_def[l_idx]).min(dim=1).values
        a_side = 1.0 - w_up * torch.exp(-0.5 * (d_up / sig_up).square()) - w_lo * torch.exp(-0.5 * (d_lo / sig_lo).square())
        return a_side.clamp(0.25, 1.0)[:, None]

    def _corneal_refraction_shift(self, pts: torch.Tensor, V_def: torch.Tensor, cam_pos: torch.Tensor, side: str) -> torch.Tensor:
        V_eye = V_def.detach()
        s0, s1 = SCLERA_SIDE_INDICES[side]
        p_s0, p_s1 = V_eye[s0], V_eye[s1]
        p_apex = V_eye[CORNEAL_APEX_INDEX[side]]
        p_limb = V_eye[LIMBUS_POINT_INDEX[side]]
        c_e = 0.5 * (p_s0 + p_s1)
        g_hat = F_nn.normalize(p_apex - c_e, dim=-1, eps=1e-8)
        limb_dir = F_nn.normalize(p_limb - c_e, dim=-1, eps=1e-8)
        limb_cos = (g_hat * limb_dir).sum()

        rel = pts - c_e[None, :]
        rel_dir = F_nn.normalize(rel, dim=-1, eps=1e-8)
        cos_a = (rel_dir * g_hat[None, :]).sum(dim=-1)
        t_iris = ((cos_a - limb_cos) / 0.08).clamp(0.0, 1.0)
        m_iris = (t_iris * t_iris * (3.0 - 2.0 * t_iris))[:, None]

        wo = F_nn.normalize(cam_pos[None, :] - pts, dim=-1, eps=1e-8)
        c1 = (wo * g_hat[None, :]).sum(dim=-1, keepdim=True).clamp(0.15, 1.0)
        wo_tan = wo - c1 * g_hat[None, :]
        return m_iris * (0.65 * g_hat[None, :] + 0.42 * (1.0 - c1) * wo_tan)


def cage_unit(a: torch.Tensor) -> torch.Tensor:
    a = a.clamp(0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def cage_weight(x: torch.Tensor) -> torch.Tensor:
    """Continuous head-local cranial weight: locks scalp behind brow without seam jumps."""
    return cage_unit((x[:, 1] + 36.0) / 17.0) * cage_unit((-x[:, 2] - 12.0) / 26.0)


def upper_basis(r: OfficialGNMRig, subject_path: Path) -> torch.Tensor:
    raw = torch.as_tensor(np.load(subject_path)["basis"], device=r.device, dtype=torch.float32)
    raw[:200] *= cage_weight(r.V_rest)[None, :, None]
    return raw.reshape(383, -1)


def rest_positions(m: BaseAvatarState) -> torch.Tensor:
    b = m.binding
    return m.rig.T_c[b] + (m.rig.R_c[b] @ (m.mu_local * m.rig.k_c[b, None]).unsqueeze(2)).squeeze(2)


class BoundedDetail:
    """Cranial-cage-bounded wrapper over parent BlockDiagonalDeltas."""

    def __init__(self, m: BaseAvatarState, D: BlockDiagonalDeltas):
        self.d = D
        self.w = cage_weight(rest_positions(m))[:, None]

    def deploy(self, e: torch.Tensor, n: int):
        e = torch.cat((e[:350].clamp(-FACE_LIMIT, FACE_LIMIT), e[350:382].clamp(-14.0, 14.0), e[382:].clamp(-3.5, 3.5)))
        full = e.new_zeros((n, 11))
        for j, _, _, sl, _ in self.d.specs:
            idx = getattr(self.d, f"idx_{j}")
            w = getattr(self.d, f"w_{j}")
            a = getattr(self.d, f"mu_amp_{j}")
            b = getattr(self.d, f"ls_amp_{j}")
            activation = self.d.mlps[j](e[sl])[0]
            z = torch.einsum("k,mkc->mc", activation, self.d.bases[j]).tanh()
            val = torch.cat((z[:, :3] * a, z[:, 3:6] * 0.35, z[:, 6:8] * b, z[:, 8:] * 0.20), 1)
            full.index_add_(0, idx, val * w)
        return (*full.split((3, 3, 2, 3), 1), e.new_zeros(()))

    def evaluate(self, e: torch.Tensor, n: int):
        if e.is_cuda and torch.cuda.is_current_stream_capturing():
            *out, loss = self.deploy(e, n)
        else:
            *out, loss = self.d.evaluate(e, n)
        return (*[item * self.w for item in out], loss)

    def compression_ao(self, eps: torch.Tensor, n: int) -> torch.Tensor:
        return 1.0 + (self.d.compression_ao(eps, n) - 1.0) * self.w


def bind_cage(r: OfficialGNMRig, m: BaseAvatarState, D: BlockDiagonalDeltas, subject_path: Path) -> BoundedDetail:
    r.B_exp = upper_basis(r, subject_path)
    r.B_exp_np = r.B_exp.detach().reshape(383, -1, 3).cpu().numpy()
    if r.openxr_basis_cap is not None:
        r.openxr_basis_cap = (r.openxr_basis_cap.reshape(68, -1, 3) * cage_weight(r.V_rest)[None, :, None]).reshape(68, -1)
    return BoundedDetail(m, D)


def load_base_state(ctx: AssetContext, device: torch.device | str = "cuda", *, training: bool = False):
    """Load the rig, parent field, deltas and poses from stage2.pt.

    Use training=True for the full parent field required by seed_canonical
    and mobile rest recombination, including learned opacity and SH3 colors.
    """
    dev = torch.device(device)
    rig = OfficialGNMRig(ctx, device=dev)
    ckpt = torch.load(ctx.resolve_stage2(), map_location=dev, weights_only=True)
    avatar = BaseAvatarState(rig, ckpt, device=dev, training=training)
    deltas = BlockDiagonalDeltas(ckpt["deltas"], device=dev)
    poses = {}
    if "e_dyn" in ckpt:
        poses["e_dyn"] = ckpt["e_dyn"].to(dev)
    if "g_dyn" in ckpt:
        poses["g_dyn"] = ckpt["g_dyn"].to(dev)
    if "stereo_e" in ckpt:
        poses["stereo_e"] = {int(k): v.to(dev) for k, v in ckpt["stereo_e"].items()}
    if "stereo_g" in ckpt:
        poses["stereo_g"] = {int(k): v.to(dev) for k, v in ckpt["stereo_g"].items()}
    return rig, avatar, deltas, poses

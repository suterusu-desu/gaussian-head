"""Differentiable PyTorch google/GNM v4 anatomical rig, FK/LBS, collision barriers, and polar frame math.

Faithfully implements the full google/GNM v4 deformation stack in head-local capture millimetres:
- 4-joint Forward Kinematics + Linear Blend Skinning (root, head/neck, left_eye, right_eye)
  with independent or conjugate gaze angles.
- All 13 strict anatomical part IDs with non-cross-seam same-part JBS neighborhood adjacency.
- Official Apache-2.0 google/GNM v4 fitter vertex groups (corneas, sclera_exteriors,
  eyelid_shrinkwrap, eyelid_keepabove, eyelid_thickness, hockey_mask, mouth_sock, tongue).
- Continuous head-local cranial/forehead support attenuation applied to upper-face modes [0:200]
  so upper-forehead skin stays locked during blinks while brows stay 100% live.
- Branchless CUDAGraph-safe analytical 3x3 inverse, determinant, Rodrigues SO(3) exp/log,
  proper-rotation 3x3 polar decomposition, and closed-form 2D surface polar decomposition
  with smooth repeated-eigenvalue derivative guard and C-infinity stretch clamping [0.48, 2.05].
- Official Apache-2.0 two-sphere sclera + corneal-bulge eyelid sliding and collision loss.
- Official Apache-2.0 5x19 bidirectional sticky_lips interior contact loss and hard/soft seal.
- Rigid SE(3) Kabsch/polar projection of upper and lower dental arches (zero per-tooth shear).
- Calibrated 68-OpenXR blendshape routing through GNM's 383-D PCA manifold + C1 dental-arch
  exterior lip non-penetration barrier (0.000 mm shift at neutral).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .manifest import discover_gnm_model, discover_gnm_vertex_groups_dir

# Official Apache-2.0 google/GNM v4 eyeball anatomical markers (eyeball_collision.py).
SCLERA_SIDE_INDICES: dict[str, tuple[int, int]] = {
    "left": (17094, 17067),
    "right": (17480, 17453),
}
CORNEAL_APEX_INDEX: dict[str, int] = {"left": 17303, "right": 17689}
LIMBUS_POINT_INDEX: dict[str, int] = {"left": 17179, "right": 17565}

# Official Apache-2.0 google/GNM 5x19 interior lip-contact grids (LIP_EDGE_LOOPS[1:-2, 5:-5]).
STICKY_UPPER_LIP_GRID: tuple[int, ...] = (
    10791, 10799, 10800, 10801, 10806, 10807, 10779, 10778, 10710, 12272, 4582, 4650, 4651, 4679, 4678, 4673, 4672, 4671, 4663,
    10797, 10798, 10802, 10803, 10805, 10804, 10777, 10776, 10709, 12285, 4581, 4648, 4649, 4676, 4677, 4675, 4674, 4670, 4669,
    10746, 10750, 10767, 10765, 10762, 10758, 10752, 10755, 10708, 12282, 4580, 4627, 4624, 4630, 4634, 4637, 4639, 4622, 4618,
    10747, 10749, 10768, 10764, 10761, 10759, 10753, 10754, 10707, 12275, 4579, 4626, 4625, 4631, 4633, 4636, 4640, 4621, 4619,
    11892, 11894, 11906, 11904, 11902, 11900, 11897, 11896, 11880, 12277, 5752, 5768, 5769, 5772, 5774, 5776, 5778, 5766, 5764,
)
STICKY_LOWER_LIP_GRID: tuple[int, ...] = (
    4697, 4682, 4683, 4685, 4687, 4690, 4691, 4643, 4642, 4575, 12284, 10703, 10770, 10771, 10819, 10818, 10815, 10813, 10811,
    4680, 4681, 4684, 4686, 4688, 4689, 4692, 4645, 4644, 4576, 12271, 10704, 10772, 10773, 10820, 10817, 10816, 10814, 10812,
    4655, 4656, 4657, 4658, 4659, 4660, 4661, 4647, 4646, 4577, 12280, 10705, 10774, 10775, 10789, 10788, 10787, 10786, 10785,
    4617, 4620, 4623, 4641, 4638, 4635, 4632, 4628, 4629, 4578, 12281, 10706, 10757, 10756, 10760, 10763, 10766, 10769, 10751,
    5763, 5765, 5767, 5779, 5777, 5775, 5773, 5770, 5771, 5753, 12265, 11881, 11899, 11898, 11901, 11903, 11905, 11907, 11895,
)

# Strict 13-part anatomical taxonomy.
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

PART_NAMES: tuple[str, ...] = (
    "skin",
    "hair",
    "lid_upper",
    "lid_lower",
    "lip_upper",
    "lip_lower",
    "eye_inner",
    "cornea",
    "mouth_sock",
    "teeth_upper",
    "teeth_lower",
    "tongue",
    "lash",
)

# Per-part physical world-scale caps in mm (prevents ballooning splats / chin needles).
MAX_WORLD_SCALE_MM = (
    1.25,   # 0 SKIN
    12.50,  # 1 HAIR
    0.95,   # 2 LID_UPPER
    0.95,   # 3 LID_LOWER
    1.00,   # 4 LIP_UPPER
    1.00,   # 5 LIP_LOWER
    1.25,   # 6 EYE_INNER
    1.45,   # 7 CORNEA
    1.80,   # 8 MOUTH_SOCK
    1.35,   # 9 TEETH_UPPER
    1.35,   # 10 TEETH_LOWER
    1.45,   # 11 TONGUE
    1.20,   # 12 LASH
)


def smoothstep(x: torch.Tensor) -> torch.Tensor:
    """C1 cubic smoothstep clamped to [0, 1]."""
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bounded_stretch(s: torch.Tensor, low: float = 0.48, high: float = 2.05) -> torch.Tensor:
    """C-infinity soft clamp on singular stretches with tiny rest deviation."""
    return s + F.softplus(low - s, beta=24.0) - F.softplus(s - high, beta=16.0)


def inv_3x3_closed(M: torch.Tensor) -> torch.Tensor:
    """Branchless analytical 3x3 inverse via cofactors (zero cuSOLVER -> CUDAGraph-safe)."""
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
    """Branchless analytical 3x3 determinant (CUDAGraph-safe)."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def rodrigues(axis_angle: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Rodrigues rotation SO(3) for (..., 3) axis-angle vectors."""
    theta2 = (axis_angle * axis_angle).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(
        small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12)
    )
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
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).expand_as(K)
    return eye + a[..., None] * K + b[..., None] * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """NaN-free closed-form logarithm SO(3) -> so(3) axis-angle (..., 3)."""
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
    cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.atan2(sin_t, cos_t)
    scale = torch.where(sin_sq < 1e-7, 1.0 + sin_sq / 6.0, theta / sin_t)
    return vee * scale[..., None]


def quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    """Convert (..., 4) wxyz quaternions to (..., 3, 3) proper rotation matrices."""
    q = F.normalize(quats, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Branchless Shepperd-style conversion of (..., 3, 3) SO(3) matrices to (..., 4) wxyz quats."""
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    t = r00 + r11 + r22
    q0 = torch.stack([1.0 + t, r21 - r12, r02 - r20, r10 - r01], dim=-1)
    q1 = torch.stack([r21 - r12, 1.0 + r00 - r11 - r22, r01 + r10, r02 + r20], dim=-1)
    q2 = torch.stack([r02 - r20, r01 + r10, 1.0 - r00 + r11 - r22, r12 + r21], dim=-1)
    q3 = torch.stack([r10 - r01, r02 + r20, r12 + r21, 1.0 - r00 - r11 + r22], dim=-1)
    q = torch.where((t > 0.0)[..., None], q0, q3)
    q = torch.where(((t <= 0.0) & (r00 >= r11) & (r00 >= r22))[..., None], q1, q)
    q = torch.where(((t <= 0.0) & (r11 > r00) & (r11 >= r22))[..., None], q2, q)
    return F.normalize(q, dim=-1, eps=1e-8)


def polar_decompose_3x3(
    F_mat: torch.Tensor, iterations: int = 8, *, assume_proper: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable proper-rotation polar decomposition F = R @ S (det(R) = +1, CUDAGraph-safe).

    Uses scaled Higham Newton-Schulz iterations with cofactor inverse (zero cuSOLVER calls
    and zero GPU-to-CPU sync when `assume_proper=True` or inside a CUDA Graph capture),
    falling back smoothly to exact SVD when matrices are near-singular or improper outside
    CUDA Graph capture.
    """
    R = F_mat
    capturing = bool(F_mat.is_cuda and torch.cuda.is_current_stream_capturing())
    if not assume_proper and not capturing:
        det0 = det_3x3_closed(R)
        if torch.any(det0 <= 1e-7):
            U, _, Vh = torch.linalg.svd(F_mat)
            R_svd = U @ Vh
            neg = det_3x3_closed(R_svd) < 0.0
            if torch.any(neg):
                U_fix = U.clone()
                U_fix[neg, :, -1] = -U_fix[neg, :, -1]
                R_svd = U_fix @ Vh
            S_svd = R_svd.transpose(-1, -2) @ F_mat
            S_svd = 0.5 * (S_svd + S_svd.transpose(-1, -2))
            return R_svd, S_svd
    elif capturing or assume_proper:
        eye = torch.eye(3, device=R.device, dtype=R.dtype)
        R = R + 1e-6 * eye

    for _ in range(iterations):
        R_inv_t = inv_3x3_closed(R).transpose(-1, -2)
        gamma = (
            (R_inv_t.square().sum(dim=(-1, -2)) / R.square().sum(dim=(-1, -2)).clamp_min(1e-12))
            .pow(0.25)
            .clamp(0.25, 4.0)
        )
        R = 0.5 * (gamma[..., None, None] * R + R_inv_t / gamma[..., None, None])
    S = R.transpose(-1, -2) @ F_mat
    S = 0.5 * (S + S.transpose(-1, -2))
    return R, S


def cranial_support_weight(
    positions_mm: torch.Tensor,
    *,
    forehead_cutoff_y_mm: float = -36.0,
    forehead_band_mm: float = 17.0,
    cranial_cutoff_z_mm: float = -12.0,
    cranial_band_mm: float = 26.0,
) -> torch.Tensor:
    """Continuous head-local expression gate independent of part labels or hockey-mask seams.

    GNM capture convention (mm): +Y points downward toward chin, -Z points forward out of face.
    Above forehead_cutoff_y_mm or behind cranial_cutoff_z_mm, weights smoothly attenuate to 0.0
    so upper-face modes never pull the hairline or crown while the brow stays 100% live.
    """
    wy = smoothstep((positions_mm[:, 1] - forehead_cutoff_y_mm) / max(forehead_band_mm, 1e-6))
    wz = smoothstep((-positions_mm[:, 2] - cranial_cutoff_z_mm) / max(cranial_band_mm, 1e-6))
    return wy * wz


def rigidify_arch(
    V_rest: torch.Tensor, V_def: torch.Tensor, arch_indices: torch.Tensor
) -> torch.Tensor:
    """Project deformed dental-arch vertices onto exact rigid SE(3) motion (zero tooth shear)."""
    if len(arch_indices) < 3:
        return V_def
    ref_pts = V_rest[arch_indices]
    cur_pts = V_def[arch_indices]
    ref_c = ref_pts.mean(dim=0)
    cur_c = cur_pts.mean(dim=0)
    ref = ref_pts - ref_c
    cur = cur_pts - cur_c
    # Solve least-squares affine -> proper polar rotation R without singular-vector sign flips.
    cov = cur.T @ ref
    R, _ = polar_decompose_3x3(cov.unsqueeze(0), assume_proper=True)
    rigid = ref @ R[0].T + cur_c
    return V_def.index_copy(0, arch_indices, rigid)


def triangle_frames(
    V: torch.Tensor, F_idx: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-triangle edge frame E, centroid T_c, orthonormal R_c, scale k_c, normal n."""
    v0, v1, v2 = V[F_idx].unbind(1)
    e1 = v1 - v0
    e2 = v2 - v0
    cross = torch.linalg.cross(e1, e2, dim=-1)
    cross_norm = cross.norm(dim=-1).clamp_min(1e-7)
    e1_norm = e1.norm(dim=-1).clamp_min(1e-7)
    n = cross / cross_norm[:, None]
    k = 0.5 * (e1_norm + cross_norm / e1_norm)
    E = torch.stack([e1, e2, n * k[:, None]], dim=-1)
    T_c = (v0 + v1 + v2) / 3.0
    c1 = e1 / e1_norm[:, None]
    c2 = torch.linalg.cross(n, c1, dim=-1)
    R_c = torch.stack([c1, c2, n], dim=-1)
    return E, T_c, R_c, k, n


def surface_polar_factors(
    V_def: torch.Tensor,
    F_idx: torch.Tensor,
    E_c_inv: torch.Tensor,
    R_c: torch.Tensor,
    *,
    low_stretch: float = 0.48,
    high_stretch: float = 2.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form differentiable 2D surface polar decomposition with smooth stretch bounds.

    Maps unit rest material tangents to deformed tangents via L, computes P = sqrt(L^T L)
    in closed form without dividing by near-zero eigenvalue gaps, soft-clamps singular
    stretches to [low_stretch, high_stretch], and returns (J, U, T_c, minor, major).
    """
    E_d, T_c, _, _, n = triangle_frames(V_def, F_idx)
    T0 = R_c[:, :, :2]
    L = (E_d @ E_c_inv) @ T0
    u, v = L.unbind(-1)
    a = (u * u).sum(-1)
    b = (u * v).sum(-1)
    c = (v * v).sum(-1)
    det = torch.linalg.cross(u, v, dim=1).norm(dim=1).clamp_min(1e-7)
    tr = (a + c + 2.0 * det).clamp_min(1e-10).sqrt()
    A = (a + det) / tr
    B = b / tr
    C = (c + det) / tr

    uh = F.normalize((C[:, None] * u - B[:, None] * v) / det[:, None], dim=1, eps=1e-8)
    vh = torch.linalg.cross(n, uh, dim=1)
    R_def = torch.stack([uh, vh, n], dim=2)
    U = R_def @ R_c.transpose(1, 2)

    mid = 0.5 * tr
    gap = (0.25 * (A - C).square() + B.square() + 1e-10).sqrt()
    minor = mid - gap
    major = mid + gap
    lo = bounded_stretch(minor, low=low_stretch, high=high_stretch)
    hi = bounded_stretch(major, low=low_stretch, high=high_stretch)
    factor = (hi - lo) / (2.0 * gap)
    df = torch.sigmoid(24.0 * (mid - low_stretch)) - torch.sigmoid(16.0 * (mid - high_stretch))
    factor = torch.where(gap < 1e-3, df, factor)

    g = 0.5 * (hi + lo)
    P11 = g + factor * (A - mid)
    P22 = g + factor * (C - mid)
    P12 = factor * B
    s1 = P11[:, None] * uh + P12[:, None] * vh
    s2 = P22[:, None] * vh + P12[:, None] * uh
    J = torch.stack((s1, s2, n), dim=-1) @ R_c.transpose(1, 2)
    return J, U, T_c, minor, major


def blend_polar_frames(
    J: torch.Tensor,
    U: torch.Tensor,
    nbr_idx: torch.Tensor,
    kernel: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend per-triangle polar Jacobians and re-orthogonalize rotations across same-part neighbors."""
    if kernel is None:
        return J, U
    packed = torch.cat((J.reshape(-1, 9), U.reshape(-1, 9)), dim=1)
    average = (packed[nbr_idx] * kernel[..., None]).sum(dim=1)
    J_avg, rot = average.reshape(-1, 2, 3, 3).unbind(1)
    x = F.normalize(rot[:, :, 0], dim=1, eps=1e-8)
    z = F.normalize(torch.linalg.cross(x, rot[:, :, 1], dim=1), dim=1, eps=1e-8)
    U_orth = torch.stack([x, torch.linalg.cross(z, x, dim=1), z], dim=2)
    return J_avg, U_orth


def ordered_eye_rims(V: np.ndarray, F_np: np.ndarray, G: dict[str, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract ordered upper and lower eyelid margin polylines [(right_u, right_l), (left_u, left_l)]."""
    if "skin_exterior" not in G or "eye_sockets" not in G:
        return []
    ext_f = F_np[G["skin_exterior"][F_np].all(1)]
    sock_f = F_np[G["eye_sockets"][F_np].all(1)]
    rim = np.intersect1d(np.unique(ext_f), np.unique(sock_f))
    if len(rim) == 0:
        return []
    mid_x = float(np.median(V[:, 0]))
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for side in range(2):  # 0: right_eye (x <= mid_x), 1: left_eye (x > mid_x)
        ids = rim[(V[rim, 0] > mid_x) == bool(side)]
        if len(ids) < 4:
            result.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
            continue
        f_b = F_np[(G["eye_sockets"][F_np].sum(1) >= 1) & (G["skin_exterior"][F_np].sum(1) >= 2)]
        edges = []
        id_set = set(ids.tolist())
        for tri in f_b:
            in_rim = [int(v) for v in tri if int(v) in id_set]
            if len(in_rim) == 2:
                edges.append(tuple(sorted(in_rim)))
        edges_arr = np.array(sorted(set(edges)), dtype=np.int64)
        if len(edges_arr) == 0:
            result.append((ids, ids))
            continue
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


def build_same_part_adjacency(
    triangles: np.ndarray, tri_part_id: np.ndarray, max_deg: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Build non-cross-seam 1-ring same-part triangle adjacency for JBS blending."""
    F_np = np.asarray(triangles, dtype=np.int64)
    part = np.asarray(tri_part_id, dtype=np.int64)
    edge_to_tris: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F_np):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(key, []).append(fi)
    nbrs: list[list[int]] = [[] for _ in range(len(F_np))]
    for tris in edge_to_tris.values():
        if len(tris) == 2:
            i, j = tris
            if part[i] == part[j]:
                nbrs[i].append(j)
                nbrs[j].append(i)
    idx = np.zeros((len(F_np), max_deg), dtype=np.int64)
    mask = np.zeros((len(F_np), max_deg), dtype=np.float32)
    for fi in range(len(F_np)):
        idx[fi, 0] = fi
        mask[fi, 0] = 1.0
        for k, nb in enumerate(nbrs[fi][: max_deg - 1]):
            idx[fi, k + 1] = nb
            mask[fi, k + 1] = 1.0
    return idx, mask


def sticky_lips_seal(
    V: torch.Tensor,
    upper_grid: torch.Tensor,
    lower_grid: torch.Tensor,
    *,
    gap_threshold_mm: float = 1.5,
    strength: float = 1.0,
) -> torch.Tensor:
    """Smooth bidirectional interior lip-contact seal over paired 5x19 grids."""
    if len(upper_grid) == 0 or len(upper_grid) != len(lower_grid):
        return V
    pu = V[upper_grid]
    pl = V[lower_grid]
    gap_y = pl[:, 1] - pu[:, 1]
    w = max(0.0, min(1.0, strength)) * (1.0 - smoothstep(gap_y / max(gap_threshold_mm, 1e-6)))
    mid = 0.5 * (pu + pl)
    out = V.index_copy(0, upper_grid, pu + w[:, None] * (mid - pu))
    out = out.index_copy(0, lower_grid, pl + w[:, None] * (mid - pl))
    return out


class GNMRig(nn.Module):
    """Differentiable PyTorch google/GNM v4 FK + LBS + OpenXR + two-sphere eyelid + dental rig.

    Works identically on real google/GNM v4 models (`GNMRig.from_gnm_npz(...)`) and on
    small synthetic test meshes (`GNMRig.from_arrays(...)`).
    """

    def __init__(
        self,
        V_rest: np.ndarray,
        F_np: np.ndarray,
        B_exp: np.ndarray,
        *,
        W_lbs: np.ndarray | None = None,
        parents: list[int] | None = None,
        J_rest: np.ndarray | None = None,
        vertex_groups: dict[str, np.ndarray] | None = None,
        tri_part_id: np.ndarray | None = None,
        mirror_indices: np.ndarray | None = None,
        openxr_names: list[str] | None = None,
        openxr_W: np.ndarray | None = None,
        openxr_basis_cap: np.ndarray | None = None,
        forehead_cutoff_y_mm: float = -36.0,
        forehead_band_mm: float = 17.0,
        cranial_cutoff_z_mm: float = -12.0,
        cranial_band_mm: float = 26.0,
        upper_face_mode_count: int = 200,
        attenuate_cranial: bool = True,
        jbs_self_logit: float = 1.5,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.device_ref = torch.device(device)
        self.V_rest_np = np.asarray(V_rest, dtype=np.float32)
        self.F_np = np.asarray(F_np, dtype=np.int64)
        self.B_exp_np = np.asarray(B_exp, dtype=np.float32).copy()
        self.num_vertices = int(self.V_rest_np.shape[0])
        self.num_faces = int(self.F_np.shape[0])
        self.expr_dim = int(self.B_exp_np.shape[0])
        self.forehead_cutoff_y_mm = float(forehead_cutoff_y_mm)
        self.forehead_band_mm = float(forehead_band_mm)
        self.cranial_cutoff_z_mm = float(cranial_cutoff_z_mm)
        self.cranial_band_mm = float(cranial_band_mm)
        self.upper_face_mode_count = int(min(upper_face_mode_count, self.expr_dim))

        self.G: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=bool) for k, v in (vertex_groups or {}).items()
        }
        self.mirror_np = (
            np.asarray(mirror_indices, dtype=np.int64)
            if mirror_indices is not None
            else np.arange(self.num_vertices, dtype=np.int64)
        )

        # Default 4-joint hierarchy: 0=root, 1=head/neck, 2=left_eye, 3=right_eye.
        if W_lbs is None:
            W_lbs_arr = np.zeros((4, self.num_vertices), dtype=np.float32)
            W_lbs_arr[1, :] = 1.0
        else:
            W_lbs_arr = np.asarray(W_lbs, dtype=np.float32)
        self.W_lbs_np = W_lbs_arr
        self.parents = list(parents) if parents is not None else [-1, 0, 1, 1]
        if J_rest is None:
            center = self.V_rest_np.mean(axis=0)
            J_rest_arr = np.tile(center[None, :], (4, 1)).astype(np.float32)
        else:
            J_rest_arr = np.asarray(J_rest, dtype=np.float32)
        self.J_rest_np = J_rest_arr

        # Continuous head-local cranial/forehead support weights (always computed for gates/audits;
        # multiplied into upper-face modes [0:200] unless already pre-attenuated in a saved checkpoint).
        w_cran = cranial_support_weight(
            torch.as_tensor(self.V_rest_np, dtype=torch.float32),
            forehead_cutoff_y_mm=self.forehead_cutoff_y_mm,
            forehead_band_mm=self.forehead_band_mm,
            cranial_cutoff_z_mm=self.cranial_cutoff_z_mm,
            cranial_band_mm=self.cranial_band_mm,
        ).numpy()
        if attenuate_cranial and self.upper_face_mode_count > 0:
            self.B_exp_np[: self.upper_face_mode_count] *= w_cran[None, :, None]

        # Triangle anatomical part classification & same-part JBS adjacency.
        self.tri_part_np = (
            np.asarray(tri_part_id, dtype=np.int64)
            if tri_part_id is not None
            else self._classify_triangles()
        )
        self.nbr_idx_np, self.nbr_mask_np = build_same_part_adjacency(
            self.F_np, self.tri_part_np, max_deg=6
        )
        self.eye_rims = ordered_eye_rims(self.V_rest_np, self.F_np, self.G)

        # Register core tensors as non-persistent/persistent buffers on target device.
        dev = self.device_ref
        self.register_buffer("F_idx", torch.as_tensor(self.F_np, dtype=torch.long, device=dev))
        self.register_buffer("V_rest", torch.as_tensor(self.V_rest_np, dtype=torch.float32, device=dev))
        self.register_buffer(
            "B_exp",
            torch.as_tensor(self.B_exp_np.reshape(self.expr_dim, -1), dtype=torch.float32, device=dev),
        )
        self.register_buffer("W_lbs", torch.as_tensor(self.W_lbs_np, dtype=torch.float32, device=dev))
        self.register_buffer("J_rest", torch.as_tensor(self.J_rest_np, dtype=torch.float32, device=dev))
        self.register_buffer("tri_part", torch.as_tensor(self.tri_part_np, dtype=torch.long, device=dev))
        self.register_buffer("nbr_idx", torch.as_tensor(self.nbr_idx_np, dtype=torch.long, device=dev))
        self.register_buffer("nbr_mask", torch.as_tensor(self.nbr_mask_np, dtype=torch.float32, device=dev))
        self.register_buffer("cranial_weights", torch.as_tensor(w_cran, dtype=torch.float32, device=dev))

        logits = torch.zeros_like(self.nbr_mask)
        logits[:, 0] = float(jbs_self_logit)
        kernel = torch.softmax(logits.masked_fill(self.nbr_mask < 0.5, -1e9), dim=-1)
        self.register_buffer("jbs_kernel", kernel)

        # Precompute canonical triangle frames.
        E_c, T_c, R_c, k_c, n_c = triangle_frames(self.V_rest, self.F_idx)
        self.register_buffer("E_c_inv", inv_3x3_closed(E_c))
        self.register_buffer("T_c", T_c)
        self.register_buffer("R_c", R_c)
        self.register_buffer("k_c", k_c)
        self.register_buffer("n_c", n_c)

        # Dental arch indices for SE(3) rigidification.
        u_teeth = np.flatnonzero(self.G.get("upper_teeth_and_gums", np.zeros(self.num_vertices, bool)))
        l_teeth = np.flatnonzero(self.G.get("lower_teeth_and_gums", np.zeros(self.num_vertices, bool)))
        self.register_buffer("upper_teeth_idx", torch.as_tensor(u_teeth, dtype=torch.long, device=dev))
        self.register_buffer("lower_teeth_idx", torch.as_tensor(l_teeth, dtype=torch.long, device=dev))

        # Official 5x19 sticky_lips indices (when running on full GNM topology).
        has_gnm_topology = self.num_vertices > max(max(STICKY_UPPER_LIP_GRID), max(STICKY_LOWER_LIP_GRID))
        s_up = np.array(STICKY_UPPER_LIP_GRID, dtype=np.int64) if has_gnm_topology else np.empty(0, dtype=np.int64)
        s_lo = np.array(STICKY_LOWER_LIP_GRID, dtype=np.int64) if has_gnm_topology else np.empty(0, dtype=np.int64)
        self.register_buffer("sticky_up", torch.as_tensor(s_up, dtype=torch.long, device=dev))
        self.register_buffer("sticky_lo", torch.as_tensor(s_lo, dtype=torch.long, device=dev))
        self.has_gnm_eye_markers = self.num_vertices > max(
            max(CORNEAL_APEX_INDEX.values()),
            max(LIMBUS_POINT_INDEX.values()),
            max(max(v) for v in SCLERA_SIDE_INDICES.values()),
        )

        # Official eyelid_keepabove / eyelid_shrinkwrap side groups.
        mid_x = float(np.median(self.V_rest_np[:, 0]))
        for side in ("right", "left"):
            side_mask = (
                self.G[side]
                if side in self.G
                else ((self.V_rest_np[:, 0] > mid_x) if side == "left" else (self.V_rest_np[:, 0] <= mid_x))
            )
            ka = (
                np.flatnonzero(side_mask & self.G["eyelid_keepabove"])
                if "eyelid_keepabove" in self.G
                else np.empty(0, dtype=np.int64)
            )
            sw = (
                np.flatnonzero(side_mask & self.G["eyelid_shrinkwrap"])
                if "eyelid_shrinkwrap" in self.G
                else np.empty(0, dtype=np.int64)
            )
            self.register_buffer(f"eyelid_keepabove_{side}", torch.as_tensor(ka, dtype=torch.long, device=dev))
            self.register_buffer(f"eyelid_shrinkwrap_{side}", torch.as_tensor(sw, dtype=torch.long, device=dev))

        # Calibrated 68 OpenXR blendshape adapter (optional).
        self.openxr_names = list(openxr_names) if openxr_names is not None else None
        if openxr_W is not None:
            self.register_buffer("openxr_W", torch.as_tensor(openxr_W, dtype=torch.float32, device=dev))
        else:
            self.openxr_W = None
        if openxr_basis_cap is not None:
            b_oxr = np.asarray(openxr_basis_cap, dtype=np.float32).reshape(-1, self.num_vertices, 3).copy()
            if attenuate_cranial:
                b_oxr *= w_cran[None, :, None]
            self.register_buffer(
                "openxr_basis_cap",
                torch.as_tensor(b_oxr.reshape(b_oxr.shape[0], -1), dtype=torch.float32, device=dev),
            )
        else:
            self.openxr_basis_cap = None
        if self.openxr_names is not None:
            ec_mask = np.zeros(len(self.openxr_names), dtype=np.float32)
            for nm in ("eyes_closed_l", "eyes_closed_r"):
                if nm in self.openxr_names:
                    ec_mask[self.openxr_names.index(nm)] = 1.0
            self.register_buffer(
                "openxr_eye_close_mask", torch.as_tensor(ec_mask, dtype=torch.float32, device=dev)
            )
        else:
            self.openxr_eye_close_mask = None

        # Precompute C1 dental-arch exterior lip barrier if lip & dental vertex groups are present.
        self._init_dental_arch_barrier()

    @property
    def device(self) -> torch.device:
        return self.V_rest.device

    def _classify_triangles(self) -> np.ndarray:
        F_np, G, V = self.F_np, self.G, self.V_rest_np
        part = np.full(len(F_np), PART_SKIN, dtype=np.int64)
        if "ears" in G:
            part[G["ears"][F_np].any(1)] = PART_HAIR
        if "mouth_sock" in G:
            part[G["mouth_sock"][F_np].any(1)] = PART_MOUTH_SOCK
        if "upper_teeth_and_gums" in G:
            part[G["upper_teeth_and_gums"][F_np].all(1)] = PART_TEETH_UPPER
        if "lower_teeth_and_gums" in G:
            part[G["lower_teeth_and_gums"][F_np].all(1)] = PART_TEETH_LOWER
        if "tongue" in G:
            part[G["tongue"][F_np].all(1)] = PART_TONGUE
        if "eye_interiors" in G:
            part[G["eye_interiors"][F_np].all(1)] = PART_EYE_INNER
        if "corneas" in G:
            part[G["corneas"][F_np].all(1)] = PART_CORNEA
        elif "eye_exteriors" in G:
            part[G["eye_exteriors"][F_np].all(1)] = PART_CORNEA
        if "upper_lip" in G:
            part[G["upper_lip"][F_np].any(1) & (part == PART_SKIN)] = PART_LIP_UPPER
        if "lower_lip" in G:
            part[G["lower_lip"][F_np].any(1) & (part == PART_SKIN)] = PART_LIP_LOWER
        if "eye_sockets" in G:
            eye_y = 0.5 * (self.J_rest_np[2, 1] + self.J_rest_np[3, 1])
            tri_c = V[F_np].mean(1)
            is_sock = G["eye_sockets"][F_np].any(1) & (part == PART_SKIN)
            part[is_sock & (tri_c[:, 1] <= eye_y)] = PART_LID_UPPER
            part[is_sock & (tri_c[:, 1] > eye_y)] = PART_LID_LOWER
        return part

    def _init_dental_arch_barrier(self) -> None:
        G, V0, F_np = self.G, self.V_rest_np, self.F_np
        dev = self.V_rest.device
        required = ("upper_teeth_and_gums", "lower_teeth_and_gums", "upper_lip", "lower_lip")
        if not all(k in G for k in required):
            self.has_dental_barrier = False
            return
        m_lip_u = G["upper_lip"] | G.get("upper_lip_region", np.zeros(self.num_vertices, bool))
        m_lip_l = G["lower_lip"] | G.get("lower_lip_region", np.zeros(self.num_vertices, bool))
        m_msock = G.get("mouth_sock", np.zeros(self.num_vertices, bool))
        tu_idx = np.flatnonzero(G["upper_teeth_and_gums"])
        tl_idx = np.flatnonzero(G["lower_teeth_and_gums"])
        ext_idx = np.flatnonzero((m_lip_u | m_lip_l) & (~m_msock))
        if len(tu_idx) == 0 or len(tl_idx) == 0 or len(ext_idx) == 0:
            self.has_dental_barrier = False
            return

        tu_pts = V0[tu_idx]
        cx0 = float(0.5 * (tu_pts[:, 0].min() + tu_pts[:, 0].max()))
        cz0 = float(tu_pts[:, 2].mean() + 14.0)

        def front_arch_verts(v_idx: np.ndarray) -> np.ndarray:
            pts = V0[v_idx]
            dx, dz = pts[:, 0] - cx0, pts[:, 2] - cz0
            r = np.sqrt(dx * dx + dz * dz)
            ang = np.arctan2(dx, -dz)
            keep: list[int] = []
            abins = np.linspace(-1.3, 1.3, 25)
            ybins = np.linspace(pts[:, 1].min(), pts[:, 1].max() + 1e-4, 5)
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
                        keep.append(int(v_idx[sub[np.argmax(r[sub])]]))
            return np.unique(keep) if keep else v_idx

        arch_idx = np.unique(np.concatenate([front_arch_verts(tu_idx), front_arch_verts(tl_idx)]))

        adj: list[set[int]] = [set() for _ in range(len(V0))]
        for a, b, c in F_np:
            ia, ib, ic = int(a), int(b), int(c)
            adj[ia].update((ib, ic))
            adj[ib].update((ia, ic))
            adj[ic].update((ia, ib))
        ext_ring = set(ext_idx.tolist())
        ms_set = set(np.flatnonzero(m_msock).tolist())
        for _ in range(3):
            nxt: set[int] = set()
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

        self.has_dental_barrier = True
        self.dental_cx0 = cx0
        self.dental_cz0 = cz0
        self.register_buffer("dental_ext_idx", torch.as_tensor(ext_idx, dtype=torch.long, device=dev))
        self.register_buffer("dental_arch_idx", torch.as_tensor(arch_idx, dtype=torch.long, device=dev))
        self.register_buffer("dental_ring_idx", torch.as_tensor(ring_arr, dtype=torch.long, device=dev))
        self.register_buffer("dental_nbr_idx", torch.as_tensor(nbr_idx, dtype=torch.long, device=dev))
        self.register_buffer("dental_nbr_w", torch.as_tensor(nbr_w, dtype=torch.float32, device=dev))

        re0, _, _, ra0, w0 = self._eval_dental_arch(self.V_rest)
        rest_gap = torch.where(
            w0 > 0.05, re0[:, None] - ra0[None, :], torch.full_like(w0, 99.0)
        ).min(dim=1).values
        lip_clear = torch.where(
            rest_gap < 50.0, (rest_gap * 0.92).clamp(0.0, 3.2), torch.zeros_like(rest_gap)
        ).contiguous()
        self.register_buffer("dental_lip_clear", lip_clear)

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
        """C1 non-penetration of exterior lips over the dental arch (0.000 mm shift at neutral)."""
        if not self.has_dental_barrier:
            return V_bind
        re, dxe, dze, ra, w = self._eval_dental_arch(V_bind)
        pen = (w * F.relu(ra[None, :] + self.dental_lip_clear[:, None] - re[:, None])).max(dim=1).values
        push_x = pen * (dxe / re)
        push_z = pen * (dze / re)
        dV = torch.zeros_like(V_bind)
        dV = dV.index_put((self.dental_ext_idx, torch.zeros_like(self.dental_ext_idx)), push_x)
        dV = dV.index_put((self.dental_ext_idx, torch.full_like(self.dental_ext_idx, 2)), push_z)
        for _ in range(3):
            sub = dV[self.dental_ring_idx]
            avg = (sub[self.dental_nbr_idx] * self.dental_nbr_w[:, :, None]).sum(dim=1)
            dV = dV.index_copy(0, self.dental_ring_idx, 0.5 * sub + 0.5 * avg)
        cur_x = dV[self.dental_ext_idx, 0]
        cur_z = dV[self.dental_ext_idx, 2]
        out_x = torch.where(pen > 0.0, torch.maximum(cur_x.abs(), push_x.abs()) * torch.sign(dxe), cur_x)
        out_z = torch.where(pen > 0.0, torch.minimum(cur_z, push_z), cur_z)
        dV = dV.index_put((self.dental_ext_idx, torch.zeros_like(self.dental_ext_idx)), out_x)
        dV = dV.index_put((self.dental_ext_idx, torch.full_like(self.dental_ext_idx, 2)), out_z)
        return V_bind + dV

    def _two_sphere_surface_offsets(
        self,
        V_world: torch.Tensor,
        side: str,
        check_idx: torch.Tensor,
        *,
        detach_eye: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Official Apache-2.0 google/GNM two-sphere sclera + corneal-bulge surface radius (mm)."""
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
        cornea_bulge = F.relu(cornea_offset - sclera_radius)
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

    def eyeball_collision_loss(self, V_world: torch.Tensor, clearance_mm: float = 0.50) -> torch.Tensor:
        """Official google/GNM eyeball-eyelid non-intersection loss (mm^2) on eyelid_keepabove."""
        loss = V_world.new_zeros(())
        if not self.has_gnm_eye_markers:
            return loss
        for side in ("right", "left"):
            ka = getattr(self, f"eyelid_keepabove_{side}")
            if len(ka) > 0:
                _, dist, surf_r = self._two_sphere_surface_offsets(V_world, side, ka)
                pen = F.relu(surf_r + clearance_mm - dist)
                loss = loss + pen.square().mean()
        return loss

    def sticky_lips_loss(self, V_world: torch.Tensor, gap_mm: float = 1.5) -> torch.Tensor:
        """Official google/GNM 5x19 bidirectional sticky_lips cosine ramp penalty."""
        if len(self.sticky_up) == 0:
            return V_world.new_zeros(())
        up = V_world[self.sticky_up]
        lo = V_world[self.sticky_lo]
        d_mat = torch.cdist(up, lo)
        d_u2l = d_mat.min(dim=1).values
        d_l2u = d_mat.min(dim=0).values
        t_u = (d_u2l / gap_mm).clamp(0.0, 1.0)
        t_l = (d_l2u / gap_mm).clamp(0.0, 1.0)
        return 0.25 * (
            (1.0 - torch.cos(t_u * torch.pi)).mean() + (1.0 - torch.cos(t_l * torch.pi)).mean()
        )

    def openxr_to_expr(self, weights_68: torch.Tensor) -> torch.Tensor:
        """Map 68 standard OpenXR [0, 1] weights -> GNM 383-D expression coefficients."""
        if self.openxr_W is None:
            raise RuntimeError("OpenXR conversion weights not loaded on this GNMRig")
        return weights_68 @ self.openxr_W

    def _clamp_expr(self, expr: torch.Tensor) -> torch.Tensor:
        if self.expr_dim >= 383:
            return torch.cat(
                [
                    expr[:350].clamp(-3.5, 3.5),
                    expr[350:382].clamp(-14.0, 14.0),
                    expr[382:].clamp(-3.5, 3.5),
                ],
                dim=0,
            )
        return expr.clamp(-5.0, 5.0)

    def forward(
        self,
        expr: torch.Tensor,
        gaze_deg: torch.Tensor | None = None,
        *,
        joint_rot: torch.Tensor | None = None,
        translation: torch.Tensor | None = None,
        slide_lids: bool = True,
        rigid_teeth: bool = True,
        openxr_68: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate GNM v4 bind pose + 4-joint FK + LBS + corneal-bulge lid slide + rigid dental arches.

        Args:
            expr: (E,) expression coefficients.
            gaze_deg: Optional (2,) conjugate [yaw_h, pitch_v] OR (2, 2) [left_eye, right_eye] deg.
            joint_rot: Optional (4, 3) axis-angle joint rotations [root, head, left_eye, right_eye].
            translation: Optional (3,) root translation in mm.
            slide_lids: Apply smooth CUDAGraph-safe two-sphere corneal-bulge lid sliding.
            rigid_teeth: Project upper & lower dental arches onto exact rigid SE(3).
            openxr_68: Optional (68,) OpenXR weights routed via GNM PCA + pure eyelid closure basis.

        Returns:
            (V_world [V, 3], t_world [4, 3], R_world [4, 3, 3])
        """
        if (
            openxr_68 is not None
            and self.openxr_basis_cap is not None
            and self.openxr_W is not None
            and self.openxr_eye_close_mask is not None
        ):
            ec = openxr_68 * self.openxr_eye_close_mask
            rest = openxr_68 * (1.0 - self.openxr_eye_close_mask)
            e_cl = self._clamp_expr(self.openxr_to_expr(rest))
            V_bind = (
                self.V_rest
                + (e_cl @ self.B_exp).view(-1, 3)
                + (ec @ self.openxr_basis_cap).view(-1, 3)
            )
            V_bind = self.slide_lips_over_dental_arch(V_bind)
        else:
            e_cl = self._clamp_expr(expr)
            V_bind = self.V_rest + (e_cl @ self.B_exp).view(-1, 3)

        if rigid_teeth:
            if len(self.upper_teeth_idx) >= 3:
                V_bind = rigidify_arch(self.V_rest, V_bind, self.upper_teeth_idx)
            if len(self.lower_teeth_idx) >= 3:
                V_bind = rigidify_arch(self.V_rest, V_bind, self.lower_teeth_idx)

        if joint_rot is None:
            rot = V_bind.new_zeros((4, 3))
        else:
            rot = joint_rot.clone()

        if gaze_deg is not None:
            rad = gaze_deg * (torch.pi / 180.0)
            if rad.ndim == 2 and rad.shape == (2, 2):
                # Independent left (joint 2) and right (joint 3) eye gaze.
                g_l = torch.stack([rad[0, 1], -rad[0, 0], torch.zeros_like(rad[0, 0])])
                g_r = torch.stack([rad[1, 1], -rad[1, 0], torch.zeros_like(rad[1, 0])])
                rot = rot.clone()
                rot[2] = rot[2] + g_l
                rot[3] = rot[3] + g_r
            else:
                g_vec = torch.stack([rad[1], -rad[0], torch.zeros_like(rad[0])])
                rot = rot.clone()
                rot[2] = rot[2] + g_vec
                rot[3] = rot[3] + g_vec

        R_loc = rodrigues(rot)
        t_zero = V_bind.new_zeros(3) if translation is None else translation
        J = self.J_rest
        R_w: list[torch.Tensor] = []
        t_w: list[torch.Tensor] = []
        for j in range(4):
            p = self.parents[j]
            if p < 0:
                R_w.append(R_loc[j])
                t_w.append(J[j] + t_zero)
            else:
                R_w.append(R_w[p] @ R_loc[j])
                t_w.append(R_w[p] @ (J[j] - J[p]) + t_w[p])
        R_world = torch.stack(R_w, dim=0)
        t_world = torch.stack(t_w, dim=0)

        t_b2w = t_world - torch.einsum("jkl,jl->jk", R_world, J)
        R_v = torch.einsum("jv,jkl->vkl", self.W_lbs, R_world)
        t_v = torch.einsum("jv,jk->vk", self.W_lbs, t_b2w)
        V_world = torch.einsum("vkl,vl->vk", R_v, V_bind) + t_v

        if slide_lids and self.has_gnm_eye_markers:
            delta_lid = torch.zeros_like(V_world)
            for side in ("right", "left"):
                idx = getattr(self, f"eyelid_keepabove_{side}")
                if len(idx) == 0:
                    continue
                chk_dir, chk_dist, surf_r = self._two_sphere_surface_offsets(
                    V_world, side, idx, detach_eye=True
                )
                push = F.softplus((surf_r + 0.55 - chk_dist) * 4.0) * 0.25
                delta_lid = delta_lid.index_add(0, idx, chk_dir * push[:, None])
            V_world = V_world + delta_lid

        return V_world, t_world, R_world

    def evaluate_frames(
        self,
        expr: torch.Tensor,
        gaze_deg: torch.Tensor | None = None,
        *,
        joint_rot: torch.Tensor | None = None,
        translation: torch.Tensor | None = None,
        slide_lids: bool = True,
        rigid_teeth: bool = True,
        openxr_68: torch.Tensor | None = None,
        blend_neighbors: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run FK/LBS + surface polar decomposition + same-part JBS blending."""
        V, _, _ = self.forward(
            expr,
            gaze_deg,
            joint_rot=joint_rot,
            translation=translation,
            slide_lids=slide_lids,
            rigid_teeth=rigid_teeth,
            openxr_68=openxr_68,
        )
        J, U, T_c, minor, major = surface_polar_factors(V, self.F_idx, self.E_c_inv, self.R_c)
        if blend_neighbors:
            J, U = blend_polar_frames(J, U, self.nbr_idx, self.jbs_kernel)
        return V, J, U, T_c, minor, major

    @classmethod
    def from_gnm_npz(
        cls,
        gnm_head_npz: Path,
        *,
        subject_basis_npz: Path | None = None,
        vertex_groups_dir: Path | None = None,
        openxr_npz: Path | None = None,
        scale_to_mm: float = 1000.0,
        to_capture_mm: bool = True,
        device: str | torch.device = "cpu",
        **kwargs: Any,
    ) -> "GNMRig":
        """Load an official Apache-2.0 google/GNM v4 head model + optional fitted subject basis.

        Official GNM v4 `gnm_head.npz` stores vertices in meters with `+X` left, `+Y` up,
        `+Z` anterior. When `to_capture_mm=True` and `subject_basis_npz` is not supplied,
        applies the proper SO(3) rotation `R_x(180 deg) = diag(1, -1, -1)` (det = +1,
        preserving triangle winding and left/right handedness), centers origin at
        `(0, mid_eye_y, head_z)`, and scales to millimetres so `+Y` points down and `-Z`
        points anterior — matching OpenCV camera conventions and `cranial_support_weight`.
        """
        m = np.load(gnm_head_npz, allow_pickle=False)
        F_np = m["triangles"].astype(np.int64)
        G: dict[str, np.ndarray] = dict(
            zip((str(k) for k in m["vertex_group_names"]), m["vertex_groups"] > 0.5)
        )
        vg_source = discover_gnm_vertex_groups_dir(vertex_groups_dir)
        if vg_source is not None:
            if vg_source.is_dir():
                for p in sorted(vg_source.glob("*.npz")):
                    with np.load(p, allow_pickle=False) as d:
                        if p.stem in d.files:
                            G[p.stem] = np.asarray(d[p.stem]) > 0.5
            elif vg_source.is_file():
                with np.load(vg_source, allow_pickle=False) as d:
                    for key in d.files:
                        arr = np.asarray(d[key])
                        if arr.ndim == 1 and arr.shape[0] == m["vertex_groups"].shape[-1]:
                            G[str(key)] = arr > 0.5

        if subject_basis_npz is not None:
            s = np.load(subject_basis_npz, allow_pickle=False)
            V_rest = s["v"].astype(np.float32)
            B_exp = s["basis"].astype(np.float32)
        else:
            mean_key = next(
                (
                    k
                    for k in (
                        "template_vertex_positions",
                        "vertex_positions_mean",
                        "mean",
                        "v_template",
                    )
                    if k in m.files
                ),
                None,
            )
            if mean_key is None:
                raise KeyError(f"Unrecognized GNM vertex template key in {gnm_head_npz}: {m.files}")
            exp_key = "expression_basis" if "expression_basis" in m.files else "expr_basis"
            V_raw = m[mean_key].astype(np.float32)
            B_raw = m[exp_key].astype(np.float32)
            if B_raw.ndim == 3 and B_raw.shape[0] == V_raw.shape[0]:
                B_raw = np.transpose(B_raw, (2, 0, 1))
            if to_capture_mm:
                j_raw = (
                    m["template_joint_positions"].astype(np.float32)
                    if "template_joint_positions" in m.files
                    else (m["joint_regressor"].astype(np.float32) @ V_raw)
                )
                origin = np.array(
                    [0.0, 0.5 * (j_raw[2, 1] + j_raw[3, 1]), j_raw[1, 2]],
                    dtype=np.float32,
                )
                rx180 = np.array([1.0, -1.0, -1.0], dtype=np.float32)
                V_rest = ((V_raw - origin) * float(scale_to_mm)) * rx180
                B_exp = (B_raw * float(scale_to_mm)) * rx180
            else:
                V_rest = V_raw * float(scale_to_mm)
                B_exp = B_raw * float(scale_to_mm)

        W_lbs = m["skinning_weights"].astype(np.float32)
        parents = m["joint_parent_indices"].astype(np.int64).tolist()
        J_reg = m["joint_regressor"].astype(np.float32)
        J_rest = (J_reg @ V_rest).astype(np.float32)
        mirror = m["mirror_indices"].astype(np.int64) if "mirror_indices" in m.files else None

        openxr_names = openxr_W = openxr_basis_cap = None
        if openxr_npz is not None and Path(openxr_npz).is_file():
            oxr = np.load(openxr_npz, allow_pickle=False)
            openxr_names = [str(x) for x in oxr["names"]]
            openxr_W = oxr["W"].astype(np.float32)
            openxr_basis_cap = oxr["basis_cap"].astype(np.float32)

        return cls(
            V_rest=V_rest,
            F_np=F_np,
            B_exp=B_exp,
            W_lbs=W_lbs,
            parents=parents,
            J_rest=J_rest,
            vertex_groups=G,
            mirror_indices=mirror,
            openxr_names=openxr_names,
            openxr_W=openxr_W,
            openxr_basis_cap=openxr_basis_cap,
            device=device,
            **kwargs,
        )

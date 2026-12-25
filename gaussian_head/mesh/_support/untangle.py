"""Pure-NumPy mesh topology, self-intersection, cross-penetration, welding, and OBJ helpers."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EPS = 1e-9
DEFAULT_AREA_EPS = 1e-12
DEFAULT_WELD_TOL = 1e-7
DEFAULT_MAX_DISP_MM = 15.0
DEFAULT_MIN_SILHOUETTE_IOU = 0.98
DEFAULT_MIN_BBOX_VOLUME_RETENTION = 0.95
DEFAULT_WITNESS_LIMIT = 32

_GLTF_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass(frozen=True)
class MeshData:
    """Named triangle mesh in world coordinates."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray


def _validate_mesh_arrays(
    vertices: Any,
    faces: Any,
    name: str = "mesh",
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError(f"{name}: expected nonempty (N, 3) vertices array")
    if tris.ndim != 2 or tris.shape[1] != 3 or len(tris) == 0:
        raise ValueError(f"{name}: expected nonempty (M, 3) triangle faces array")
    if tris.dtype.kind not in "iu":
        raise ValueError(f"{name}: triangle indices must be integers")
    tris = np.ascontiguousarray(tris, dtype=np.int64)
    if tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError(f"{name}: triangle vertex index out of bounds")
    return np.ascontiguousarray(verts, dtype=np.float64), tris


def weld_vertex_positions(
    vertices: np.ndarray,
    tol: float = DEFAULT_WELD_TOL,
) -> np.ndarray:
    """Map coincident vertex positions (e.g. UV/normal seams) to shared IDs."""
    verts = np.asarray(vertices, dtype=np.float64)
    if len(verts) == 0:
        return np.empty(0, dtype=np.int64)
    finite = np.isfinite(verts).all(axis=1)
    if tol <= 0.0:
        keys = verts.copy()
        if not finite.all():
            keys[~finite] = 0.0
        _, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.astype(np.int64, copy=True)
    else:
        safe = np.where(finite[:, None], verts, 0.0)
        quant = np.rint(safe / tol).astype(np.int64)
        _, inv = np.unique(quant, axis=0, return_inverse=True)
        inv = inv.astype(np.int64, copy=True)
    if not finite.all():
        bad = np.flatnonzero(~finite)
        next_id = int(inv.max()) + 1 if len(inv) else 0
        inv[bad] = np.arange(next_id, next_id + len(bad), dtype=np.int64)
    return inv


def classify_triangles(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    reference_vertices: np.ndarray | None = None,
    area_eps: float = DEFAULT_AREA_EPS,
    eps: float = DEFAULT_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
) -> dict[str, Any]:
    """Detect degenerate, duplicate, and inverted-winding triangles."""
    verts, tris = _validate_mesh_arrays(vertices, faces)
    n_tris = len(tris)
    welded_vid = weld_vertex_positions(verts, tol=weld_tol)
    wfaces = welded_vid[tris]

    tv = verts[tris]
    finite_tri = np.isfinite(tv).all(axis=(1, 2))
    dup_index = (
        (tris[:, 0] == tris[:, 1])
        | (tris[:, 1] == tris[:, 2])
        | (tris[:, 2] == tris[:, 0])
        | (wfaces[:, 0] == wfaces[:, 1])
        | (wfaces[:, 1] == wfaces[:, 2])
        | (wfaces[:, 2] == wfaces[:, 0])
    )

    safe_tv = np.where(finite_tri[:, None, None], tv, 0.0)
    e0 = safe_tv[:, 1] - safe_tv[:, 0]
    e1 = safe_tv[:, 2] - safe_tv[:, 0]
    e2 = safe_tv[:, 2] - safe_tv[:, 1]
    cross = np.cross(e0, e1)
    double_area = np.linalg.norm(cross, axis=1)
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1)),
        np.linalg.norm(e2, axis=1),
    )
    altitude = np.divide(
        double_area,
        np.maximum(max_edge, 1e-300),
    )
    zero_area = (double_area <= 2.0 * area_eps) | (altitude <= eps)
    degenerate_mask = (~finite_tri) | dup_index | zero_area
    valid_mask = ~degenerate_mask

    # Duplicate-face detection (same 3 welded vertices, any winding).
    valid_ids = np.flatnonzero(valid_mask)
    duplicate_face_pairs = 0
    if len(valid_ids) > 1:
        sorted_w = np.sort(wfaces[valid_ids], axis=1)
        _, counts = np.unique(sorted_w, axis=0, return_counts=True)
        duplicate_face_pairs = int(np.sum(counts[counts > 1] - 1))

    # Orientation / winding consistency over manifold edges in welded vertex space.
    inverted_mask = np.zeros(n_tris, dtype=bool)
    non_orientable_components = 0
    closed_components = 0
    negative_volume_closed_components = 0
    inconsistent_manifold_edges = 0
    open_boundary_edges = 0
    manifold_edges = 0
    non_manifold_edges = 0

    if len(valid_ids) > 0:
        wf = wfaces[valid_ids]
        # Directed edges (u, v) for all 3 edges of each valid triangle.
        u = np.concatenate((wf[:, 0], wf[:, 1], wf[:, 2]))
        v = np.concatenate((wf[:, 1], wf[:, 2], wf[:, 0]))
        tri_local = np.tile(np.arange(len(valid_ids), dtype=np.int64), 3)
        same_order = u < v
        lo = np.where(same_order, u, v)
        hi = np.where(same_order, v, u)
        direction = np.where(same_order, 1, -1).astype(np.int8)

        # Sort undirected edges using lexsort on (hi, lo).
        order = np.lexsort((hi, lo))
        lo_s = lo[order]
        hi_s = hi[order]
        tri_s = tri_local[order]
        dir_s = direction[order]

        # Run-length encode identical undirected edges.
        if len(lo_s) > 0:
            change = np.empty(len(lo_s), dtype=bool)
            change[0] = True
            change[1:] = (lo_s[1:] != lo_s[:-1]) | (hi_s[1:] != hi_s[:-1])
            starts = np.flatnonzero(change)
            ends = np.r_[starts[1:], len(lo_s)]
            run_lengths = ends - starts

            open_boundary_edges = int(np.count_nonzero(run_lengths == 1))

            # Manifold interior edges have degree == 2 between two distinct triangles.
            deg2 = starts[run_lengths == 2]
            t_a = tri_s[deg2]
            t_b = tri_s[deg2 + 1]
            distinct = t_a != t_b
            manifold_edges = int(np.count_nonzero(distinct))
            non_manifold_edges = int(np.count_nonzero(run_lengths > 2)) + int(
                np.count_nonzero(~distinct)
            )
            t_a = t_a[distinct]
            t_b = t_b[distinct]
            # Consistent orientation across shared edge => opposite directed edges.
            consistent = (dir_s[deg2[distinct]] * dir_s[deg2[distinct] + 1]) < 0
            inconsistent_manifold_edges = int(np.count_nonzero(~consistent))

            # Track boundary/non-manifold incident triangles so we know closed shells.
            non_manifold_or_boundary = np.zeros(len(valid_ids), dtype=bool)
            for idx_start, idx_end in zip(
                starts[run_lengths != 2], ends[run_lengths != 2], strict=True
            ):
                non_manifold_or_boundary[tri_s[idx_start:idx_end]] = True

            # Build adjacency list over manifold interior edges.
            adj: list[list[tuple[int, int]]] = [[] for _ in range(len(valid_ids))]
            for a_i, b_i, ok in zip(
                t_a.tolist(), t_b.tolist(), consistent.tolist(), strict=True
            ):
                rel = 1 if ok else -1
                adj[a_i].append((b_i, rel))
                adj[b_i].append((a_i, rel))

            signs = np.zeros(len(valid_ids), dtype=np.int8)
            for root in range(len(valid_ids)):
                if signs[root] != 0:
                    continue
                signs[root] = 1
                queue: deque[int] = deque([root])
                comp: list[int] = [root]
                conflict_nodes: set[int] = set()
                while queue:
                    cur = queue.popleft()
                    cur_sign = int(signs[cur])
                    for nxt, rel in adj[cur]:
                        expected = cur_sign * rel
                        if signs[nxt] == 0:
                            signs[nxt] = expected
                            queue.append(nxt)
                            comp.append(nxt)
                        elif int(signs[nxt]) != expected:
                            conflict_nodes.add(cur)
                            conflict_nodes.add(nxt)

                comp_arr = np.asarray(comp, dtype=np.int64)
                is_closed = bool(
                    len(comp_arr) >= 4
                    and not non_manifold_or_boundary[comp_arr].any()
                )
                if is_closed:
                    closed_components += 1
                if conflict_nodes:
                    non_orientable_components += 1
                    inverted_mask[valid_ids[list(conflict_nodes)]] = True
                else:
                    comp_signs = signs[comp_arr]
                    pos_mask = comp_signs > 0
                    neg_mask = comp_signs < 0
                    n_pos = int(np.count_nonzero(pos_mask))
                    n_neg = int(np.count_nonzero(neg_mask))
                    if is_closed:
                        c_verts = safe_tv[valid_ids[comp_arr]]
                        origin = c_verts[:, 0].mean(axis=0)
                        rel_v = c_verts - origin
                        tri_vol6 = np.einsum(
                            "ij,ij->i",
                            rel_v[:, 0],
                            np.cross(rel_v[:, 1], rel_v[:, 2]),
                        )
                        if n_pos > 0 and n_neg > 0:
                            # Align all faces with pos_mask to determine which partition is outward.
                            vol_pos = (
                                float(np.sum(np.where(pos_mask, tri_vol6, -tri_vol6)))
                                / 6.0
                            )
                            if vol_pos > area_eps:
                                inward_mask = neg_mask
                            elif vol_pos < -area_eps:
                                inward_mask = pos_mask
                            else:
                                inward_mask = neg_mask if n_neg <= n_pos else pos_mask
                            inverted_mask[valid_ids[comp_arr[inward_mask]]] = True
                            if int(np.count_nonzero(inward_mask)) > len(comp_arr) // 2:
                                negative_volume_closed_components += 1
                        else:
                            signed_vol = float(tri_vol6.sum()) / 6.0
                            if signed_vol < -area_eps:
                                negative_volume_closed_components += 1
                                inverted_mask[valid_ids[comp_arr]] = True
                    elif n_pos > 0 and n_neg > 0:
                        minority = neg_mask if n_neg <= n_pos else pos_mask
                        inverted_mask[valid_ids[comp_arr[minority]]] = True

    # Reference deformation normal-reversal check (when auditing post-repair).
    normal_reversed = 0
    if reference_vertices is not None:
        ref_v = np.asarray(reference_vertices, dtype=np.float64)
        if ref_v.shape == verts.shape and np.isfinite(ref_v).all():
            ref_tv = ref_v[tris]
            ref_cross = np.cross(
                ref_tv[:, 1] - ref_tv[:, 0], ref_tv[:, 2] - ref_tv[:, 0]
            )
            ref_len = np.linalg.norm(ref_cross, axis=1)
            both_valid = valid_mask & (ref_len > 2.0 * area_eps)
            if both_valid.any():
                n_cur = cross[both_valid] / double_area[both_valid, None]
                n_ref = ref_cross[both_valid] / ref_len[both_valid, None]
                flipped = np.einsum("ij,ij->i", n_cur, n_ref) < 0.0
                normal_reversed = int(np.count_nonzero(flipped))
                inverted_mask[np.flatnonzero(both_valid)[flipped]] = True

    combined_mask = degenerate_mask | inverted_mask
    return {
        "valid_mask": valid_mask,
        "welded_vid": welded_vid,
        "degenerate_triangles": int(np.count_nonzero(degenerate_mask)),
        "inverted_triangles": int(np.count_nonzero(inverted_mask)),
        "normal_reversed_triangles": normal_reversed,
        "degenerate_or_inverted": int(np.count_nonzero(combined_mask)),
        "duplicate_face_pairs": duplicate_face_pairs,
        "inconsistent_manifold_edges": inconsistent_manifold_edges,
        "non_orientable_components": non_orientable_components,
        "closed_components": closed_components,
        "negative_volume_closed_components": negative_volume_closed_components,
        "open_boundary_edges": open_boundary_edges,
        "manifold_edges": manifold_edges,
        "non_manifold_edges": non_manifold_edges,
    }


def _sutherland_hodgman_area_2d(tri_a: np.ndarray, tri_b: np.ndarray) -> float:
    """Exact 2D overlap area between two triangles via Sutherland-Hodgman clipping."""
    # Ensure clip polygon (tri_b) is counter-clockwise.
    cross_b = (tri_b[1, 0] - tri_b[0, 0]) * (tri_b[2, 1] - tri_b[0, 1]) - (
        tri_b[1, 1] - tri_b[0, 1]
    ) * (tri_b[2, 0] - tri_b[0, 0])
    clip = tri_b if cross_b >= 0.0 else tri_b[[0, 2, 1]]
    poly = [tri_a[0], tri_a[1], tri_a[2]]

    for i in range(3):
        if not poly:
            return 0.0
        a = clip[i]
        b = clip[(i + 1) % 3]
        ex = b[0] - a[0]
        ey = b[1] - a[1]
        out: list[np.ndarray] = []
        prev = poly[-1]
        d_prev = ex * (prev[1] - a[1]) - ey * (prev[0] - a[0])
        for cur in poly:
            d_cur = ex * (cur[1] - a[1]) - ey * (cur[0] - a[0])
            in_prev = d_prev >= 0.0
            in_cur = d_cur >= 0.0
            if in_prev != in_cur:
                denom = d_prev - d_cur
                if denom != 0.0:
                    t = d_prev / denom
                    out.append(prev + t * (cur - prev))
            if in_cur:
                out.append(cur)
            prev, d_prev = cur, d_cur
        poly = out

    if len(poly) < 3:
        return 0.0
    pts = np.asarray(poly, dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    return 0.5 * abs(float(np.sum(pts[:, 0] * nxt[:, 1] - pts[:, 1] * nxt[:, 0])))


def _plane_slice_interval(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    da: np.ndarray,
    db: np.ndarray,
    dc: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1D interval [tmin, tmax] of triangle (a, b, c) ∩ plane along axis."""
    pa = np.einsum("ij,ij->i", a - origin, axis)
    pb = np.einsum("ij,ij->i", b - origin, axis)
    pc = np.einsum("ij,ij->i", c - origin, axis)
    n = len(pa)
    tmin = np.full(n, np.inf, dtype=np.float64)
    tmax = np.full(n, -np.inf, dtype=np.float64)

    for p, d in ((pa, da), (pb, db), (pc, dc)):
        on_plane = np.abs(d) <= eps
        if on_plane.any():
            tmin = np.where(on_plane, np.minimum(tmin, p), tmin)
            tmax = np.where(on_plane, np.maximum(tmax, p), tmax)

    for p0, p1, d0, d1 in (
        (pa, pb, da, db),
        (pb, pc, db, dc),
        (pc, pa, dc, da),
    ):
        crosses = ((d0 > eps) & (d1 < -eps)) | ((d0 < -eps) & (d1 > eps))
        if crosses.any():
            denom = np.where(crosses, d0 - d1, 1.0)
            s = np.where(crosses, d0 / denom, 0.0)
            t = p0 + s * (p1 - p0)
            tmin = np.where(crosses, np.minimum(tmin, t), tmin)
            tmax = np.where(crosses, np.maximum(tmax, t), tmax)

    return tmin, tmax


def tri_tri_intersect_batch(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    u2: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    strict: bool = True,
) -> np.ndarray:
    """Vectorized exact Moller (1997) triangle-triangle intersection test (float64).

    Parameters
    ----------
    v0, v1, v2, u0, u1, u2:
        Arrays of shape `(K, 3)` representing `K` candidate triangle pairs.
    eps:
        Plane / interval distance tolerance in mesh units (default `1e-9`).
    area_eps:
        Minimum triangle / coplanar overlap area in squared mesh units.
    strict:
        When True (default), requires genuine piercing / interior penetration
        or positive-area coplanar overlap so clean boundary-only seam touches
        (such as a head/body neck loop) do not register as penetrations.
    """
    n_pairs = len(v0)
    result = np.zeros(n_pairs, dtype=bool)
    if n_pairs == 0:
        return result

    idx = np.arange(n_pairs, dtype=np.int64)

    # 1. Plane of triangle U and signed distances of V.
    n2 = np.cross(u1 - u0, u2 - u0)
    len2 = np.linalg.norm(n2, axis=1)
    keep = len2 > 2.0 * area_eps
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n2_u = n2[keep] / len2[keep, None]

    dv0 = np.einsum("ij,ij->i", v0 - u0, n2_u)
    dv1 = np.einsum("ij,ij->i", v1 - u0, n2_u)
    dv2 = np.einsum("ij,ij->i", v2 - u0, n2_u)

    sep_pos = (dv0 > eps) & (dv1 > eps) & (dv2 > eps)
    sep_neg = (dv0 < -eps) & (dv1 < -eps) & (dv2 < -eps)
    keep = ~(sep_pos | sep_neg)
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n2_u = n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]

    # 2. Plane of triangle V and signed distances of U.
    n1 = np.cross(v1 - v0, v2 - v0)
    len1 = np.linalg.norm(n1, axis=1)
    keep = len1 > 2.0 * area_eps
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n1_u = n1[keep] / len1[keep, None]
    n2_u = n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]

    du0 = np.einsum("ij,ij->i", u0 - v0, n1_u)
    du1 = np.einsum("ij,ij->i", u1 - v0, n1_u)
    du2 = np.einsum("ij,ij->i", u2 - v0, n1_u)

    sep_pos = (du0 > eps) & (du1 > eps) & (du2 > eps)
    sep_neg = (du0 < -eps) & (du1 < -eps) & (du2 < -eps)
    keep = ~(sep_pos | sep_neg)
    if not keep.any():
        return result
    idx = idx[keep]
    v0, v1, v2 = v0[keep], v1[keep], v2[keep]
    u0, u1, u2 = u0[keep], u1[keep], u2[keep]
    n1_u, n2_u = n1_u[keep], n2_u[keep]
    dv0, dv1, dv2 = dv0[keep], dv1[keep], dv2[keep]
    du0, du1, du2 = du0[keep], du1[keep], du2[keep]

    # 3. Split coplanar vs non-coplanar plane intersections.
    d_vec = np.cross(n1_u, n2_u)
    d_len = np.linalg.norm(d_vec, axis=1)

    coplanar = (
        (d_len <= 1e-7)
        & (np.abs(dv0) <= eps)
        & (np.abs(dv1) <= eps)
        & (np.abs(dv2) <= eps)
    )
    if coplanar.any():
        cop_ids = np.flatnonzero(coplanar)
        for k in cop_ids.tolist():
            drop = int(np.argmax(np.abs(n1_u[k])))
            axes = [a for a in (0, 1, 2) if a != drop]
            tri_a = np.array(
                [v0[k, axes], v1[k, axes], v2[k, axes]], dtype=np.float64
            )
            tri_b = np.array(
                [u0[k, axes], u1[k, axes], u2[k, axes]], dtype=np.float64
            )
            overlap_area = _sutherland_hodgman_area_2d(tri_a, tri_b)
            if overlap_area > area_eps:
                result[idx[k]] = True

    non_cop = d_len > 1e-7
    if not non_cop.any():
        return result

    nc_idx = idx[non_cop]
    v0, v1, v2 = v0[non_cop], v1[non_cop], v2[non_cop]
    u0, u1, u2 = u0[non_cop], u1[non_cop], u2[non_cop]
    dv0, dv1, dv2 = dv0[non_cop], dv1[non_cop], dv2[non_cop]
    du0, du1, du2 = du0[non_cop], du1[non_cop], du2[non_cop]
    d_u = d_vec[non_cop] / d_len[non_cop, None]

    if strict:
        dv_min = np.minimum(np.minimum(dv0, dv1), dv2)
        dv_max = np.maximum(np.maximum(dv0, dv1), dv2)
        du_min = np.minimum(np.minimum(du0, du1), du2)
        du_max = np.maximum(np.maximum(du0, du1), du2)
        straddles = ((dv_min < -eps) & (dv_max > eps)) | (
            (du_min < -eps) & (du_max > eps)
        )
        if not straddles.any():
            return result
        nc_idx = nc_idx[straddles]
        v0, v1, v2 = v0[straddles], v1[straddles], v2[straddles]
        u0, u1, u2 = u0[straddles], u1[straddles], u2[straddles]
        dv0, dv1, dv2 = dv0[straddles], dv1[straddles], dv2[straddles]
        du0, du1, du2 = du0[straddles], du1[straddles], du2[straddles]
        d_u = d_u[straddles]

    origin = v0
    t1_min, t1_max = _plane_slice_interval(
        v0, v1, v2, dv0, dv1, dv2, origin, d_u, eps
    )
    t2_min, t2_max = _plane_slice_interval(
        u0, u1, u2, du0, du1, du2, origin, d_u, eps
    )
    lo = np.maximum(t1_min, t2_min)
    hi = np.minimum(t1_max, t2_max)
    valid = np.isfinite(lo) & np.isfinite(hi)
    hit = valid & ((hi - lo > eps) if strict else (hi >= lo - eps))
    result[nc_idx[hit]] = True
    return result


class _AABBTree:
    """Flat-array binary AABB BVH with vectorized breadth-first dual traversal."""

    def __init__(
        self,
        tri_min: np.ndarray,
        tri_max: np.ndarray,
        tri_ids: np.ndarray,
        *,
        leaf_size: int = 16,
    ) -> None:
        self.tri_min = tri_min
        self.tri_max = tri_max
        self.leaf_size = max(1, int(leaf_size))
        n = len(tri_ids)
        if n == 0:
            self.order = np.empty(0, dtype=np.int64)
            self.bmin = np.empty((0, 3), dtype=np.float64)
            self.bmax = np.empty((0, 3), dtype=np.float64)
            self.left = np.empty(0, dtype=np.int32)
            self.right = np.empty(0, dtype=np.int32)
            self.start = np.empty(0, dtype=np.int32)
            self.end = np.empty(0, dtype=np.int32)
            self.is_leaf = np.empty(0, dtype=bool)
            return

        order = np.ascontiguousarray(tri_ids, dtype=np.int64).copy()
        centroids = 0.5 * (tri_min + tri_max)

        max_nodes = max(2 * n, 4)
        bmin = np.empty((max_nodes, 3), dtype=np.float64)
        bmax = np.empty((max_nodes, 3), dtype=np.float64)
        left = np.full(max_nodes, -1, dtype=np.int32)
        right = np.full(max_nodes, -1, dtype=np.int32)
        start_arr = np.empty(max_nodes, dtype=np.int32)
        end_arr = np.empty(max_nodes, dtype=np.int32)
        is_leaf = np.zeros(max_nodes, dtype=bool)

        def alloc(s: int, e: int) -> int:
            nonlocal count
            idx = count
            count += 1
            sl = order[s:e]
            bmin[idx] = tri_min[sl].min(axis=0)
            bmax[idx] = tri_max[sl].max(axis=0)
            start_arr[idx] = s
            end_arr[idx] = e
            return idx

        count = 0
        root = alloc(0, n)
        stack = [root]
        while stack:
            node = stack.pop()
            s = int(start_arr[node])
            e = int(end_arr[node])
            size = e - s
            if size <= self.leaf_size:
                is_leaf[node] = True
                continue
            sl = order[s:e]
            c = centroids[sl]
            spread = c.max(axis=0) - c.min(axis=0)
            axis = int(np.argmax(spread))
            if spread[axis] <= 0.0:
                is_leaf[node] = True
                continue
            mid = size // 2
            part = np.argpartition(c[:, axis], mid)
            order[s:e] = sl[part]
            l_id = alloc(s, s + mid)
            r_id = alloc(s + mid, e)
            left[node] = l_id
            right[node] = r_id
            stack.append(r_id)
            stack.append(l_id)

        self.order = order
        self.bmin = bmin[:count]
        self.bmax = bmax[:count]
        self.left = left[:count]
        self.right = right[:count]
        self.start = start_arr[:count]
        self.end = end_arr[:count]
        self.is_leaf = is_leaf[:count]

    def self_leaf_pairs(self, eps: float) -> tuple[np.ndarray, np.ndarray]:
        """Return overlapping leaf-index pairs `(la, lb)` with no duplicates."""
        if len(self.bmin) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        leaf_a: list[np.ndarray] = []
        leaf_b: list[np.ndarray] = []
        u = np.array([0], dtype=np.int32)
        v = np.array([0], dtype=np.int32)
        bmin, bmax = self.bmin, self.bmax
        left, right = self.left, self.right
        is_leaf = self.is_leaf
        sizes = self.end - self.start

        while len(u) > 0:
            lu = is_leaf[u]
            lv = is_leaf[v]
            both_leaf = lu & lv
            if both_leaf.any():
                leaf_a.append(u[both_leaf])
                leaf_b.append(v[both_leaf])

            rem = ~both_leaf
            if not rem.any():
                break
            u = u[rem]
            v = v[rem]
            lu = lu[rem]
            lv = lv[rem]

            next_u: list[np.ndarray] = []
            next_v: list[np.ndarray] = []

            same = u == v
            if same.any():
                s_nodes = u[same]
                sl = left[s_nodes]
                sr = right[s_nodes]
                next_u.extend([sl, sl, sr])
                next_v.extend([sl, sr, sr])

            diff = ~same
            if diff.any():
                du = u[diff]
                dv = v[diff]
                dlu = lu[diff]
                dlv = lv[diff]
                expand_u = (~dlu) & (dlv | (sizes[du] >= sizes[dv]))
                if expand_u.any():
                    eu = du[expand_u]
                    ev = dv[expand_u]
                    next_u.extend([left[eu], right[eu]])
                    next_v.extend([ev, ev])
                expand_v = ~expand_u
                if expand_v.any():
                    eu = du[expand_v]
                    ev = dv[expand_v]
                    next_u.extend([eu, eu])
                    next_v.extend([left[ev], right[ev]])

            if not next_u:
                break
            cand_u = np.concatenate(next_u)
            cand_v = np.concatenate(next_v)
            ov = np.all(
                (bmin[cand_u] <= bmax[cand_v] + eps)
                & (bmin[cand_v] <= bmax[cand_u] + eps),
                axis=1,
            )
            u = cand_u[ov]
            v = cand_v[ov]

        if not leaf_a:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
        return np.concatenate(leaf_a), np.concatenate(leaf_b)


def _cross_leaf_pairs(
    tree_a: _AABBTree,
    tree_b: _AABBTree,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return overlapping leaf-index pairs `(la, lb)` between two AABB trees."""
    if len(tree_a.bmin) == 0 or len(tree_b.bmin) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    if not np.all(
        (tree_a.bmin[0] <= tree_b.bmax[0] + eps)
        & (tree_b.bmin[0] <= tree_a.bmax[0] + eps)
    ):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    leaf_a: list[np.ndarray] = []
    leaf_b: list[np.ndarray] = []
    u = np.array([0], dtype=np.int32)
    v = np.array([0], dtype=np.int32)
    sizes_a = tree_a.end - tree_a.start
    sizes_b = tree_b.end - tree_b.start

    while len(u) > 0:
        lu = tree_a.is_leaf[u]
        lv = tree_b.is_leaf[v]
        both_leaf = lu & lv
        if both_leaf.any():
            leaf_a.append(u[both_leaf])
            leaf_b.append(v[both_leaf])

        rem = ~both_leaf
        if not rem.any():
            break
        u = u[rem]
        v = v[rem]
        lu = lu[rem]
        lv = lv[rem]

        next_u: list[np.ndarray] = []
        next_v: list[np.ndarray] = []
        expand_u = (~lu) & (lv | (sizes_a[u] >= sizes_b[v]))
        if expand_u.any():
            eu = u[expand_u]
            ev = v[expand_u]
            next_u.extend([tree_a.left[eu], tree_a.right[eu]])
            next_v.extend([ev, ev])
        expand_v = ~expand_u
        if expand_v.any():
            eu = u[expand_v]
            ev = v[expand_v]
            next_u.extend([eu, eu])
            next_v.extend([tree_b.left[ev], tree_b.right[ev]])

        if not next_u:
            break
        cand_u = np.concatenate(next_u)
        cand_v = np.concatenate(next_v)
        ov = np.all(
            (tree_a.bmin[cand_u] <= tree_b.bmax[cand_v] + eps)
            & (tree_b.bmin[cand_v] <= tree_a.bmax[cand_u] + eps),
            axis=1,
        )
        u = cand_u[ov]
        v = cand_v[ov]

    if not leaf_a:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(leaf_a), np.concatenate(leaf_b)


def _expand_self_candidates(
    tree: _AABBTree,
    la: np.ndarray,
    lb: np.ndarray,
    chunk_limit: int = 250_000,
):
    """Yield `(tri_i, tri_j)` index chunks from overlapping self-BVH leaves."""
    order = tree.order
    starts = tree.start
    ends = tree.end
    buf_i: list[np.ndarray] = []
    buf_j: list[np.ndarray] = []
    buffered = 0

    for a_node, b_node in zip(la.tolist(), lb.tolist(), strict=True):
        ia = order[starts[a_node] : ends[a_node]]
        if a_node == b_node:
            k = len(ia)
            if k < 2:
                continue
            r, c = np.triu_indices(k, k=1)
            pi = ia[r]
            pj = ia[c]
        else:
            ib = order[starts[b_node] : ends[b_node]]
            pi = np.repeat(ia, len(ib))
            pj = np.tile(ib, len(ia))
        buf_i.append(pi)
        buf_j.append(pj)
        buffered += len(pi)
        if buffered >= chunk_limit:
            yield np.concatenate(buf_i), np.concatenate(buf_j)
            buf_i.clear()
            buf_j.clear()
            buffered = 0

    if buffered > 0:
        yield np.concatenate(buf_i), np.concatenate(buf_j)


def _expand_cross_candidates(
    tree_a: _AABBTree,
    tree_b: _AABBTree,
    la: np.ndarray,
    lb: np.ndarray,
    chunk_limit: int = 250_000,
):
    """Yield `(tri_a, tri_b)` index chunks from overlapping cross-BVH leaves."""
    order_a, starts_a, ends_a = tree_a.order, tree_a.start, tree_a.end
    order_b, starts_b, ends_b = tree_b.order, tree_b.start, tree_b.end
    buf_a: list[np.ndarray] = []
    buf_b: list[np.ndarray] = []
    buffered = 0

    for a_node, b_node in zip(la.tolist(), lb.tolist(), strict=True):
        ia = order_a[starts_a[a_node] : ends_a[a_node]]
        ib = order_b[starts_b[b_node] : ends_b[b_node]]
        pa = np.repeat(ia, len(ib))
        pb = np.tile(ib, len(ia))
        buf_a.append(pa)
        buf_b.append(pb)
        buffered += len(pa)
        if buffered >= chunk_limit:
            yield np.concatenate(buf_a), np.concatenate(buf_b)
            buf_a.clear()
            buf_b.clear()
            buffered = 0

    if buffered > 0:
        yield np.concatenate(buf_a), np.concatenate(buf_b)


def find_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    weld_tol: float = DEFAULT_WELD_TOL,
    strict: bool = True,
    valid_mask: np.ndarray | None = None,
    welded_vid: np.ndarray | None = None,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Find exact non-adjacent triangle-triangle self-intersections in one mesh."""
    verts, tris = _validate_mesh_arrays(vertices, faces)
    if welded_vid is None:
        welded_vid = weld_vertex_positions(verts, tol=weld_tol)
    wfaces = welded_vid[tris]

    tv = verts[tris]
    if valid_mask is None:
        valid_mask = classify_triangles(
            verts, tris, area_eps=area_eps, eps=eps, weld_tol=weld_tol
        )["valid_mask"]

    valid_ids = np.flatnonzero(valid_mask)
    if len(valid_ids) < 2:
        return {
            "count": 0,
            "affected_triangles": 0,
            "candidate_pairs": 0,
            "witness_pairs": [],
        }

    safe_tv = np.where(valid_mask[:, None, None], tv, 0.0)
    tri_min = safe_tv.min(axis=1)
    tri_max = safe_tv.max(axis=1)
    tree = _AABBTree(tri_min, tri_max, valid_ids)
    la, lb = tree.self_leaf_pairs(eps)

    total_hits = 0
    total_candidates = 0
    affected = np.zeros(len(tris), dtype=bool)
    witnesses: list[list[int]] = []

    for pi, pj in _expand_self_candidates(tree, la, lb):
        ov = np.all(
            (tri_min[pi] <= tri_max[pj] + eps) & (tri_min[pj] <= tri_max[pi] + eps),
            axis=1,
        )
        if not ov.any():
            continue
        pi = pi[ov]
        pj = pj[ov]

        wa = wfaces[pi]
        wb = wfaces[pj]
        shared = (wa[:, :, None] == wb[:, None, :]).any(axis=(1, 2))
        non_adj = ~shared
        if not non_adj.any():
            continue
        pi = pi[non_adj]
        pj = pj[non_adj]
        total_candidates += len(pi)

        hits = tri_tri_intersect_batch(
            tv[pi, 0],
            tv[pi, 1],
            tv[pi, 2],
            tv[pj, 0],
            tv[pj, 1],
            tv[pj, 2],
            eps=eps,
            area_eps=area_eps,
            strict=strict,
        )
        if hits.any():
            hi = pi[hits]
            hj = pj[hits]
            total_hits += len(hi)
            affected[hi] = True
            affected[hj] = True
            if len(witnesses) < witness_limit:
                need = witness_limit - len(witnesses)
                lo_idx = np.minimum(hi[:need], hj[:need])
                hi_idx = np.maximum(hi[:need], hj[:need])
                witnesses.extend(
                    [int(a), int(b)]
                    for a, b in zip(lo_idx.tolist(), hi_idx.tolist(), strict=True)
                )

    return {
        "count": int(total_hits),
        "affected_triangles": int(np.count_nonzero(affected)),
        "candidate_pairs": int(total_candidates),
        "witness_pairs": witnesses,
    }


def find_cross_penetrations(
    vertices_a: np.ndarray,
    faces_a: np.ndarray,
    vertices_b: np.ndarray,
    faces_b: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    area_eps: float = DEFAULT_AREA_EPS,
    strict: bool = True,
    valid_mask_a: np.ndarray | None = None,
    valid_mask_b: np.ndarray | None = None,
    witness_limit: int = DEFAULT_WITNESS_LIMIT,
) -> dict[str, Any]:
    """Find exact triangle-triangle cross-mesh penetrations between mesh A and B."""
    va, fa = _validate_mesh_arrays(vertices_a, faces_a, "mesh_a")
    vb, fb = _validate_mesh_arrays(vertices_b, faces_b, "mesh_b")
    tva = va[fa]
    tvb = vb[fb]

    if valid_mask_a is None:
        valid_mask_a = classify_triangles(va, fa, area_eps=area_eps, eps=eps)[
            "valid_mask"
        ]
    if valid_mask_b is None:
        valid_mask_b = classify_triangles(vb, fb, area_eps=area_eps, eps=eps)[
            "valid_mask"
        ]

    ids_a = np.flatnonzero(valid_mask_a)
    ids_b = np.flatnonzero(valid_mask_b)
    if len(ids_a) == 0 or len(ids_b) == 0:
        return {
            "count": 0,
            "affected_a_triangles": 0,
            "affected_b_triangles": 0,
            "candidate_pairs": 0,
            "witness_pairs": [],
        }

    safe_a = np.where(valid_mask_a[:, None, None], tva, 0.0)
    safe_b = np.where(valid_mask_b[:, None, None], tvb, 0.0)
    min_a, max_a = safe_a.min(axis=1), safe_a.max(axis=1)
    min_b, max_b = safe_b.min(axis=1), safe_b.max(axis=1)

    tree_a = _AABBTree(min_a, max_a, ids_a)
    tree_b = _AABBTree(min_b, max_b, ids_b)
    la, lb = _cross_leaf_pairs(tree_a, tree_b, eps)

    total_hits = 0
    total_candidates = 0
    affected_a = np.zeros(len(fa), dtype=bool)
    affected_b = np.zeros(len(fb), dtype=bool)
    witnesses: list[list[int]] = []

    for pa, pb in _expand_cross_candidates(tree_a, tree_b, la, lb):
        ov = np.all(
            (min_a[pa] <= max_b[pb] + eps) & (min_b[pb] <= max_a[pa] + eps),
            axis=1,
        )
        if not ov.any():
            continue
        pa = pa[ov]
        pb = pb[ov]
        total_candidates += len(pa)

        hits = tri_tri_intersect_batch(
            tva[pa, 0],
            tva[pa, 1],
            tva[pa, 2],
            tvb[pb, 0],
            tvb[pb, 1],
            tvb[pb, 2],
            eps=eps,
            area_eps=area_eps,
            strict=strict,
        )
        if hits.any():
            ha = pa[hits]
            hb = pb[hits]
            total_hits += len(ha)
            affected_a[ha] = True
            affected_b[hb] = True
            if len(witnesses) < witness_limit:
                need = witness_limit - len(witnesses)
                witnesses.extend(
                    [int(a), int(b)]
                    for a, b in zip(
                        ha[:need].tolist(), hb[:need].tolist(), strict=True
                    )
                )

    return {
        "count": int(total_hits),
        "affected_a_triangles": int(np.count_nonzero(affected_a)),
        "affected_b_triangles": int(np.count_nonzero(affected_b)),
        "candidate_pairs": int(total_candidates),
        "witness_pairs": witnesses,
    }


def load_obj_parts(path: str | Path) -> list[MeshData]:
    """Load triangle mesh object(s) from a Wavefront OBJ file."""
    path = Path(path)
    all_verts: list[list[float]] = []
    groups: list[tuple[str, list[list[int]]]] = []
    cur_name = path.stem
    cur_faces: list[list[int]] = []

    def flush() -> None:
        if cur_faces:
            groups.append((cur_name, list(cur_faces)))
            cur_faces.clear()

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("o ", "g ")):
                flush()
                label = line[2:].strip()
                cur_name = label or path.stem
            elif line.startswith("v "):
                toks = line.split()
                if len(toks) >= 4:
                    all_verts.append([float(toks[1]), float(toks[2]), float(toks[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                n_v = len(all_verts)
                ring: list[int] = []
                for tok in toks:
                    v_str = tok.split("/")[0]
                    vi = int(v_str)
                    ring.append(vi - 1 if vi > 0 else n_v + vi)
                for k in range(1, len(ring) - 1):
                    cur_faces.append([ring[0], ring[k], ring[k + 1]])
    flush()

    if not all_verts or not groups:
        raise ValueError(f"{path}: no triangle geometry found in OBJ")
    verts_arr = np.asarray(all_verts, dtype=np.float64)
    parts: list[MeshData] = []
    for name, flist in groups:
        f_arr = np.asarray(flist, dtype=np.int64)
        used, inv = np.unique(f_arr, return_inverse=True)
        parts.append(
            MeshData(
                name=name,
                vertices=np.ascontiguousarray(verts_arr[used], dtype=np.float64),
                faces=np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64),
            )
        )
    return parts


def write_obj(path: str | Path, parts: list[MeshData]) -> None:
    """Write one or more triangle meshes in full float64 precision (`%.17g`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Exported by gaussian-head\n")
        offset = 1
        for part in parts:
            verts, tris = _validate_mesh_arrays(part.vertices, part.faces, part.name)
            handle.write(f"o {part.name}\n")
            np.savetxt(handle, verts, fmt="v %.17g %.17g %.17g")
            np.savetxt(handle, tris + offset, fmt="f %d %d %d")
            offset += len(verts)


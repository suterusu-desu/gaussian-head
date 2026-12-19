"""Calibrate the disconnected optical layers and sample the complete eyelid margin.

The two dimensionless GNM layer contractions are the attachment recipe. Globe
placement is estimated afresh from the paired, open-eye neutral photographs.
The subject and the expression basis are left untouched.
"""

from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..volumetric.base_rig import CORNEAL_APEX_INDEX
from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK
from .geometry import project

# Scale the inner pigment-bearing surface and the anterior optical shell
# separately about the same joint. These are relative to the fitted v4 mesh.
INNER_SCALE = .965
OUTER_SCALE = .866


def _translations(apices, W, K, data, excluded):
    xy = np.asarray(data["xy"], float)
    if xy.shape != (len(W), 478, 2):
        raise ValueError("Eye calibration needs 478 neutral landmarks per view")
    good = (W[:, 2, 2] > .90) & np.isfinite(xy[:, 468:]).all((1, 2))
    good[np.asarray(excluded, dtype=int)] = False
    if "score" in data:
        score = np.asarray(data["score"], float).reshape(-1)
        if len(score) != len(W):
            raise ValueError("Expected one detector score per neutral camera")
        good &= np.isfinite(score)
        good &= score >= (7. if np.any(score[good] > 1.) else .8)
    for upper, lower, iris in ((159, 145, 468), (386, 374, 473)):
        width = np.linalg.norm(xy[:, iris + 1] - xy[:, iris + 3], axis=1)
        good &= (width > 4.) & (xy[:, lower, 1] - xy[:, upper, 1] > .38 * width)
    if good.sum() < 6:
        raise ValueError("Insufficient paired open eyes in neutral views")
    observed = xy[good][:, [468, 473]]
    if np.median(observed[:, 0, 0] - observed[:, 1, 0]) >= 0.:
        raise ValueError("Neutral eye landmarks disagree with GNM side order")
    w, k = W[good].astype(float), K[good].astype(float)
    # A frontal orbit does not constrain z independently of gaze. Preserve the
    # subject's depth and the shared pivot of both layers on each eye.
    def residual(t):
        delta = np.pad(t.reshape(2, 2), ((0, 0), (0, 1)))
        return project(apices + delta, w, k) - observed

    bound = .045 * np.linalg.norm(apices[1] - apices[0])
    result = least_squares(lambda x: residual(x).ravel(), np.zeros(4), bounds=(-bound, bound),
                           loss="soft_l1", f_scale=1.5)
    before = np.median(np.linalg.norm(residual(np.zeros(4)), axis=2), axis=0)
    after = np.median(np.linalg.norm(residual(result.x), axis=2), axis=0)
    if not result.success or np.any(after > 5.) or not np.isfinite(after).all():
        raise ValueError("Unreliable neutral iris fit")
    translation = np.pad(result.x.reshape(2, 2), ((0, 0), (0, 1)))
    return translation, {"paired_views": int(good.sum()), "translation_mm": translation.tolist(),
                         "initial_median_px": before.tolist(), "fitted_median_px": after.tolist()}


def _layers(vertices, faces, groups, centers, translation):
    out = vertices.copy()
    sides = [groups["right_eye"], groups["left_eye"]]
    inner, outer = groups["eye_interiors"], groups["eye_exteriors"]
    if (np.any(sides[0] & sides[1]) or np.any(inner & outer)
            or not np.array_equal(sides[0] | sides[1], inner | outer)
            or not np.array_equal(groups["eyes"], inner | outer)
            or np.any(groups["skin_exterior"] & groups["eyes"])):
        raise ValueError("Expected separate left, right, interior and exterior eye surfaces")
    for side, c, delta in zip(sides, centers, translation, strict=True):
        for chart, scale in ((inner, INNER_SCALE), (outer, OUTER_SCALE)):
            mask = side & chart
            member = mask[faces]
            if not member.all(1).any() or (member.any(1) & ~member.all(1)).any():
                raise ValueError("Optical chart is absent or attached to another surface")
            out[mask] = c + scale * (vertices[mask] - c) + delta
    return out


@torch.no_grad()
def calibrate_field_eyes(rig, W, K, captures, *, exclude_views=None):
    """Return a separately bound field rig and diagnostics, before tissue seeding.

    'captures' is the fresh capture directory containing neutral_landmarks.npz.
    A caller may also pass an in-memory neutral landmark mapping.
    """
    W, K = np.asarray(W), np.asarray(K)
    if K.shape == (3, 3):
        K = np.broadcast_to(K, (len(W), 3, 3))
    if W.shape != (len(W), 4, 4) or K.shape != (len(W), 3, 3):
        raise ValueError("Expected a registered neutral camera stack")
    if exclude_views is None:
        exclude_views = DEFAULT_NEUTRAL_CHECK if len(W) == 361 else ()
    if isinstance(captures, (str, Path)):
        with np.load(Path(captures) / "neutral_landmarks.npz", allow_pickle=False) as obs:
            captures = dict(obs)
    centers = rig.J_rest_np[[3, 2]].astype(float)
    markers = [CORNEAL_APEX_INDEX[name] for name in ("right", "left")]
    apex = centers + OUTER_SCALE * (rig.V_rest_np[markers] - centers)
    shift, stats = _translations(apex, W, K, captures, exclude_views)
    vertices = _layers(rig.V_rest_np, rig.F_np, rig.G, centers, shift)
    r = rebind_rest(rig, vertices)
    return r, {**stats, "inner_scale": INNER_SCALE, "outer_scale": OUTER_SCALE}


@torch.no_grad()
def rebind_rest(rig, vertices):
    """Refresh the joint regressor, part assignments and tangent frames together."""
    r = copy(rig)
    r.V_rest_np = vertices
    r.J_rest_np = (r.J_reg_np @ r.V_rest_np).astype("f")
    r.V_rest = torch.as_tensor(r.V_rest_np, device=r.device)
    r.J_rest = torch.as_tensor(r.J_rest_np, device=r.device)
    # Socket triangles can change banks as the measured eye line moves.
    r.tri_part_np = r._classify_triangles()
    r.tri_part = torch.as_tensor(r.tri_part_np, device=r.device, dtype=torch.long)
    r.nbr_idx_np, r.nbr_mask_np = r._build_jbs_adjacency(max_deg=6)
    r.nbr_idx = torch.as_tensor(r.nbr_idx_np, device=r.device, dtype=torch.long)
    r.nbr_mask = torch.as_tensor(r.nbr_mask_np, device=r.device, dtype=torch.float32)
    e, r.T_c, r.k_c, r.n_c = r.triangle_frames(r.V_rest)
    r.E_c_inv = torch.linalg.inv(e)
    a, b, _ = r.V_rest[r.F].unbind(1)
    u = torch.nn.functional.normalize(b - a, dim=-1, eps=1e-8)
    r.R_c = torch.stack([u, torch.linalg.cross(r.n_c, u, dim=-1), r.n_c], -1)
    return r


def _sample(area, select, density, minimum, rng, kind, size, opacity):
    """Stochastic rounding of area budgets and a stratified sequence on each face."""
    active = np.flatnonzero(select & (area > 1.e-4))
    if not len(active):
        raise ValueError("Missing metric optical tissue support")
    count = np.maximum(minimum, np.floor(area[active] * density + rng.random(len(active))).astype(int))
    tri = np.repeat(active, count)
    t = np.arange(len(tri)) - np.repeat(count.cumsum() - count, count)
    u = np.sqrt((t + .5) / np.repeat(count, count))
    v = (t * .61803398875 + rng.random(len(area))[tri]) % 1.
    bary = np.stack([1 - u, u * (1 - v), u * v], 1).astype("f")
    return (tri, bary, np.full(len(tri), kind, "i4"), np.full(len(tri), size, "f"),
            np.full(len(tri), opacity, "f"))


def _area(tri):
    return .5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)


def lid_samples(rig, rng):
    """Seed both sides of the physical eye opening, exterior first then inner seam."""
    v, f, g = rig.V_rest_np, rig.F_np, rig.G
    sockets = g["eye_sockets"]
    inside = sockets[f]
    border = f[inside.any(1) & ~inside.all(1)]
    rim = np.unique(border[~sockets[border]])
    if not len(rim):
        raise ValueError("Cannot locate the eye socket boundary")
    tri = v[f]
    area = _area(tri)
    distance = cKDTree(v[rim]).query(tri.mean(1))[0]
    skin = g["skin_exterior"][f].all(1) & (distance < 5.7)
    seam = inside.any(1) & (distance < 2.3)
    outer = _sample(area, skin, 13., 3, rng, 1, .247, .50)
    inner = _sample(area, seam, 9., 1, rng, 1, .245, .46)
    return tuple(np.concatenate(pair) for pair in zip(outer, inner, strict=True))


def globe_samples(rig, rng):
    """Keep the complete rotating pigment layer, including temporarily occluded facets."""
    f = rig.F_np
    mask = rig.G["eye_interiors"][f].all(1)
    return _sample(_area(rig.V_rest_np[f]), mask, 5.6, 2, rng, 3, .43, .92)

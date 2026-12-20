"""Constrain a new neutral fit with a corresponding level-two GNM surface.

The guide supplies positions and quad topology only. Fit offsets on the new
cage, before expression fitting and Gaussian attachment. Its original vertex
order, joints, skinning and expression directions stay in the capture frame.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .geometry import align_similarity, mesh_graph, normals


def _subdivide(q, count):
    """Return the Catmull-Clark evaluation matrix and the ordered child quads."""
    start = q.ravel()
    end = np.roll(q, -1, axis=1).ravel()
    edges, ids, owners = np.unique(
        np.sort(np.column_stack((start, end)), axis=1),
        axis=0, return_inverse=True, return_counts=True,
    )
    ids = ids.ravel()
    row = np.repeat(np.arange(len(q)), 4)
    if (owners > 2).any() or (start == end).any():
        raise ValueError("Invalid manifold control mesh")

    def incidence(i, j, shape):
        return sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=shape)

    vf = incidence(start, row, (count, len(q)))
    ve = incidence(edges.ravel(), np.repeat(np.arange(len(edges)), 2), (count, len(edges)))
    ef = incidence(ids, row, (len(edges), len(q)))
    f = vf.T * .25
    midpoint = ve.T * .5
    edge = sparse.diags(np.where(owners == 1, 1., .5)) @ midpoint
    edge += sparse.diags((owners == 2) * .25) @ ef @ f
    degree = ve.sum(axis=1).A1
    valence = vf.sum(axis=1).A1
    boundary = degree != valence
    if (valence == 0).any() or (degree - valence > 1).any():
        raise ValueError("Invalid or unused control vertex")
    interior = (~boundary) / degree
    control = sparse.diags(np.where(boundary, .5, 1. - 3. / degree))
    control += sparse.diags(interior / valence) @ vf @ f
    control += sparse.diags(2 * interior / degree) @ ve @ midpoint
    # On an open boundary give each neighbouring control 1/8 and the centre 3/4.
    control += (ve[:, owners == 1] @ midpoint[owners == 1]) * .25
    mid = count + ids.reshape(q.shape)
    children = np.column_stack((start, mid.ravel(), count + len(edges) + row, np.roll(mid, 1, axis=1).ravel()))
    return sparse.vstack((control, edge, f), format="csr"), children


def _correspondence(faces, count, guide):
    """Verify all descendants. Sharing the original vertex prefix is insufficient."""
    if (faces.ndim != 2 or faces.shape[1] != 3 or len(faces) % 2 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= count):
        raise ValueError("Expected indexed paired GNM triangles")
    a, b = np.split(faces, 2)
    if not np.array_equal(a[:, [2, 0]], b[:, [0, 2]]):
        raise ValueError("Expected paired GNM triangles in canonical order")
    first, q1 = _subdivide(np.column_stack((a, b[:, 1])), count)
    second, q2 = _subdivide(q1, first.shape[0])
    with np.load(guide, allow_pickle=False) as data:
        if "vertices" not in data or "quads" not in data:
            raise ValueError("Expected guide vertices and quads")
        verts, quads = data["vertices"], data["quads"]
    if quads.dtype.kind not in "iu" or not np.array_equal(quads, q2):
        raise ValueError("Guide has different topology or vertex order")
    if (verts.shape != (second.shape[0], 3) or verts.dtype.kind != "f"
            or not np.isfinite(verts).all()):
        raise ValueError("Expected finite level-two guide vertices")
    return second @ first, verts.astype(float, copy=False)


def _mobility(v, faces, groups):
    movable = groups["skin_exterior"] & groups["hockey_mask"]
    for name in ("forehead_region", "left_temple_region", "right_temple_region", "ears",
                 "eye_sockets", "eyes", "upper_lip", "lower_lip", "mouth_sock"):
        movable &= ~groups[name]
    graph = mesh_graph(v, faces)
    # Use geodesic distance so the falloff cannot jump to an adjacent surface.
    dist = sparse.csgraph.dijkstra(graph, indices=np.flatnonzero(~movable), min_only=True)
    ramp = np.clip((dist - 2.) / 6., 0., 1.)
    return graph, movable * ramp * ramp * (3. - 2. * ramp)


def _align(source, target, weights):
    mask = weights > 0
    a, b, w = source[mask], target[mask], weights[mask]
    if len(a) < 16:
        raise ValueError("Insufficient mobile skin support for guide registration")
    importance = w.copy()
    for _ in range(5):
        R, t = align_similarity(a, b, importance)
        error = np.linalg.norm(a @ R + t - b, axis=1)
        importance = w / (1 + (error / 2.) ** 2)
    scale = np.linalg.norm(R[0])
    if not .5 < scale < 2 or np.percentile(error, 95) > 6. or np.max(error) > 12.:
        raise ValueError("Guide shape or units incompatible with the fitted neutral")
    return R, t


def _limit(v, faces, delta):
    """Back off locally around folds, severe area changes and degenerate edges."""
    def area(x):
        a, b, c = x[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    baseline = area(v)
    norm2 = np.sum(baseline ** 2, axis=1)
    for _ in range(12):
        test = area(v + delta)
        dot = np.sum(test * baseline, axis=1)
        length2 = np.sum(test * test, axis=1)
        bad = (dot < .55 * norm2) | (length2 > 1.7 ** 2 * norm2) | (dot ** 2 < .75 * norm2 * length2)
        if not np.any(bad):
            return delta
        delta[np.unique(faces[bad])] *= .5
    raise ValueError("Cannot transfer surface without local folds")


def transfer_surface(actor, model, groups, surface_guide, cloud):
    """Fuse a registered guide with independent observations on the new head."""
    v = actor["v"].astype(float)
    faces = np.asarray(model["triangles"])
    cloud = np.asarray(cloud, dtype=float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        raise ValueError("Expected finite neutral observations")
    B, ref = _correspondence(faces, len(v), surface_guide)
    graph, strength = _mobility(v, faces, groups)
    dense = B @ v
    # Exclude any mixed stencil from both registration and the guide loss.
    use = (B @ (strength > 0).astype(float)) > .9999
    R, t = _align(ref, dense, (B @ strength) * use)
    target = ref[use] @ R + t
    current = dense[use]
    warp = target - current
    error = np.linalg.norm(warp, axis=1)
    if not len(error) or np.max(error) > 12.:
        raise ValueError("Guide contains incompatible local geometry")

    # Pull the dense displacement back through the actual two subdivision
    # stencils. Unknowns are signed offsets on the fresh cage normals. Neither
    # old tangent coordinates nor the guide's contact corrections are copied.
    active = np.flatnonzero(strength > 0)
    H = B[use][:, active]
    n = normals(v, faces)[active]
    normal = H @ n
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    A = sum(H.multiply(n[:, j]).multiply(normal[:, j, None]) for j in range(3)).tocsr()
    signed = np.sum(warp * normal, axis=1)
    confidence = 1 / (1 + (error / 2.) ** 2)
    guide_weight = confidence / 16.  # sixteen child quads per parent
    rhs = guide_weight * signed

    # Prefer the new observations when they disagree with the spatial prior.
    # Query the full surface first. A point on a protected part must not be
    # reassigned to its nearest mobile neighbour at a contact boundary.
    dist, ix = cKDTree(dense).query(cloud)
    keep = (dist < 3.) & use[ix]
    ii = np.searchsorted(np.flatnonzero(use), ix[keep])
    if len(ii) < 3:
        raise ValueError("Insufficient fresh neutral observations near the guide")
    observed = np.sum((cloud[keep] - current[ii]) * normal[ii], axis=1)
    obs_weight = 1 / (1 + (dist[keep] / 1.5) ** 2)
    fresh = np.bincount(ii, obs_weight, minlength=A.shape[0])
    rhs += np.bincount(ii, obs_weight * observed, minlength=A.shape[0])

    # Penalize displacement differences across short edges. Include boundary
    # edges to the zero-displacement vertices in the diagonal of the system.
    # Bending energy damps point-cloud noise without penalizing a coherent lift.
    adjacency = graph.copy()
    adjacency.data.fill(1.)
    laplace = sparse.eye(len(v)) - sparse.diags(1 / adjacency.sum(1).A1) @ adjacency
    bending = laplace.tocsr()[:, active]
    graph.data = 1 / np.maximum(graph.data, .5) ** 2
    L = sparse.csgraph.laplacian(graph).tocsr()[active][:, active]
    prior = sparse.diags(.1 + 2. * (1. - strength[active]) ** 2)
    system = A.T @ sparse.diags(guide_weight + fresh) @ A + .6 * L + prior
    system += 32. * (bending.T @ bending)
    offset = sparse.linalg.spsolve(system.tocsc(), A.T @ rhs)
    if not np.isfinite(offset).all():
        raise ValueError("Nonfinite surface transfer")
    delta = np.zeros_like(v)
    delta[active] = n * (strength[active] * offset.clip(-2., 2.))[:, None]
    delta = _limit(v, faces, delta)
    new = (v + delta).astype(actor["v"].dtype)
    update = new - actor["v"]
    result = dict(actor, v=new, residual=actor["residual"] + update)
    moved = np.linalg.norm(update[active], axis=1)
    prediction = np.sum((B[use] @ update) * normal, axis=1)
    report = dict(
        guide_vertices=len(ref), samples=len(target), fresh_points=len(ii),
        scale=float(np.linalg.norm(R[0])), moved=int((moved > 0).sum()),
        offset_mm_p50_p95_max=np.percentile(moved, [50, 95, 100]).tolist(),
        guide_normal_mae_mm=[float(np.mean(abs(signed - x))) for x in (0., prediction)],
        capture_normal_mae_mm=[float(np.mean(abs(observed - x))) for x in (0., prediction[ii])],
    )
    return result, report


def supported_displacement(v, faces, groups, n, disp, observations):
    """Calibrate the free Gaussian centres against measured surface depths.

    Centres in a volume can lie well behind the visible skin. Regress measured
    point-to-plane residuals on the proposed displacement in each neighbourhood,
    regularizing the local gain towards the whole face's measured gain. A gain
    in [0, 1] can suppress a false correction but cannot reverse or amplify one.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2 or observations.shape[1] != 3 or not np.isfinite(observations).all():
        raise ValueError("Expected finite triangulated skin observations")
    region = groups["skin_exterior"] & groups["hockey_mask"]
    dist, idx = cKDTree(v).query(observations)
    keep = (dist < 4.) & region[idx]
    i = idx[keep]
    if len(np.unique(i)) < 3:
        raise ValueError("Insufficient skin observations for guided attachment")
    residual = np.sum((observations[keep] - v[i]) * n[i], axis=1)
    weight = 1 / (1 + (dist[keep] / 2.5) ** 2)
    terms = np.zeros((len(v), 2))
    np.add.at(terms, i, (weight * disp[i])[:, None] * np.column_stack((residual, disp[i])))
    cross, energy = terms.sum(0)
    average = np.clip(cross / max(energy, 1e-9), 0., 1.)
    prior = energy / region.sum()

    # Average sufficient statistics, so isolated noisy points have little pull.
    graph = mesh_graph(v, faces)
    adjacency = graph.copy()
    adjacency.data.fill(1.)
    walk = sparse.diags(1 / np.maximum(adjacency.sum(1).A1, 1)) @ adjacency
    for _ in range(12):
        terms = walk @ terms
    gain = np.clip((terms[:, 0] + prior * average) / (terms[:, 1] + prior + 1e-9), 0., 1.)

    # Preserve the existing free-field fit outside the face, fading across
    # the cheek and jaw on the mesh rather than across neighbouring surfaces.
    distance = sparse.csgraph.dijkstra(graph, indices=np.flatnonzero(region), min_only=True)
    t = np.clip(distance / 14., 0., 1.)
    gain += (1 - gain) * t * t * (3 - 2 * t)
    return _limit(v, faces, n * (gain * disp)[:, None])

# SPDX-License-Identifier: MIT
"""Measure the same-side wet margin and recover attachment on the original triangles."""

import functools

import numpy as np
import torch
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from gaussian_head_actor.raw.lower_contact import body
from gaussian_head_actor.volumetric.oral_field.sources import smooth


def topology(support):
    faces, rest = support["F"], support["V0"]
    tags = np.full(len(faces), -1, int)
    tags[support["b"]] = support["part"]
    edge = np.intersect1d(faces[tags == 5], faces[tags == 8])
    if len(edge) < 3:
        raise ValueError("Unresolved shared wet rim")
    return tags, edge[np.argsort(rest[edge, 0])]


def visible(vertices, faces, candidate, frame):
    """Depth-test the wet rim against the entire mesh in the native camera."""
    view, K = frame["W"], frame["K"]
    h, w = frame["raw"].shape[:2]
    pos = vertices @ view[:3, :3].T + view[:3, 3]
    if not np.isfinite(pos).all() or np.min(pos[:, 2]) <= 1.0:
        raise ValueError("Invalid registered wet-rim camera")
    screen = pos[:, :2] / pos[:, 2:] * np.diag(K)[:2] + K[:2, 2] - 0.5
    tri = screen[faces]
    low = np.maximum(0, np.ceil(tri.min(1))).astype(int)
    high = np.minimum([w - 1, h - 1], np.floor(tri.max(1))).astype(int)
    # Only triangles covering a possible rim sample need depth tests.
    low = np.maximum(low, low[candidate].min(0))
    high = np.minimum(high, high[candidate].max(0))
    keep = np.flatnonzero((low <= high).all(1))
    size = high[keep] - low[keep] + 1
    area = size[:, 0] * size[:, 1]
    if area.sum() > 8_000_000:
        raise ValueError("Degenerate wet-rim projection")
    k = np.repeat(np.arange(len(keep)), area)
    index = np.arange(len(k)) - np.repeat(np.cumsum(area) - area, area)
    j = keep[k]
    xy = low[j] + np.column_stack((index % size[k, 0], index // size[k, 0]))
    a, b, c = tri[j].astype("d").transpose(1, 0, 2)

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    det = cross(b - a, c - a)
    valid = abs(det) > 1.0e-9
    inv = 1.0 / np.where(valid, det, 1.0)
    x = cross(xy - a, c - a) * inv
    y = cross(b - a, xy - a) * inv
    bary = np.column_stack([1.0 - x - y, x, y])
    good = valid & (bary >= -1.0e-7).all(1)
    pixels = xy[good, 1] * w + xy[good, 0]
    depth = np.sum(bary[good] / pos[faces[j[good]], 2], axis=1)
    # Highest inverse depth is nearest the camera.
    order = np.argsort(-depth, kind="stable")
    pixels, first = np.unique(pixels[order], return_index=True)
    hit = j[good][order[first]]
    use = candidate[hit]
    return hit[use], frame["raw"].reshape(-1, 3)[pixels[use]]


def transition(vertices, support, rim, tags, candidate, frame):
    faces, rest = support["F"], support["V0"]
    hit, color = visible(vertices, faces, candidate, frame)
    current = vertices[faces[hit]]
    normal = np.cross(current[:, 1] - current[:, 0], current[:, 2] - current[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-6)
    facing = normal @ frame["W"][2, :3]
    # Quantise the rest midline to the same millimetre lattice as the
    # lateral exclusion band. No colour is reflected across this boundary.
    station = rest[faces[hit], 0].mean(1) - np.rint(np.median(rest[rim, 0]))
    r, g, b = color.astype("f").T
    select = (
        (facing < -0.1) & (abs(station) > 8) & (r - g > 24) & (abs(b - g) < 15) & (g < 125) & (r < 210)
    )
    dist = cKDTree(vertices[rim]).query(current[select].mean(1))[0].astype("f")
    signed = dist * np.where(tags[hit[select]] == 8, -1.0, 1.0)
    profile = np.full((2, 33, 3), np.nan)
    for side, sign in enumerate((-1, 1)):
        use = station[select] * sign > 0
        for j, knot in enumerate(np.linspace(-8.0, 8.0, 33)):
            sample = use & (abs(knot - signed) < 0.85 + 0.125 * abs(knot))
            if sample.any():
                profile[side, j] = color[select][sample].mean(0)
    return profile, len(hit)


def measure(net, support, survey):
    """A large cheek or a high-resolution exposure gets one vote per station."""
    tags, rim = topology(support)
    rest, faces = support["V0"], support["F"]
    distance = cKDTree(rest[rim]).query(rest[faces].mean(1))[0]
    candidate = np.isin(tags, [5, 8]) & (distance < 12.0)
    cap = survey.cap
    yaw = np.degrees(np.arctan2(cap.W[:, 2, 0], cap.W[:, 2, 2]))
    gap = survey.layout["metric"][:, 21]
    rows = survey.train[(gap[survey.train] > 14.5) & (abs(yaw[survey.train]) > 17.0)]
    if len(rows) < 6:
        raise ValueError("Insufficient oblique wet-rim observations")
    profiles = []
    count = 0
    for frame in survey.samples(rows):
        e = torch.as_tensor(cap.e[[frame["row"]]], dtype=torch.float32)
        vertices = body(net, e)[0].detach().cpu().numpy()
        profile, hits = transition(vertices, support, rim, tags, candidate, frame)
        profiles.append(profile)
        count += hits
    if len(profiles) != len(rows) or np.min(np.isfinite(profiles).sum(0)) < 2:
        raise ValueError("Incomplete bilateral wet-rim observations")
    table = ndimage.gaussian_filter1d(np.nanmedian(profiles, axis=0), 1.8, axis=1)
    return table.astype("f") / 255.0, rows, count


def geodesic(faces, rest, tags, rim):
    # Signed material distance is defined on the lip and mucosa only.
    cells = faces[np.isin(tags, [5, 8])]
    edges = np.column_stack([cells.ravel(), np.roll(cells, 1, axis=1).ravel()])
    a, b = np.unique(np.sort(edges, axis=1), axis=0).T
    distance = np.linalg.norm(rest[a] - rest[b], axis=1)
    graph = csr_matrix((distance, (a, b)), shape=(len(rest), len(rest)))
    path = dijkstra(graph, directed=False, indices=rim)
    order = np.argmin(path, axis=0)
    return path[order, np.arange(len(rest))], order


@functools.lru_cache(maxsize=128)
def simplex(n):
    """Centroidal quadrature with the same number of sites as the source face."""
    if not 1 <= n <= 512:
        raise ValueError("Invalid number of lining sites on one face")
    count = max(8, int(3.0 * np.sqrt(n)))
    i, j = np.tril_indices(count)
    base = np.column_stack([i - j, j, count - 1 - i]).astype(float) + 0.41
    base /= base.sum(1, keepdims=True)
    centers = np.full((n, 3), 1.0 / 3.0)
    delta = np.full(len(base), np.inf)
    for k in range(n):
        if k:
            centers[k] = base[delta.argmax()]
        delta = np.minimum(delta, np.linalg.norm(base - centers[k], axis=1))
    for _ in range(6):
        cluster = np.argmin(cdist(base, centers), axis=1)
        num = np.maximum(np.bincount(cluster, minlength=n), 1)
        centers = np.column_stack([np.bincount(cluster, weights=x, minlength=n) / num for x in base.T])
    if not np.allclose(centers.sum(1), 1.0, atol=1.0e-6):
        raise ValueError("Degenerate lining quadrature")
    return centers


def barycentric(points, tri):
    centered = tri - tri.mean(1, keepdims=True)
    inv = np.linalg.pinv(centered.transpose(0, 2, 1), rcond=1.0e-4)
    w = np.einsum("nij,nj->ni", inv, points - tri.mean(1)) + 1.0 / 3.0
    w = np.maximum(w, 0.0)
    return w / w.sum(1, keepdims=True)


def layout(support, package, table):
    rest, faces, binding = support["V0"], support["F"], support["b"]
    tags, rim = topology(support)
    distance, station = geodesic(faces, rest, tags, rim)
    center = len(rim) // 2
    mid = np.column_stack([(station - center) / center, distance])[faces].mean(1)
    near = np.isin(tags, [5, 8]) & (mid[:, 1] < 10.0) & (abs(mid[:, 0]) > 0.04)
    use = near[binding]
    use[package["lining_index"]] = False
    src = np.flatnonzero(use)
    ids, inv, num = np.unique(binding[src], return_inverse=True, return_counts=True)
    base = rest[faces[ids]].astype("d")
    area = np.linalg.norm(np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0]), axis=1) * 0.5
    local = mid[ids]
    weight = smooth((abs(local[:, 0]) - 0.08) / 0.30) * smooth((10.0 - local[:, 1]) / 4.0)
    lip = tags[ids] == 5
    weight *= np.where(lip, smooth((5.3 - local[:, 1]) / 2.0), 1.0)
    anchor = barycentric(support["base"][src], base[inv])
    centers = np.sum(base[inv] * anchor[:, :, None], axis=1)
    for row, count in enumerate(num):
        if lip[row]:
            continue
        quadrature = simplex(int(count))
        loc = np.flatnonzero(inv == row)
        a, b = linear_sum_assignment(cdist(centers[loc], quadrature @ base[row]))
        anchor[loc[a]] = quadrature[b]
    valid = weight[inv] > 0
    idx, anchor, src = inv[valid], anchor[valid], src[valid]
    tri = faces[ids[idx]]
    side = np.sum(station[tri] * anchor, axis=1) > center
    arc = np.sum(distance[tri] * anchor, axis=1)
    wall = ~lip[idx]
    # Protect all measured rigid sites. Only pre-existing posterior support
    # may shorten toward its own mesh under a wide wet opening.
    hard = np.flatnonzero(package["mask"])[package["crown"][:, 12] > 0.0]
    free = np.setdiff1d(np.flatnonzero(support["part"] == 10), hard)
    behind = rest[faces[binding[free]]].mean(1) - package["origin"]
    reach = smooth((abs(behind[:, 0]) - 7.0) / 6.0) * smooth((behind[:, 2] + 0.9) / 6.0)
    lower = free[reach > 0.001]
    posterior = faces[binding[lower]]
    location = barycentric(support["base"][lower], rest[posterior])
    if not wall.any() or not len(lower):
        raise ValueError("No independent posterior lining support")
    return {
        "rim": rim,
        "index": src,
        "face": tri,
        "side": side.astype("i8"),
        "area": area[idx].astype("f"),
        "shade": (weight[idx] * np.where(wall, 1.0, 0.54)).astype("f"),
        "arc": np.where(wall, -arc, arc).astype("f"),
        "table": table,
        "patch": np.r_[src[wall], lower],
        "patch_face": np.vstack([tri[wall], posterior]),
        "weight": np.r_[weight[idx[wall]], reach[reach > 0.001]].astype("f"),
        "anchor": np.vstack([anchor[wall], location]).astype("f"),
        "count": num[idx[wall]],
    }

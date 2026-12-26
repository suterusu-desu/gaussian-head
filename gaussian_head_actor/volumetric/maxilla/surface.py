# SPDX-License-Identifier: MIT
"""Conserve hard support by anatomical crown and reconstruct its measured diffuse field."""

import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .common import array_hash, identity
from .evidence import ramp
from .rays import tags_of


def components(d):
    F = d["F"]
    V = d["V"]
    hard = (
        (d["teeth"][F].sum(1) >= 2) & (d["gums"][F].sum(1) < 2) & (d["upper_teeth_and_gums"][F].sum(1) >= 2)
    )
    gum = (d["gums"][F].sum(1) >= 2) & (d["upper_teeth_and_gums"][F].sum(1) >= 2)
    faces = F[hard]
    edges = np.stack([faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)])
    graph = coo_matrix((np.ones(edges.shape[1]), tuple(edges)), shape=(len(V),) * 2)
    _n, labels = connected_components(graph, directed=False)
    meaning = labels[F[:, 0]]
    pieces = np.unique(meaning[hard])
    if len(pieces) != 16:
        raise ValueError("Unexpected upper dental topology")
    center = np.stack([V[labels == p].mean(0) for p in pieces])
    # Identify left and right by the anatomical sagittal plane, then order
    # each side by depth. No assumption about camera convention or pose.
    side = center[:, 0] > np.median(center[:, 0])
    crown = np.zeros(len(F), "i")
    for positive in (True, False):
        use = np.where(side == positive)[0]
        if len(use) != 8:
            raise ValueError("Insufficient hemiarch support")
        for j, slot in enumerate(use[np.argsort(center[use, 2])], 1):
            crown[hard & (meaning == pieces[slot])] = j if positive else -j
    return crown, gum


def sample(d, s):
    crown, gum = components(d)
    active = (crown != 0) | gum
    tri = np.flatnonzero(active)
    b = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [3, 3, 1], [1, 3, 3], [3, 1, 3]], "f")
    b /= b.sum(1)[:, None]
    face = np.repeat(tri, len(b))
    bary = np.tile(b, (len(tri), 1))
    refs = {k: s[k] for k in ("tri", "upper", "lower")}
    center = (d["V"][d["F"][face]] * bary[:, :, None]).sum(1)
    depth = (center[:, 2] - s["near"]) / s["span"]
    return dict(
        **refs,
        face=face,
        b=bary,
        center=center,
        crown=crown[face],
        depth=depth,
        tag=tags_of(d["F"], d)[face],
        angle=-np.ones(len(face), "f"),
        seal=array_hash(s["seal"], face, bary, center),
    )


def native(d, s):
    crown, gum = components(d)
    molar = crown[d["bind"]]
    rigid = np.zeros(len(molar), bool)
    rigid[s["rigid"]] = True
    hard = (d["tag"] == 9) & (molar != 0)
    lining = (d["tag"] == 9) & gum[d["bind"]]
    return hard & ~rigid, hard & rigid, lining & ~rigid, lining & rigid, molar


def physical_mass(cov, alpha):
    # Integrated optical thickness in each Gaussian's most resolved plane.
    eig = np.linalg.eigvalsh(cov).clip(0.0025)
    area = np.sqrt(eig[:, 1] * eig[:, 2])
    return -np.log1p(-alpha.clip(0.0, 0.985)) * area


def transport(d, s):
    hard, gone, gingiva, removed, crown = native(d, s)
    xyz = d["x0"].astype(float)
    src = np.flatnonzero(hard | gingiva)
    active = (hard | gingiva)[d["subset"]]
    cov = d["cov0"].astype(float)
    alpha = d["alpha0"].ravel().astype(float)
    a = alpha[src]
    Q = cov[active]
    p = xyz[src]
    m = physical_mass(Q, a).clip(1.0e-5)
    weight = m.copy()
    moment = np.zeros((len(m), 3))
    for i in range(-8, 9):
        survivors = np.flatnonzero(crown[src] == i)
        lost = np.flatnonzero((gone | removed) & (crown == i))
        if len(lost) == 0 or len(survivors) < 6:
            continue
        step, j = cKDTree(p[survivors]).query(xyz[lost], 6)
        j = survivors[j]
        R = cov[np.searchsorted(d["subset"], lost)]
        lost_mass = physical_mass(R, alpha[lost])
        # Conserve the first two optical moments within a tooth. A missing
        # support can never cross from a cheek, gum or different crown.
        kernel = np.exp(-0.5 * (step / 0.68) ** 2)
        kernel *= ramp((2.2 - step) / 0.95)
        kernel /= kernel.sum(1, keepdims=True).clip(1.0e-8)
        additional = (kernel * lost_mass[:, None]).ravel()
        target = j.ravel()
        diff = (xyz[lost, None] - p[j]).reshape(-1, 3)
        np.add.at(weight, target, additional)
        np.add.at(moment, target, additional[:, None] * diff)
    mean = moment / weight[:, None]
    norm = np.linalg.norm(mean, axis=1).clip(1.0e-8)
    shift = mean * np.minimum(1.0, 0.72 / norm)[:, None]
    return {
        "index": src,
        "crown": crown[src],
        "x": p + shift,
        "seal": array_hash(s["certificate"], src, d["x0"][src], Q, a),
    }


def shape(book):
    faces = book["tri"][book["topology"]]
    v = np.unique(faces)
    remap = np.full(len(book["rest"]), -1, int)
    remap[v] = np.arange(len(v))
    edges = np.unique(np.sort(np.column_stack([faces.ravel(), faces[:, [1, 2, 0]].ravel()]), axis=1), axis=0)
    i, j = remap[edges].T
    verts = book["rest"][v].astype(float)
    distances = np.linalg.norm(verts[i] - verts[j], axis=1).clip(0.035)
    fraction = book["teeth"][v].astype(float)
    fraction[book["gum"][v] & book["teeth"][v]] = 0.5
    # The continuous scalar on shared vertices interpolates gingival seams without
    # treating oral lining or tongue as a dental neighbor.
    edge = (1.0 - 0.84 * abs(fraction[i] - fraction[j])) / (0.50 + distances / np.median(distances))
    A = coo_matrix((edge, (i, j)), shape=(len(v), len(v))).tocsr()
    A = A + A.T
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    q = remap[book["tri"][book["face"]]]
    if q.min() < 0:
        raise ValueError("Non-maxillary sample")
    b = book["b"].astype(float)
    P = coo_matrix((b.ravel(), (np.repeat(np.arange(len(q)), 3), q.ravel())), shape=(len(q), len(v))).tocsr()
    return L, P, v, verts, i, j, distances, q


def reach(verts, i, j, length, tri, points, anchors):
    # Exact support radius on the connected upper arch. The path enters and
    # leaves the edge graph on a triangle's own three vertices.
    link = np.linalg.norm(points[:, None] - verts[tri], axis=2)
    x = np.full(len(verts), np.inf)
    np.minimum.at(x, tri[anchors].ravel(), link[anchors].ravel())
    idx = np.flatnonzero(np.isfinite(x))
    u = len(verts)
    uu = np.r_[i, np.full(len(idx), u)]
    vv = np.r_[j, idx]
    g = coo_matrix((np.r_[length, x[idx].clip(1.0e-6)], (uu, vv)), shape=(u + 1, u + 1)).tocsr()
    path = dijkstra(g, indices=u, directed=False)
    # Within one triangle, a straight segment is a valid shorter path.
    dist = (path[tri] + link).min(1)
    order = np.sort(tri, 1)
    byface = np.unique(order, axis=0, return_inverse=True)[1]
    for face in np.unique(byface[anchors]):
        q = np.flatnonzero(byface == face)
        guide = q[anchors[q]]
        delta = points[q, None] - points[guide][None]
        dist[q] = np.minimum(dist[q], np.linalg.norm(delta, axis=2).min(1))
    dist[anchors] = 0.0
    return dist


def geometry(d, body):
    addr = d["bind"][body["index"]]
    tri = d["V"][d["F"][addr]].astype(float)
    pose = body["x"]
    uv = np.linalg.pinv((tri[:, 1:] - tri[:, :1]).transpose(0, 2, 1)) @ (pose - tri[:, 0])[:, :, None]
    b = np.c_[1.0 - uv[:, :, 0].sum(1), uv[:, :, 0]].clip(0.0, 1.0)
    b /= b.sum(1)[:, None]
    point = (tri * b[:, :, None]).sum(1)
    return addr, b, point, np.linalg.norm(point - pose, axis=1)


def material(d, s, body, book, guide_set):
    addr, bary, center, off = geometry(d, body)
    crown, gum = components(d)
    feature = guide_set["index"]
    target = np.zeros_like(center)
    confidence = np.zeros(len(off))
    radius = np.full(len(off), np.inf)
    for k in range(-8, 9):
        which = np.flatnonzero(book["crown"][feature] == k)
        take = feature[which]
        active = np.flatnonzero(body["crown"] == k)
        if len(take) < 12:
            if k:
                raise ValueError(f"Insufficient angular support on crown {k}")
            continue
        topology = crown == k if k else gum
        graph = {
            "tri": d["F"],
            "topology": topology,
            "teeth": d["teeth"],
            "gum": d["gums"],
            "rest": d["V"],
            "face": np.r_[book["face"][take], addr[active]],
            "b": np.vstack([book["b"][take], bary[active]]),
        }
        L, P, v, verts, i, j, length, tri = shape(graph)
        points = np.vstack([book["center"][take], center[active]])
        anchors = np.arange(len(points)) < len(take)
        distance = reach(verts, i, j, length, tri, points, anchors)[~anchors]
        A = P[anchors]
        sample = guide_set["target"][which].astype(float)
        w = guide_set["strength"][which].astype(float).clip(0.05)
        prior = np.median(sample, axis=0)
        # Smooth only over this tooth's own surface. Constrain the unresolved
        # far side with that same crown's measured diffuse response.
        estimate = sample.copy()
        for _ in range(5):
            residual = np.linalg.norm(estimate - sample, axis=1)
            weight = w / np.sqrt(1.0 + (residual / 0.105) ** 2)
            m = A.T @ diags(weight)
            H = m @ A + 0.31 * L + 0.08 * eye(len(v))
            rgb = spsolve(H.tocsc(), m @ sample + 0.08 * np.broadcast_to(prior, (len(v), 3)))
            estimate = A @ rgb
        solved = np.clip(P[~anchors] @ rgb, 0.0, 1.0)
        if k == 0:
            activity = ramp((0.115 * s["span"] - distance) / (0.075 * s["span"]))
        else:
            activity = ramp((0.215 * s["span"] - distance) / (0.14 * s["span"]))
        activity *= ramp((0.035 * s["span"] - off[active]) / (0.024 * s["span"]))
        target[active] = solved
        confidence[active] = activity
        radius[active] = distance
        low, hi = np.percentile(sample[:, 0] * 255.0, [10, 90])
        print(
            "crown",
            k,
            "guides",
            len(take),
            "carriers",
            len(active),
            "lit",
            int((activity > 0.5).sum()),
            "median",
            np.rint(prior * 255.0).astype(int),
            "red p10/90",
            int(low),
            int(hi),
            flush=True,
        )

    return {
        "index": body["index"],
        "crown": body["crown"],
        "target": target.astype("f"),
        "confidence": confidence.astype("f"),
        "distance": radius.astype("f"),
        "opening": guide_set["opening"],
        "evidence": guide_set["evidence"],
        "seal": body["seal"],
    }


def shells(d, s, material, body, tissue):
    crown, _ = components(d)
    profile = tissue["profile"][0]
    axis = np.arange(129) * 0.5 - 32.0
    transfer = (d["A"] - d["V"])[d["upper_teeth_and_gums"]].mean(0)
    local = d["A"] - s["origin"]
    prepared = []
    for k in np.unique(body["crown"]):
        if k == 0:
            continue
        available = np.flatnonzero(body["crown"] == k)
        idx = body["index"][available]
        full = d["F"][crown == k]
        v = local[full]
        g0 = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        area = 0.5 * np.linalg.norm(g0, axis=1)
        n = len(available)
        # Equal surface area sample density. Sampling is deterministic and
        # uses no photograph, source frame labels, or novel model weights.
        rank = np.arange(n) + 0.5
        face = np.searchsorted(np.cumsum(area), rank * area.sum() / n)
        frac = ((rank + 0.5) * 0.7548776662467) % 1.0
        first = np.sqrt(((rank + 0.5) * 0.569840290998) % 1.0)
        bary = np.c_[1.0 - first, first * (1.0 - frac), first * frac]
        pos = (v[face] * bary[:, :, None]).sum(1)
        normal = g0[face] / (2.0 * area[face, None]).clip(1.0e-6)
        # Reattach near the original support with minimum total squared work.
        raw = body["x"][available] + transfer - s["origin"]
        order = linear_sum_assignment(cdist(raw, pos, "sqeuclidean"))[1]
        pos = pos[order]
        normal = normal[order]
        pitch = np.sqrt(area.sum() / n)
        # Estimate local measured light on the final surface, restricted to
        # the same anatomical component and actual observed supports.
        distance, nei = cKDTree(raw).query(pos, 9)
        candidates = material["target"][available][nei]
        weight = np.exp(-0.5 * (distance / 0.84) ** 2)
        weight /= weight.sum(1, keepdims=True).clip(1.0e-12)
        color = (weight[:, :, None] * candidates).sum(1)

        center = pos.copy()
        x, y, z = center.T
        _top, tip, front, plate = [np.interp(x, axis, knots) for knots in profile.T]
        # Align native occlusal height against the oral side of the recovered
        # rigid face. Full coverage extends behind the incisal edge.
        primary = ramp((front + 9.0 - z) / 5.0) * plate
        edge = tip - 0.90
        tip_base = np.percentile(y, 98.0)
        scale = np.clip(tip - tip_base - 0.30, -1.0, 2.0)
        y0 = y + scale * ramp((y - tip_base + 6.0) / 4.0) * primary
        y1 = edge - 0.20 * np.logaddexp(0.0, (edge - y0) / 0.20)
        center[:, 1] = y0 + primary * (y1 - y0)
        center[:, 2] = z + plate * 0.24 * np.logaddexp(0.0, (front + 0.35 - z) / 0.24)
        offset = center + s["origin"] - transfer - d["x0"][idx]
        norm = np.linalg.norm(offset, axis=1)
        # Keep owner-local Gaussian displacements bounded.
        if np.max(norm) > 11.0:
            raise ValueError("Cross-component mapping")
        sigma = np.clip(0.91 * pitch, 0.265, 0.49)
        cov = (
            np.eye(3)[None] * (sigma * sigma)
            + (0.185**2 - sigma * sigma) * normal[:, :, None] * normal[:, None, :]
        )
        opacity = np.full(n, 0.84)
        # A fixed arch is illuminated through the live opening at runtime.
        activity = np.ones(n)
        prepared.append(
            {
                "index": idx,
                "delta": offset,
                "cov": cov,
                "alpha": opacity,
                "active": activity,
                "target": color,
                "strength": activity,
                "crown": body["crown"][available],
            }
        )
        print(
            "crown",
            k,
            "n",
            n,
            "pitch",
            round(pitch, 3),
            "shift",
            np.percentile(norm, [50, 90, 99]).round(2),
            "alpha",
            round(np.mean(opacity), 2),
            flush=True,
        )
    result = {k: np.concatenate([p[k] for p in prepared]) for k in prepared[0]}
    order = np.argsort(result["index"])
    output = {k: arr[order].astype("f" if arr.dtype.kind == "f" else arr.dtype) for k, arr in result.items()}
    output.update(opening=material["opening"], evidence=material["evidence"], seal=body["seal"])
    return output


def calibrate(d, s, tissue, book, guide):
    body = transport(d, s)
    mat = material(d, s, body, book, guide)
    package = shells(d, s, mat, body, tissue)
    i = package["index"]
    if not np.isfinite(package["target"]).all() or np.min(package["target"][:, 0]) <= 0.0:
        raise ValueError("Missing posterior material")
    package["signature"] = identity(d["x0"], d["F"], d["V"], d["tag"], s["rigid"], i)
    package["component"] = hashlib.sha256(package["crown"].tobytes()).hexdigest()
    package["alpha"] = np.maximum(package["alpha"], d["alpha0"][i].ravel()).astype("f")
    A = d["A"]
    shift = np.median((A - d["V"])[d["upper_teeth_and_gums"]], axis=0)
    package["light_pose"] = np.vstack([A[d["upper_lip"]], A[d["lower_lip"]], shift]).astype("f")
    return package

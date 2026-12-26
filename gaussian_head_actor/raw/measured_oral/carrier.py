# SPDX-License-Identifier: MIT
"""Fit Gaussians on angularly measured rigid dental coordinates."""

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from gaussian_head_actor.volumetric.oral_field.sources import smooth


def texture(rgb, alpha, sigma, detail):
    # Undo only the overlap measured at our fixed lattice spacing. The reconstructed
    # site colours remain inside a small quantile margin around their neighbours.
    def blur(x):
        return nd.gaussian_filter(x, (sigma, sigma, 0), mode="nearest")

    dose = blur(alpha[..., None])

    def forward(x):
        return blur(x * alpha[..., None]) / np.maximum(dose, 0.03)

    out = rgb.copy()
    for _ in range(2):
        residual = (rgb - forward(out)) * smooth((dose - 0.20) / 0.45)
        proposal = out + detail * residual
        out = rgb + np.clip(proposal - rgb, -0.065, 0.045)
    return np.clip(out, 0.01, 1.08)


def geometry(chart, origin, lower, dy, dz, detail=0.95, sizing=0.71):
    p = chart["xyz"].copy()
    x, y = chart["x"], chart["y"]
    n = chart["normal"]
    step = float(y[1] - y[0])
    raw = chart["albedo"]
    support = chart["uniform"]
    angle = chart["dose"]
    s = 1 if lower else -1
    h = s * (y[:, None] - chart["margin"])
    core = smooth((support - 0.075) / 0.42)
    valid_depth = smooth((angle - 2.0) / 7.0)
    if lower:
        gingiva = 0.0
        span = 17.0
        end = 6.4
    else:
        r, g, _b = np.moveaxis(raw, -1, 0)
        cost = nd.distance_transform_edt(core < 0.55) * step
        red = smooth((r - g - 0.025) / 0.09) * smooth((r - 0.24) / 0.20)
        gingiva = smooth((1.9 - cost) / 0.60) * smooth((h - 3.8) / 1.45) * red * 0.91
        end = 11.7
        span = 21.0
    weight = np.maximum(core, gingiva) * valid_depth * smooth((span - abs(x[None])) / 1.45)
    weight *= smooth((h + 0.22) / 0.43) * smooth((end - h) / 1.2)
    alpha = 0.862 * weight
    # Material follows the stereo arch. One per-arch registration is constant under
    # all angles and all expressions. No shape or colour comes from a runtime camera.
    p[:, :, 1] += dy
    p += dz * n[None]
    c = texture(raw, alpha, sizing, detail)
    dx = np.gradient(p, axis=1)
    dy3 = np.gradient(p, axis=0)
    length = np.linalg.norm(dx, axis=2, keepdims=True)
    dx *= np.clip(length, 0.70 * step, 1.95 * step) / np.maximum(length, 1.0e-5)
    f = np.stack([sizing * dx, 0.96 * sizing * dy3, 0.38 * step * np.broadcast_to(n, p.shape)], -1)
    cov = f @ f.transpose(0, 1, 3, 2)
    ok = alpha > 0.036
    group, _ = nd.label(ok)
    ok &= np.bincount(group.ravel())[group] >= 12
    block = np.column_stack((p[ok] + origin, cov[ok].reshape(-1, 9), alpha[ok], c[ok])).astype("f")
    if not np.any(ok) or not np.isfinite(block).all() or np.linalg.eigvalsh(cov[ok]).min() <= 0:
        raise ValueError("Unresolved or singular dental geometry")
    print(
        "rigid part",
        9 + lower,
        "sites",
        ok.sum(),
        "y span",
        np.round(np.percentile(p[ok, 1], [0.5, 99.5]), 3),
        "mean",
        np.round(c[ok].mean(0) * 255, 1),
        flush=True,
    )
    return block


def resample(chart, step):
    x, y = chart["x"], chart["y"]
    fine = float(y[1] - y[0])
    if step <= fine * 1.001:
        return chart
    xs = np.arange(x[0], x[-1] + 1e-4, step, dtype="f")
    ys = np.arange(y[0], y[-1] + 1e-4, step, dtype="f")
    grid = np.meshgrid((ys - y[0]) / fine, (xs - x[0]) / fine, indexing="ij")

    def sample(arr):
        if arr.ndim == 3:
            return np.stack([sample(z) for z in np.moveaxis(arr, -1, 0)], -1)
        return nd.map_coordinates(arr, grid, order=1, mode="nearest")

    result = {k: sample(chart[k]) for k in ("xyz", "albedo", "uniform", "dose")}
    normal = np.stack([np.interp(xs, x, c) for c in chart["normal"].T], 1).astype("f")
    result.update(x=xs, y=ys, normal=normal, margin=np.interp(xs, x, chart["margin"]).astype("f"))
    return result


def slots(layout, dose, tag, model):
    ids = np.flatnonzero(layout["tag"] == tag)
    match = cKDTree(model[:, :3])
    distance = match.query(layout["coord"][ids])[0]
    # Prefer sites with negligible accumulated training-ray mass.
    rank = np.sqrt(np.maximum(0.0, dose[ids])) + 0.002 * np.minimum(distance, 20.0)
    pick = ids[np.argsort(rank, kind="stable")[: len(model)]]
    if not len(pick) or len(pick) != len(model) or dose[pick].max() > 0.15:
        raise ValueError(f"Insufficient low-exposure carriers on part {tag}")
    print(
        "recovered",
        tag,
        len(model),
        "moved optical dose",
        dose[pick].sum(),
        "of",
        dose[ids].sum(),
        "maximum",
        dose[pick].max(),
        flush=True,
    )
    return pick[np.argsort(layout["coord"][pick, 0])], model[np.argsort(model[:, 0])]


def envelope(template, tags, origin):
    u = np.arange(-32.0, 32.01, 0.5, dtype="f")
    result = []
    for t in [9, 10]:
        occupied = (template[:, 12] > 0.2) & (tags == t)
        x, y, z = (template[occupied, :3] - origin).T
        profile = np.zeros((len(u), 4), "f")
        for j, center in enumerate(u):
            ids = abs(x - center) < 0.58
            if ids.sum() >= 4:
                profile[j] = [y[ids].min(), y[ids].max(), np.median(z[ids]), 1.0]
        pick = profile[:, 3] > 0.0
        if pick.sum() < 18:
            raise ValueError("Insufficient exposed arch breadth")
        for j in range(3):
            profile[:, j] = np.interp(u, u[pick], profile[pick, j])
        result.append(nd.gaussian_filter1d(profile, 1.2 if t == 9 else 1.5, axis=0))
    return np.stack(result)


def wet_samples(layout, prior):
    ids, local, j = np.intersect1d(np.flatnonzero(layout["use"]), prior["blade"], return_indices=True)
    if (
        not len(ids)
        or not (layout["tag"][local] == 11).all()
        or not np.allclose(layout["coord"][local], prior["origin"][j], atol=1.0e-3, rtol=0.0)
    ):
        raise ValueError("Wet samples belong to another field")
    rgb = prior["wet"][j]
    conf = prior["confidence"][j]
    reliable = (rgb[:, 0] - rgb[:, 1] > 0.145) & (rgb[:, 1] < 0.36) & (rgb[:, 0] > 0.23) & (conf > 0.65)
    if reliable.sum() < 25:
        raise ValueError("Insufficient uncontaminated samples of the tongue")
    xyz = layout["coord"][local]
    near, idx = cKDTree(xyz[reliable]).query(xyz, k=12)
    q = np.exp(-0.5 * (near / 1.6) ** 2)
    clean = (rgb[reliable][idx] * q[:, :, None]).sum(1) / np.maximum(q.sum(1), 1e-6)[:, None]
    target = np.where(reliable[:, None], rgb, clean)
    weight = conf * smooth((5.0 - near[:, 0]) / 2.0)
    valid = weight > 0.03
    print(
        "observed wet supports",
        len(ids),
        "reliable",
        int(reliable.sum()),
        "recovered",
        valid.sum(),
        flush=True,
    )
    return {
        "wet_index": local[valid].astype("i"),
        "wet_rgb": target[valid].astype("f"),
        "wet_weight": weight[valid].astype("f"),
    }


def wall_layout(F, V0, tag, b, dose, c0):
    sock = np.flatnonzero(tag == 8)
    if len(dose) != len(sock):
        raise ValueError("Wrong dose shape")
    buf = []
    # Quadrature on the original triangle. Neighbouring edges and vertices receive
    # the same support regardless of articulation or camera. Existing high-energy
    # particles remain available for the detail and optical response.
    rows = np.vstack([np.eye(3) * 0.575 + 0.425 / 3.0, -0.375 * np.eye(3) + 1.375 / 3.0])
    for i in np.unique(b[sock]):
        face = F[i]
        q = V0[face]
        m = q.mean(0)
        if not (15.0 < abs(m[0]) < 31.0 and -79.0 < m[2] < -49.0 and 55.0 < m[1] < 88.0):
            continue
        v = np.flatnonzero(b[sock] == i)
        u = sock[v]
        if len(u) < 6:
            continue
        active = np.argsort(dose[v], kind="stable")[:6]
        index = u[active]
        lateral = smooth((abs(m[0]) - 15.0) / 4.7)
        reach = smooth((m[2] + 79.0) / 5.0) * smooth((-m[2] - 49.0) / 5.0)
        normal = np.cross(q[1] - q[0], q[2] - q[0])
        tangent = abs(normal[0]) / max(np.linalg.norm(normal), 1.0e-7)
        weight = lateral * reach * smooth((tangent - 0.05) / 0.4)
        if weight < 0.03:
            continue
        # Protect training-visible sites. On incompletely observed triangles a
        # faint rest wash is more stable than invented fitted highlights.
        weight = weight * smooth((0.35 - dose[v[active]]) / 0.24)
        color = np.median(c0[u], axis=0).clip(0.005, 0.4)
        for j in np.flatnonzero(weight > 0.01):
            buf.append((index[j], face, rows[j], weight[j], color))
    if not buf:
        raise ValueError("No usable sites for lining coverage")
    k, f, h, w, rgb = (np.asarray(v) for v in zip(*buf, strict=True))
    return {
        "index": k,
        "face": f,
        "bary": h.astype("f"),
        "weight": w.astype("f"),
        "color": rgb.astype("f"),
    }

# SPDX-License-Identifier: MIT
"""Perspective-correct first hits on the full mesh. No renderer or native extension."""

import numpy as np


def project(V, F, W, K, corner, size):
    world = V @ W[:3, :3].T + W[:3, 3]
    p = world @ K.T
    xyz = np.ascontiguousarray(np.c_[p[:, :2] / p[:, 2:] - corner[None], world[:, 2]], "f")
    tri = xyz[F]
    a, b, c = tri.transpose(1, 0, 2)
    ax, ay = (a[:, :2] - c[:, :2]).astype(float).T
    bx, by = (b[:, :2] - c[:, :2]).astype(float).T
    det = ax * by - ay * bx
    x0, y0 = np.maximum(np.floor(tri[:, :, :2].min(1)), 0.0).astype(int).T
    x1, y1 = np.minimum(np.ceil(tri[:, :, :2].max(1)), size - 1).astype(int).T
    valid = (abs(det) >= 1.0e-9) & (tri[:, :, 2].min(1) >= 1.0) & (x1 >= x0) & (y1 >= y0)
    width = x1 - x0 + 1
    count = np.where(valid, width * (y1 - y0 + 1), 0)
    if count.sum() > 4_000_000:
        raise ValueError("Degenerate projected mesh")
    i = np.repeat(np.arange(len(F)), count)
    off = np.arange(len(i)) - (np.cumsum(count) - count)[i]
    y, x = np.divmod(off, width[i])
    x += x0[i]
    y += y0[i]
    dx = x + 0.5 - c[i, 0]
    dy = y + 0.5 - c[i, 1]
    u = (dx * by[i] - dy * bx[i]) / det[i]
    v = (ax[i] * dy - ay[i] * dx) / det[i]
    t = 1.0 - u - v
    ok = (u >= 0.0) & (v >= 0.0) & (t >= 0.0)
    j = y[ok] * size + x[ok]
    i = i[ok]
    z = 1.0 / (u[ok] / a[i, 2] + v[ok] / b[i, 2] + t[ok] / c[i, 2])
    depth = np.full(size * size, np.inf, "f")
    np.minimum.at(depth, j, z.astype("f"))
    # Depth is stored in float32. The first address owns an exact tie.
    nearest = depth[j] == z.astype("f")
    face = np.full(size * size, len(F), "i")
    np.minimum.at(face, j[nearest], i[nearest])
    latter = z < depth[j]
    np.maximum.at(face, j[latter], i[latter])
    face[face == len(F)] = -1
    return face.reshape(size, size), depth.reshape(size, size)


def tags_of(F, G):
    tags = np.ones(len(F), "i")
    for j, k in enumerate(["mouth_sock", "tongue", "teeth", "gums", "upper_lip", "lower_lip"]):
        tags[G[k][F].sum(1) >= 2] = min(j + 2, 6)
    return tags


def angle(t, W):
    a, b, c = t.transpose(1, 0, 2)
    n = np.cross(a - b, c - b)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1.0e-8)
    d = -W[:3, 3] @ W[:3, :3] - t.mean(1)
    d /= np.linalg.norm(d, axis=1, keepdims=True).clip(1.0e-8)
    return np.einsum("ij,ij->i", n, d)


def hits(V, F, tags, W, K, center, img, unit, ref):
    # Every projection uses all mesh faces and the original full sensor transform.
    size = int(np.ceil(100 * unit))
    corner = np.rint(center).astype(int) - size // 2
    face, z = project(V, F, W, K, corner, size)
    ids = ref["face"]
    t = V[F[ids]]
    xyz = (t * ref["b"][:, :, None]).sum(1)
    a = angle(t, W)
    cam = xyz @ W[:3, :3].T + W[:3, 3]
    uv = cam @ K.T
    xy = uv[:, :2] / uv[:, 2:]
    ij = np.floor(xy).astype(int)
    valid = ((ij >= corner) & (ij < corner + size) & (ij >= 0) & (ij < np.array(img.shape[:2])[::-1])).all(1)
    j, i = (ij - corner).clip(0, size - 1).T
    first = face[i, j]
    front = z[i, j]
    approx = valid & (first >= 0) & (np.abs(cam[:, 2] - front) < 0.75) & (tags[first] == ref["tag"])
    # Alternate angle and local pigment classes are kept separate. Do not infer
    # evidence from a projected ray crossing a foreground tooth of another class.
    facing = a * np.sign(ref["angle"])
    solid = approx & (facing > 0.25)
    clean = solid.copy()
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y = (i + di).clip(0, size - 1)
        x = (j + dj).clip(0, size - 1)
        clean &= (face[y, x] >= 0) & (tags[face[y, x]] == ref["tag"]) & (np.abs(z[y, x] - cam[:, 2]) < 1.2)
    return clean

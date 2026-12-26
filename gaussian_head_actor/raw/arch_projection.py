"""Project the two GNM enamel edges into a native supplemental exposure.

The inner lip loop limits the aperture. Its midpoint is a poor estimate of the
bite, particularly when a raised lip exposes only the upper incisors. This CPU
helper estimates which arch can support each part of that loop. It does not
supply tooth colour, change a driver or assume the learned Dental residual.
"""

from __future__ import annotations

from gaussian_head_actor.limits import FACE_LIMIT
import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_closing, minimum_filter1d


class _Arch:
    def __init__(self, mask, triangles, rest, basis):
        faces = triangles[mask[triangles].all(1)]
        if not len(faces):
            raise ValueError("GNM enamel surface missing")
        ids, ix = np.unique(faces.ravel(), return_inverse=True)
        ix = ix.reshape(-1, 3)
        edges = np.concatenate([ix[:, [0, 1]], ix[:, [1, 2]], ix[:, [2, 0]]])
        self.edges = np.unique(np.sort(edges, axis=1), axis=0)
        self.rest = np.ascontiguousarray(rest[ids], dtype="f")
        shape = basis[:, ids].reshape(len(basis), -1)
        self.active = np.flatnonzero(np.any(shape != 0, axis=1))
        self.basis = np.ascontiguousarray(shape[self.active], dtype="f")
        self.limits = np.where((self.active >= 350) & (self.active < 382), 14., np.where(self.active < 350, FACE_LIMIT, 3.5)).astype("f")

    def edge(self, expr, P, width, upper):
        v = self.rest
        if len(self.active):
            controls = np.clip(expr[self.active], -self.limits, self.limits)
            v = v + (controls @ self.basis).reshape(-1, 3)
        h = v @ P[:, :3].T + P[:, 3]
        if not np.isfinite(h).all() or (h[:, 2] <= 0).any():
            raise ValueError("Invalid dental projection")
        # Exact scanline intersections on the projected mesh. Sparse vertex
        # samples leave gaps several pixels wide at oblique angles.
        x, y = (h[:, :2] / h[:, 2:]).T
        i, j = self.edges.T
        lo = np.ceil(np.minimum(x[i], x[j])).clip(0, width).astype(int)
        hi = np.ceil(np.maximum(x[i], x[j])).clip(0, width).astype(int)
        count = hi - lo
        start = np.cumsum(count) - count
        column = np.arange(count.sum()) + np.repeat(lo - start, count)
        i, j = np.repeat(self.edges, count, axis=0).T
        t = (column - x[i]) / (x[j] - x[i])
        y = (1 - t) * y[i] + t * y[j]
        z = 1. / ((1 - t) / h[i, 2] + t / h[j, 2])
        x = column
        depth = np.full(width, np.inf)
        np.minimum.at(depth, x, z)
        depth = minimum_filter1d(depth, 3)
        # One incisor thickness in millimetres, independent of the camera.
        near = z <= depth[x] + 7.5
        sign = 1 if upper else -1
        edge = np.full(width, -np.inf)
        np.maximum.at(edge, x[near], sign * y[near])
        support = np.flatnonzero(np.isfinite(edge))
        if len(support) < 4:
            raise ValueError("No dental surface on sensor")
        # Close narrow gaps between adjacent crowns, so a dental seam
        # cannot transfer a full tooth's support to the opposite arch.
        edge = grey_closing(edge, size=5)

        def curve(values):
            return np.interp(np.arange(width), support, values[support])

        return gaussian_filter1d(curve(sign * edge), 1.), curve(depth)


class ArchProjection:
    """Build once per actor. Keep the two dental surfaces and their nonzero expression modes."""

    def __init__(self, rest, basis, triangles, upper, lower):
        self.upper = _Arch(upper, triangles, rest, basis)
        self.lower = _Arch(lower, triangles, rest, basis)

    @classmethod
    def from_context(cls, ctx):
        with np.load(ctx.resolve_gnm_model()) as model:
            names = list(model["vertex_group_names"])
            groups = model["vertex_groups"]
            triangles = model["triangles"]
            skinning = model["skinning_weights"]
        folder = ctx.resolve_vertex_groups_dir()

        def group(key):
            if folder is not None and (folder / (key + ".npz")).is_file():
                with np.load(folder / (key + ".npz")) as file:
                    if key in file:
                        return file[key] > .5
            return groups[names.index(key)] > .5

        teeth = group("teeth")
        upper = teeth & group("upper_teeth_and_gums")
        lower = teeth & group("lower_teeth_and_gums")
        with np.load(ctx.rest_mesh) as field, np.load(ctx.resolve_subject()) as subject:
            rest, basis = field["rest"], subject["basis"]
        # The actor's rig applies gaze only to the two ocular joints and
        # bounds cranial expression. Neither may displace the teeth here.
        if np.any(skinning[2:, upper | lower]) or np.any(basis[:200, upper | lower]):
            raise ValueError("Unexpected gaze or upper-face weights on enamel")
        return cls(rest, basis, triangles, upper, lower)

    def project(self, e, g, W, K):
        """Return native y and front depth per x for both enamel edges."""
        if np.shape(g) != (2,) or np.shape(e) != (383,) or not np.isfinite(g).all() or not np.isfinite(e).all():
            raise ValueError("Invalid GNM controls")
        P = np.asarray(K) @ np.asarray(W)[:3]
        width = int(round(2 * K[0, 2]))  # Supplemental sensors have a centred principal point.
        if not 1 <= width <= 8192:
            raise ValueError("Invalid supplemental sensor width")
        return self.upper.edge(e, P, width, True), self.lower.edge(e, P, width, False)

    def boundary(self, rows, j):
        """Lower if sensor row > returned y[column]. None for a sealed mouth."""
        xy = rows["xy"][j]
        if np.linalg.norm(xy[14] - xy[13]) <= .025 * np.linalg.norm(xy[33] - xy[263]):
            return None
        (u, du), (l, dl) = self.project(*(rows[k][j] for k in ("e", "g", "W", "K")))
        # In an overbite the nearer tooth owns the overlap. Otherwise divide
        # only the space between the teeth, independently of lip position.
        return .5 * (u + l) + .5 * np.maximum(u - l, 0.) * np.tanh(dl - du)

"""Pose-space contact for the GNM lining and lids. All distances are in mm."""

import numpy as np
import torch
from torch.nn.functional import normalize


class SurfaceContact:
    def __init__(self, rest, triangles, groups):
        def indices(x):
            return torch.as_tensor(x, device=rest.device, dtype=torch.long)

        zones = ("left_cheek", "right_cheek", "chin", "upper_lip", "lower_lip",
                 "left_parotid", "right_parotid", "left_infraorbital", "right_infraorbital")
        face = groups["skin_exterior"] & np.any([groups[z + "_region"] for z in zones], axis=0)
        sock = groups["mouth_sock"]
        if np.any(face & sock) or not face.any() or not sock.any():
            raise ValueError("Expected separate GNM face and mouth lining")
        self.skin = indices(np.flatnonzero(face))
        self.lining = indices(np.flatnonzero(sock))
        self.faces = indices(triangles[face[triangles].any(1)])
        # Self and one-ring neighbours, with a row-normalized two-hop stencil.
        ids = np.full(len(rest), -1)
        ids[sock] = np.arange(sock.sum())
        edge = ids[triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)]
        a, b = edge[(edge >= 0).all(1)].T
        ring = np.eye(sock.sum(), dtype=np.float32)
        ring[a, b] = ring[b, a] = 1
        ring /= ring.sum(1, keepdims=True)
        self.smooth = rest.new_tensor(ring @ ring)
        self.sign = -self._normals(rest)[self.skin, 2].mean().sign()
        self.limit = self.depth(rest, self.sign * self._normals(rest))[0].clamp_min(-.8)
        self.eyes = []
        for side in ("left", "right"):
            orbit = groups[side + "_orbital_region"] & groups["skin"] & ~groups["eyes"]
            self.eyes.append((indices(np.flatnonzero(orbit)), indices(np.flatnonzero(groups[side + "_eye"]))))

    def _normals(self, v):
        a, b, c = v[self.faces].unbind(1)
        area = torch.linalg.cross(b - a, c - a)
        normals = torch.zeros_like(v)
        for k in range(3):
            normals.index_add_(0, self.faces[:, k], area)
        return normalize(normals, dim=1)

    def depth(self, v, normals):
        x = v[self.lining]
        # Only the discrete correspondence is detached. Retain gradients to
        # both surfaces, without rounding sub-mm distances in a TF32 GEMM.
        with torch.no_grad():
            diff = x[:, None] - v[self.skin][None]
            distance, j = diff.square().sum(-1).min(1)
            nearest = self.skin[j]
        n = normals[nearest]
        depth = ((x - v[nearest]) * n).sum(1)
        return torch.where(distance < 25 ** 2, depth, -9.), n

    def tuck(self, v, *, iterations=20):
        normals = self.sign * self._normals(v)
        active = True
        # Corners can traverse several adjacent faces before settling.
        # Bound the iteration count on CUDA without synchronizing the host.
        for _ in range(iterations):
            depth, n = self.depth(v, normals)
            p = (depth - self.limit).clamp_min(0)
            active = (p.max() >= .05) & active
            if v.device.type == "cpu" and not active:
                break
            delta = -n * p[:, None]
            correction = torch.where((p > 0)[:, None], delta, self.smooth @ delta)
            v = v.index_add(0, self.lining, correction * active)
        return v

    def globe(self, v, back):
        for orbit, eye in self.eyes:
            # Fit the anterior hemisphere in head space. Center the solve to
            # avoid cancellation when the head translates far from the origin.
            with torch.no_grad():
                points = v[eye]
                front = points[(points @ back).argsort()[:len(eye) // 2]]
                origin = front.mean(0)
                x = front - origin
                inverse, _ = torch.linalg.inv_ex(x.T @ x)
                center = origin + .5 * (inverse @ (x.T @ x.square().sum(1)))
                radii = torch.linalg.vector_norm(front - center, dim=1).sort().values
                radius = radii[round(.97 * (len(front) - 1))] + .25
            d = v[orbit] - center
            length = torch.linalg.vector_norm(d, dim=1)
            inside = (d @ back < -.35 * radius) & (length > .85 * radius)
            push = (radius - length).clamp_min(0) * inside
            v = v.index_add(0, orbit, normalize(d, dim=1) * push[:, None])
        return v

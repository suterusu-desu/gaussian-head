# SPDX-License-Identifier: MIT
"""An opt-in optical boundary on the existing moving neck Gaussians.

The measured hull supplies an outward direction. The center correction
is independent of the camera. Rays near the tangent may have a different
optical thickness, while the conditional tangential covariance stays fixed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .anterior import elevation
from .context import file_sha256
from .mandible import _indices
from .raster import smooth


def features(W, c):
    x, _, z = W[2, :3]
    angular = torch.stack((torch.ones_like(x), x, z, x*z, x*x-z*z,
                           x*(x*x-3*z*z), z*(3*x*x-z*z)))
    r, g, b = c.unbind(-1)
    pigment = torch.stack(((r+g+b-1.13)*1.1, (r-b-.128)*5., (r-.89).relu()*2.6,
                           (.3-r).relu()*3.1), 1)
    return torch.cat((angular.expand(len(c), -1), pigment), 1)


def along_normal(C, n, log_scale):
    """Change only variance in the normal coordinate.

    For a Gaussian X and scalar t = n'X, C n / std(t) is the part of X
    explained by one standard deviation of t. Its outer product is the
    covariance we can rescale without erasing independent tangent detail.
    """
    row = (C @ n[:, :, None]).squeeze(2)
    one_sigma = row / (row*n).sum(1, keepdim=True).clamp_min(1.e-6).sqrt()
    factor = torch.expm1(2.*log_scale.clamp(-1.62, .55))
    return C + one_sigma[:, :, None]*one_sigma[:, None, :]*factor[:, None, None]


def transport(x, C, o, W, normal, weight, delta):
    camera = -(W[:3, 3] @ W[:3, :3])
    v = F.normalize(camera[None] - x, dim=-1)
    tangent = smooth((.72-(v*normal).sum(1).abs())/.40)
    t = delta.tanh()
    offset = weight*t[:, 0]*1.42
    scale = weight*(1.27*t[:, 1] + .59*tangent*(t[:, 6]*v[:, 0]+t[:, 7]*v[:, 2]+t[:, 8]))
    depth = weight*(2.12*t[:, 2] + 2.85*tangent*(t[:, 3]*v[:, 0]+t[:, 4]*v[:, 2]+t[:, 5]))
    density = -torch.expm1(torch.log1p(-o.clamp_max(.999999))*torch.exp(depth.clamp(-5., 3.7)))
    return (x + offset[:, None]*normal, along_normal(C, normal, scale),
            torch.where(weight == 0., o, density))


class Throat:
    def __init__(self, data, A):
        def put(key, shape, limit):
            q = data[key]
            if (q.shape != shape or q.dtype != np.float32 or not np.isfinite(q).all()
                    or np.max(np.abs(q)) > limit):
                raise ValueError("Invalid throat calibration " + key)
            return torch.as_tensor(q, device=A.x.device)

        self.ids = torch.as_tensor(_indices(data["ids"], len(A.x)), device=A.x.device)
        n = len(self.ids)
        self.normal = put("normal", (n, 3), 1.01)
        self.weight = put("weight", (n,), 1.)
        self.delta = put("delta", (n, 9), 10.)
        self.light = put("light", (n, 11, 3), 6.)
        self.cross = put("cross", (n, 8, 3), 6.)
        rest = put("rest", (n, 3), 250.)
        part = A.part[self.ids]
        if (not torch.allclose(A.x[self.ids], rest, rtol=0, atol=1.e-4)
                or not ((part == 0) | (part == 1)).all() or (self.weight < 0).any()
                or (torch.linalg.vector_norm(self.normal, dim=1)-1.).abs().max() > .001):
            raise ValueError("Invalid throat anchor, part, normal or weight")

    @classmethod
    def load(cls, A, path, checkpoint, rest):
        with np.load(path, allow_pickle=False) as data:
            if (int(data["version"]) != 1 or str(data["checkpoint"]) != file_sha256(checkpoint)
                    or str(data["field"]) != file_sha256(rest)):
                raise ValueError("Throat calibration belongs to another actor")
            return cls(data, A)

    def apply(self, field, W):
        x, C, o, c = field
        i = self.ids
        X, S, alpha = transport(x[i], C[i], o[i], W, self.normal, self.weight, self.delta)
        rgb = c[i]
        delta = (features(W, rgb)[:, None] @ self.light).squeeze(1)
        up = (elevation(W, rgb)[:, None] @ self.cross).squeeze(1)
        light = (rgb + delta.clamp(-1.2, 1.2)).clamp(0., 1.5)
        color = (light + .51*torch.tanh(up/.51)).clamp(0., 1.5)
        return (x.index_copy(0, i, X), C.index_copy(0, i, S), o.index_copy(0, i, alpha),
                c.index_copy(0, i, color))

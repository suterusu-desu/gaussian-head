# SPDX-License-Identifier: MIT
"""A material prior for expressions and camera poses poorly covered together."""

from __future__ import annotations

import numpy as np
import torch

from .context import file_sha256
from .raster import smooth


def directional_basis(view):
    """Quadratic expansion in the head frame, ordered as in the offline solve."""
    a, u, v = view.unbind(-1)
    return torch.stack((torch.ones_like(a), a, u, v, a*u, a*v, u*v, a*a-u*u, 3*v*v-1), -1)


def uncertainty(q, view, sites, precision):
    # Posterior variance of a unit RBF kernel. A soft posterior avoids seams
    # when a new training view becomes the nearest one during a camera turn.
    point = torch.cat((q / 3.6, view / .57))
    gram = (-.5 * (sites - point).square().sum(-1)).exp()
    return (1. - gram @ (precision @ gram)).clamp(0., 1.)


def basis(q, centers):
    v = 1. / (2. * 3.3**2)
    radial = (-v * (centers - q.unsqueeze(-2)).square().sum(-1)).exp()
    delta = 1.3 * (radial - (-v * centers.square().sum(-1)).exp())
    return torch.cat((torch.ones_like(q[..., :1]), q[..., :5] / 6., delta), dim=-1)


class SkinSupport:
    """Transport photographed skin on the existing moving 3D Gaussians.

    Only the color changes. No history, image-space filter, new geometry or
    dependency on a particular sequence, control bank or capture time.
    """

    def __init__(self, A, path, checkpoint):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["checkpoint"]) != file_sha256(checkpoint):
                raise ValueError("Skin calibration and checkpoint differ")

            def index(key):
                value = archive[key]
                if (value.ndim != 1 or value.dtype.kind not in "iu" or len(value) < 1
                        or value.min() < 0 or value.max() >= len(A.x)
                        or np.unique(value).size != len(value)):
                    raise ValueError("Bad skin indices " + key)
                i = torch.as_tensor(value, device=A.x.device, dtype=torch.long)
                if not torch.all(A.part[i] == 0):
                    raise ValueError("Skin support includes non-skin Gaussians")
                return i

            def matrix(key, shape):
                value = archive[key]
                if (value.shape != shape or value.dtype != np.float32
                        or not np.isfinite(value).all() or np.abs(value).max() > 1000):
                    raise ValueError("Bad skin calibration " + key)
                return torch.as_tensor(value, device=A.x.device)

            self.ids = index("ids")
            self.probe = index("probe")
            n, p, m = len(self.ids), len(self.probe), len(archive["sites"])
            if not 1 <= m <= 164:
                raise ValueError("Bad support count")
            self.center = matrix("center", (p, 3))
            self.proj = matrix("proj", (9, 3*p))
            self.centers = matrix("centers", (22, 9))
            self.sites = matrix("sites", (m, 12))
            self.precision = matrix("precision", (m, m))
            self.material = matrix("material", (28, 3*n))
            self.light = matrix("lighting", (9, 3*n))
            self.driver_center = matrix("driver_center", (182,))
            self.driver_normal = matrix("driver_normal", (9, 182))
            ref = matrix("rest", (n, 3))
            if not torch.allclose(A.x[self.ids], ref, atol=1.e-4, rtol=0):
                raise ValueError("Wrong skin ordering or rest field")
        x, y, z = ref.unbind(1)
        margin = smooth((y-14.)/18.) * smooth((135.-y)/18.) * smooth((10.-z)/20.)
        side = smooth(((x-4.).abs()-28.)/18.) * smooth((y-23.)/15.)
        jaw = torch.maximum(smooth((y-73.)/19.), side)
        self.neutral = self.material[0].view(-1, 3)
        valid = smooth((self.neutral[:, 0]-.12)/.24)
        self.weight = margin * (.42 + .58 * jaw) * valid
        self.flank = self.weight * smooth(((x-4.).abs()-24.)/16.) * smooth((y-37.)/21.)

    def apply(self, x, W, color, e):
        motion = (x[self.probe] - self.center).reshape(-1)
        q = self.proj @ motion
        view = -W[2, :3]
        var = uncertainty(q, view, self.sites, self.precision)
        amount = smooth((var-.012)/.75) * smooth((q.square().sum()-.25)/7.)
        estimate = (basis(q, self.centers) @ self.material).view(-1, 3)
        neutral = (directional_basis(view) @ self.light).view(-1, 3)
        old = color[self.ids]
        # Keep angular detail from the neutral orbit. Bound the independent
        # color residual in extrapolation, where occluded layers can surface.
        angular = neutral - self.neutral
        target = estimate + .155 * torch.tanh(angular / .16)
        target = target + .032 * torch.tanh((old - estimate) / .04)
        w = (self.weight * amount)[:, None]
        corrected = torch.lerp(old, target.clamp(0., 2.), w)
        # Distinct GNM activations may yield the same surface pose. Limit
        # anomalous darkening along the side of the jaw when the color
        # decoder leaves the measured driver subspace. Preserve shadows
        # through interpolation between genuine performances.
        departure = self.driver_normal @ (e[200:382] - self.driver_center)
        gate = smooth(departure.norm()-1.) * smooth((q.square().sum()-.45)/5.)
        residual = corrected - (estimate + .086 * torch.tanh(angular / .11))
        outlier = smooth((-residual.mean(1)-.045)/.08)
        excess = residual - .027 * torch.tanh(residual / .027)
        limited = torch.lerp(corrected, (corrected - excess).clamp(0., 2.),
                             (gate * self.flank * outlier)[:, None])
        return color.index_copy(0, self.ids, limited)

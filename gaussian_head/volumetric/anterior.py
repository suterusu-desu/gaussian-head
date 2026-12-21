# SPDX-License-Identifier: MIT
"""Deform the front of the head as one contiguous material volume.

A photograph from the side constrains the outside of the lips. Moving only
the outside can put it behind the lining. The same smooth depth map acts on
the whole contact, including the covariance of every participating Gaussian.
"""

from __future__ import annotations

import numpy as np
import torch

from .context import file_sha256
from .mandible import _indices
from .raster import smooth


def features(W, color):
    """Low order functions of the incident direction and existing radiance."""
    x, _, z = W[2, :3]
    angular = torch.stack((torch.ones_like(x), x, z, x*x-z*z, x*z,
                           x*(x*x-3*z*z), z*(3*x*x-z*z)))
    r, g, b = color.unbind(-1)
    local = torch.stack(((r+g+b-1.12)*.96, (r-b-.175)*4.6, (r-.82).relu()*2.6,
                         (.29-r).relu()*4.6), 1)
    return torch.cat((angular.expand(len(color), -1), local), 1)


def elevation(W, color):
    """Lighting modes which vanish at the horizontal calibration orbit."""
    _, y, z = W[2, :3]
    up, down = torch.relu(-y-.022), torch.relu(y-.022)
    t = z*z-y*y
    direction = torch.stack((up, down, up*z, down*z, up*t, down*t))
    tone = (color.mean(1)-.425)*2.75
    warmth = (color[:, 0]-color[:, 2]-.14)*5.25
    local = torch.stack((tone, warmth), 1)*(up+down)
    return torch.cat((direction.expand(len(color), -1), local), 1)


def incidence(W, color, weight, motion):
    """Vertical light and the change in exposure as the outer lip uncovers the lining."""
    x, _, z = W[2, :3]
    g = motion.expand(len(weight))
    pose = torch.stack((g, g*x, g*z, g*(color.mean(1)-.425)*2.75,
                        g*(color[:, 0]-color[:, 2]-.14)*5.25, g*weight), 1)
    return torch.cat((elevation(W, color), pose), 1)


class Anterior:
    def __init__(self, data, A):
        device = A.x.device

        def sites(key):
            i = _indices(data[key], len(A.x))
            return torch.as_tensor(i, device=device)

        def put(key, shape, limit):
            a = data[key]
            if (a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                    or np.abs(a).max() > limit):
                raise ValueError("Invalid profile calibration " + key)
            return torch.as_tensor(a, device=device)

        self.ids = sites("ids")
        self.lip = sites("lip")
        self.nose = sites("nose")
        n = len(self.ids)
        self.origin = put("origin", (len(self.lip), 3), 220.)
        self.bridge = put("bridge", (len(self.nose), 3), 220.)
        self.shift = put("shift", (n,), 9.)
        self.grad = put("grad", (n, 3), 1.2)
        self.cover = put("cover", (n,), 1.)
        self.coeff = put("coeff", (n, 11, 3), 4.)
        # In the first (static) fit only the two overlapping charts exist.
        # A finished actor also carries the deformed neutral sample and the
        # appearance measured through the moving and vertical cameras.
        self.neutral = put("neutral", (n, 3), 220.) if "neutral" in data else None
        if self.neutral is not None:
            self.cross = put("cross", (n, 14, 3), 8.)
        self.eye = torch.eye(3, device=device)
        self.axis = self.eye[2]
        rest = put("rest", (n, 3), 220.)
        part = A.part[self.ids]
        if (not torch.allclose(A.x[self.ids], rest, atol=1.e-4, rtol=0)
                or not ((part == 0) | (part == 4) | (part == 5) | (part == 8) | (part == 11)).all()
                or (self.cover < 0).any() or (self.shift < 0).any() or (self.grad[:, 2] <= -.9).any()):
            raise ValueError("Inconsistent profile layout or inverted depth")

    @classmethod
    def load(cls, A, path, checkpoint, rest):
        with np.load(path, allow_pickle=False) as data:
            if (int(data["version"]) != 2 or "neutral" not in data
                    or str(data["checkpoint"]) != file_sha256(checkpoint)
                    or str(data["field"]) != file_sha256(rest)):
                raise ValueError("Profile belongs to another actor")
            return cls(data, A)

    def confidence(self, points):
        """A thick displaced layer must release over a longer distance.

        Turning the entire volume off with one lip-distance threshold made
        the deepest sites outrun the moving tissue on the return stroke.
        Relative travel along depth is more informative than a vertical
        slide. Thin corrections also defer to the two surrounding charts.
        """
        lip = (points[self.lip] - self.origin).square().sum(1).mean()
        nose = (points[self.nose] - self.bridge).square().sum(1).mean()
        if self.neutral is None:
            return 1. - smooth((nose-.05)/1.4)*(1.-self.cover) - smooth((lip-.08)/4.8)*self.cover, None
        x, y, z = (points[self.ids] - self.neutral).unbind(1)
        distance = torch.lerp(nose, lip, self.cover)
        energy = .16*x.square() + .026*y.square() + .92*z.square() + .18*distance
        local = (1. + energy/(.205+1.065*self.shift).square()).reciprocal().square()
        score = torch.relu(lip-.04)/.78 + torch.relu(nose-.025)/.47
        trust = 1. + .96*torch.expm1(-score)/(1.+(.72*self.shift)**4)
        return local * trust, -torch.expm1(-.44*lip-1.2*nose)

    def apply(self, field, W):
        x, C, opacity, c = field
        i = self.ids
        weight, motion = self.confidence(x)
        J = self.eye + self.axis[:, None] * (weight[:, None] * self.grad)[:, None, :]
        y = x[i] + self.axis * (self.shift * weight)[:, None]
        support = J @ C[i] @ J.mT
        signal = (features(W, c[i])[:, None] @ self.coeff).squeeze(1)
        rgb = (c[i] + .31 * torch.tanh(signal / .31) * weight[:, None]).clamp(0., 1.5)
        if motion is not None:
            u = incidence(W, c[i], weight, motion)
            change = (u[:, None] @ self.cross).squeeze(1)
            rgb = (rgb + .32*torch.tanh(change/.32)*weight[:, None]).clamp(0., 1.5)
        return (x.index_copy(0, i, y), C.index_copy(0, i, support), opacity,
                c.index_copy(0, i, rgb))

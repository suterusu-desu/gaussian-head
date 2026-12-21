# SPDX-License-Identifier: MIT
"""Transport the measured underside of the chin on a moving 3D Gaussian field."""

from __future__ import annotations

import numpy as np
import torch

from .context import file_sha256


def _ramp(value):
    t = np.clip(value, 0., 1.)
    return t*t*(3.-2.*t)


def basis(points):
    """Compact head-space chart, in millimetres in the neutral GNM frame."""
    x, y, z = points.T
    x = x - 4.
    u = (z + 71.) / 18.
    envelope = (_ramp((y - 91.) / 18.) * _ramp((128. - y) / 13.)
                * _ramp((-z - 36.) / 22.) * _ramp((z + 98.) / 11.)
                * _ramp((46. - np.abs(x)) / 17.))
    return envelope[:, None] * np.stack((np.ones_like(x), x / 24., u, (x / 28.)**2, u*x / 28.), 1)


def differential(points):
    """Derivative of the correction only. The input covariance has already been skinned."""
    p = points.astype(np.float64)
    steps = .001 * np.eye(3)
    return np.stack([(basis(p + d) - basis(p - d)) / .002 for d in steps], 1).astype(np.float32)


def radiance_basis(W, displacement, rgb):
    """Angular response and two local pigment features. No image or time inputs."""
    x, y, z = W[2, :3]
    d = 1. + displacement[0] / 3.42
    view = torch.stack((torch.ones_like(x), x, 1.35*y, z-.51, x*x-.42, .73*x*z, 1.2*y*z,
                        d, d*x, d*(z-.53), d*(x*x-.4)))
    r, g, b = rgb.unbind(-1)
    pigment = torch.stack(((r+g+b-1.18)*1.29, (r-b-.14)*5.2), 1)
    return torch.cat((view.expand(len(rgb), -1), pigment), 1)


def _indices(values, limit):
    if (values.ndim != 1 or values.dtype.kind not in "iu" or not len(values)
            or values.min() < 0 or values.max() >= limit or not np.all(values[1:] > values[:-1])):
        raise ValueError("Invalid mandibular site ordering")
    return values.astype(np.int64)


class Mandible:
    """Smooth chin displacement, its push-forward on support, and calibrated radiance.

    The neutral and open scans define an axis in actual vertex space. Local
    residuals vanish away from measured chin shapes, including for new control
    combinations. Blinks do not drive the correction.
    """

    def __init__(self, arrays, device):
        def put(key, shape, limit=250.):
            a = arrays[key]
            if (a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all()
                    or np.max(np.abs(a)) > limit):
                raise ValueError("Invalid mandibular calibration " + key)
            return torch.as_tensor(a, device=device)

        self.ids = torch.as_tensor(arrays["ids"], dtype=torch.long, device=device)
        self.probe = torch.as_tensor(arrays["probe"], dtype=torch.long, device=device)
        n = len(self.ids)
        self.anchors = put("anchors", (4, len(self.probe), 3))
        axis = self.anchors[3] - self.anchors[0]
        sep = axis.square().sum()
        if sep < len(self.probe):
            raise ValueError("Missing distinct open and neutral chin shapes")
        self.axis = axis / sep
        self.opening = put("opening", (2, 5), 10.)
        self.residual = put("residual", (2, 5), 10.)
        self.invvar = put("invvar", (), 32.)
        if self.invvar >= 0:
            raise ValueError("Invalid surface radius")
        self.neutral = put("neutral", (n, 3))
        self.space = torch.as_tensor(basis(arrays["neutral"]), device=device)
        self.grad = torch.as_tensor(differential(arrays["neutral"]), device=device)
        self.down = self.space.new_tensor([0., 1., 0.])
        self.eye = torch.eye(3, device=device)
        self.weight = (1.62 * self.space[:, :1]).clamp_max(1.)
        self.coef = put("coef", (n, 13, 3), 8.) if "coef" in arrays else None
        self.strain = None
        if "strain" in arrays:
            axis = put("strain", (len(self.probe), 3), 4.)
            if ((self.anchors - self.anchors[0]) * axis).sum((1, 2)).abs().max() > 1.e-4:
                raise ValueError("Chin strain must preserve all measured anchors")
            self.strain = axis

    @classmethod
    def load(cls, A, path, checkpoint, rest):
        with np.load(path, allow_pickle=False) as archive:
            if (int(archive["version"]) != 1 or str(archive["checkpoint"]) != file_sha256(checkpoint)
                    or str(archive["rest"]) != file_sha256(rest)):
                raise ValueError("Mismatched mandibular calibration")
            _indices(archive["ids"], len(A.x))
            _indices(archive["probe"], len(A.r.V_rest))
            fit = cls(archive, A.x.device)
        if fit.coef is None:
            raise ValueError("Missing mandibular radiance")
        part = A.part[fit.ids]
        if (not ((part == 0) | (part == 1)).all()
                or not torch.allclose(A.x[fit.ids], fit.neutral, atol=1.e-4, rtol=0)
                or (fit.space[:, 0] <= 0).any()):
            raise ValueError("Wrong mandibular material or ordering")
        return fit

    def estimate(self, vertices):
        v = vertices[self.probe]
        t = ((v - self.anchors[0]) * self.axis).sum().clamp(0., 1.)
        local = torch.exp(self.invvar * (self.anchors[1:3] - v).square().sum(2).mean(1))
        return torch.lerp(self.opening[0], self.opening[1], t*t*(3.-2.*t)) + local @ self.residual

    def confidence(self, vertices):
        """Fade a static correction when the rig already carries the measured lift.

        The fitted normal is orthogonal to the calibration poses. Use a linear
        interior with quadratic shoulders so both end stops have zero velocity.
        """
        if self.strain is None:
            return self.anchors.new_ones(())
        effort = ((vertices[self.probe] - self.anchors[0]) * self.strain).sum()
        t = ((effort - .30) / .70).clamp(0., 1.)
        k = .16
        s = (t - .5*k + .5*((k-t).relu().square() - (t+k-1.).relu().square()) / k) / (1.-k)
        return torch.where(t <= 0., torch.ones_like(s), torch.where(t >= 1., torch.zeros_like(s), 1.-s))

    def transport(self, field, z):
        x, cov, o, c = field
        i = self.ids
        moved = x[i] + (self.space @ z)[:, None] * self.down
        grad = self.grad @ z
        # Keep orientation positive even for an extrapolated expression.
        grad = grad / (-grad[:, 1:2] / .65).clamp_min(1.)
        J = self.eye + self.down[:, None] * grad[:, None, :]
        return x.index_copy(0, i, moved), cov.index_copy(0, i, J @ cov[i] @ J.mT), o, c

    def apply(self, field, vertices, W):
        z = self.estimate(vertices)
        weight = self.confidence(vertices) if self.strain is not None else None
        x, cov, o, c = self.transport(field, z if weight is None else z * weight)
        rgb = c[self.ids]
        # Keep the measured lighting coordinates. Evaluating the model at a
        # diminished displacement would spuriously turn on open-jaw lighting.
        phi = radiance_basis(W, z, rgb)
        delta = (phi[:, None, :] @ self.coef).squeeze(1)
        dc = .39 * torch.tanh(1.16 * delta / .39) * self.weight
        corrected = (rgb + dc).clamp(0., 1.5)
        if weight is not None:
            corrected = torch.lerp(rgb, corrected, weight)
        return x, cov, o, c.index_copy(0, self.ids, corrected)

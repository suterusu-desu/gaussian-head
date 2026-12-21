# SPDX-License-Identifier: MIT
"""Independent, optional chin and throat travel in the neutral GNM head frame."""

from __future__ import annotations

import numpy as np
import torch

from .context import file_sha256

CHANNELS = ("chin_down_mm", "chin_back_mm", "neck_down_mm", "neck_back_mm")
LIMITS = ((-4., 5.), (-6., 9.), (-5., 9.), (-6., 11.))


def signature(ctx, checkpoint):
    """These controls displace an already calibrated mandibular surface."""
    return {"version": 1, "checkpoint": file_sha256(checkpoint), "rest": file_sha256(ctx.resolve_rest_field()),
                "mandible": file_sha256(ctx.resolve_calibration("mandible"))}


def _ramp(value):
    t = np.clip(value, 0., 1.)
    return t*t*(3. - 2.*t)


def support(points):
    """C1 cap and throat weights. Leave the mouth, lateral neck and collar base alone."""
    x, y, z = points.T
    side = _ramp((53. - np.abs(x - 4.)) / 34.)
    core = side * _ramp((y - 89.) / 16.) * _ramp((186. - y) / 48.) * _ramp((17. - z) / 45.)
    bend = _ramp((z + 74.) / 29.) * _ramp((y - 99.) / 18.)
    cap = core * (1. - bend) * _ramp((136. - y) / 21.) * _ramp((-z - 26.) / 24.)
    throat = core * bend
    # A raised throat meets the underside of the chin. Distribute its lift
    # farther down the neck to avoid compressing a single row at contact.
    lift = throat * _ramp((y - 105.) / 32.)
    return np.column_stack((cap, throat, lift))


def opening(displacement):
    """Smooth effort at the mandible probes, independent of the driver packet."""
    def shoulder(t):
        k = .17
        x = t.clamp(0., 1.)
        s = (x - .5*k + .5*((k-x).relu().square() - (x+k-1.).relu().square()) / k) / (1.-k)
        return torch.where(x <= 0., torch.zeros_like(s), torch.where(x >= 1., torch.ones_like(s), s))

    _, y, z = displacement.mean(-2).unbind(-1)
    return .58 * shoulder((y - .4) / 17.6) + .42 * shoulder((z - .5) / 15.)


def _validated(values):
    packet = np.asarray(values)
    if (packet.shape != (4,) or packet.dtype.kind not in "fiu" or not np.isfinite(packet).all()
            or any(not low <= value <= high for value, (low, high) in zip(packet, LIMITS))):
        raise ValueError("Expected four finite, in-range sagittal displacements in mm")
    return packet.astype(np.float32, copy=False)


class Sagittal:
    """A pose-dependent push-forward of splat means and covariance only.

    Explicit control values are millimetres. The posterior half of chin
    travel compresses the adjacent throat. An advancing chin releases it.
    Zero commands preserve the original field for every expression.
    """

    def __init__(self, stage, signal):
        a = stage.A
        if signal.shape != (4,) or signal.dtype != a.x.dtype or signal.device != a.x.device:
            raise ValueError("Expected four sagittal slots on the field device")
        self.signal = signal
        self.probe = stage.net.mandible.probe
        self.rest = stage.net.mandible.anchors[0]
        # Both fitted skin and rigid collar material can occupy the same throat.
        candidate = ((a.part == 0) | (a.part == 1)) & (a.x[:, 1] > 89.) & (a.x[:, 1] < 186.)
        ids = torch.where(candidate)[0]
        x = a.x[ids].detach().cpu().numpy().astype(np.float64)
        keep = support(x).max(axis=1) > 0.
        if not keep.any():
            raise ValueError("Missing sagittal support")
        x = x[keep]
        self.ids = ids[torch.as_tensor(keep, device=ids.device)]
        self.weights = a.x.new_tensor(support(x))
        steps = .001 * np.eye(3)
        self.grad = a.x.new_tensor(np.stack([(support(x+d)-support(x-d)) / .002 for d in steps], -1))

    @classmethod
    def load(cls, stage, signal, checkpoint):
        with np.load(stage.ctx.resolve_calibration("sagittal"), allow_pickle=False) as archive:
            for name, value in signature(stage.ctx, checkpoint).items():
                if name not in archive or archive[name].shape != () or archive[name].item() != value:
                    raise ValueError("Mismatched sagittal calibration")
        return cls(stage, signal)

    @staticmethod
    def controls(q):
        if not any(k in q for k in CHANNELS):
            return None
        return _validated([q.get(k, 0.) for k in CHANNELS])

    @staticmethod
    def write(destination, values):
        # Legacy and sensor packets must clear the previous explicit drive.
        destination[:] = 0. if values is None else _validated(values)

    def apply(self, field, vertices):
        x, cov, opacity, color = field
        y, z, neck_y, neck_z = self.signal.unbind()
        u = opening(vertices[self.probe] - self.rest)
        t = (z / .85).clamp(0., 1.)
        contact = t*t*(3. - 2.*t)
        h = (-neck_y / .8).clamp(0., 1.)
        lift = neck_y * h*h*(3. - 2.*h)
        zero = torch.zeros_like(z)
        d = torch.stack((zero, y, z, zero, neck_y - lift + .35*u*y, neck_z + .75*contact*z,
                         zero, lift, zero)).view(3, 3)
        i = self.ids
        pos = x.index_copy(0, i, x[i] + self.weights @ d)
        # (I + G) C (I + G)^T in residual form preserves C bitwise at zero drive.
        grad = d.t() @ self.grad
        c = cov[i]
        left = c + grad @ c
        return pos, cov.index_copy(0, i, left + left @ grad.mT), opacity, color

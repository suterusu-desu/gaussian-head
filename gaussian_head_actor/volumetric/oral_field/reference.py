# SPDX-License-Identifier: MIT
"""Estimate a local dental origin from the registered rest dentition."""

from types import SimpleNamespace

import numpy as np


def anterior(vertices, indices):
    cloud = vertices[indices]
    if len(cloud) < 40 or not np.isfinite(cloud).all():
        raise ValueError("Missing anterior enamel topology")
    front = cloud[cloud[:, 2] < cloud[:, 2].min() + 4.0]
    if len(front) < 22:
        raise ValueError("Insufficient anterior enamel support")
    return np.percentile(front, [2.0, 50.0, 98.0], axis=0)


def measure_origin(vertices, teeth, arch):
    teeth = np.asarray(teeth, bool)
    mask = np.zeros(len(vertices), bool)
    mask[arch] = True
    hi = anterior(vertices, teeth & ~mask)
    lo = anterior(vertices, teeth & mask)
    # The proxy is a stable point above the lower incisal margin. Its location is
    # defined in fractions of crown span, at the centre of the anterior arch.
    height = hi[2, 1] - hi[0, 1]
    length = lo[2, 2] - lo[0, 2]
    if (
        not 4.5 < height < 14.0
        or not 2.0 < length < 7.0
        or abs(lo[1, 0] - hi[1, 0]) > 5.0
        or abs(lo[0, 1] - hi[2, 1]) > 6.0
    ):
        raise ValueError("Dental anatomy outside the calibrated range")
    centre = np.array([0.5 * (hi[1, 0] + lo[1, 0]), lo[0, 1] - 0.30 * height, lo[0, 2] + 0.20 * length], "f")
    return centre


def estimate(net):
    return measure_origin(net.A.r.V_rest_np, net.A.r.G["teeth"], net.arch.detach().cpu().numpy())


class Pressure:
    """Evaluate the existing crown guard in its own centred metric domain."""

    def __init__(self, n, origin=None):
        from gaussian_head_actor.raw.lower_contact import Crown

        if origin is None:
            self.shift = None
            self.guard = Crown(n)
            return
        # Crown's lookup volume spans x about +5 and y=55..87. Translating a subject
        # and its complete rigid frame into this volume does not affect displacements.
        nominal = n.inc0.new_tensor([5.0, 72.0, -89.0])
        shift = nominal - origin
        r = n.A.r
        translated = SimpleNamespace(
            F_np=r.F_np,
            G=r.G,
            tri_part_np=r.tri_part_np,
            V_rest_np=r.V_rest_np + shift.detach().cpu().numpy(),
            V_rest=r.V_rest + shift,
        )
        proxy = SimpleNamespace(
            A=SimpleNamespace(r=translated),
            arch=n.arch,
            localfit=n.localfit,
            maxilla=n.maxilla,
            arch_c=n.arch_c + shift,
        )
        self.shift = shift
        self.guard = Crown(proxy)

    def violation(self, v):
        return self.guard.violation(v if self.shift is None else v + self.shift)

# SPDX-License-Identifier: MIT
"""Finite-camera continuation of the apparent pupil beyond measured limbus softness."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ...optics import bundle, chamber_basis, chamber_chart
from .emitter import smooth
from .geometry import dot, mul


class ChiefRay:
    def __init__(self, lens):
        # Reuse the calibrated Lens radius and anterior-chamber depth. The
        # geometry path already refracted the field's centers and covariance.
        k = lens.curvature.detach().tanh()
        self.radius = lens.R + 0.62 * k[:, :1]
        self.depth = 2.53 + 0.48 * k[:, 1:2]
        self.eyes = torch.arange(2, device=lens.R.device)
        self.I = lens.id

    def __call__(self, v, W, eye, chart, settings, softness):
        center, B = chamber_basis(v)
        camera = -W[:3, :3].T @ W[:3, 3]
        normal = B[:, :, 2]
        basis = B[:, :, :2]
        view = F.normalize(camera - center, dim=1)
        beta = dot(normal, view).clamp(0.0, 1.0)
        index = 1.336
        # The apparent pupil is compressed by cos(incidence), but the
        # internal ray by cos(transmission). Correct only their ratio.
        transmitted = (1.0 - (1.0 - beta.square()) / (index**2)).sqrt()
        width = beta / transmitted
        # Resolve the finite-camera chief ray on the existing calibrated
        # cornea, once per eye. Apply no second skinning or depth update.
        R = self.radius
        C = center + (settings[:, 4:5] - R) * normal
        material = normal * (R - self.depth) + mul(basis, settings[:, :2])
        ray = camera - C
        virtual = bundle(
            material,
            F.normalize(ray, dim=1),
            ray.norm(dim=1, keepdim=True),
            R,
            index,
            self.I,
            depth=0.0,
            iterations=2,
        )[0]
        axial = chamber_chart(v, C + virtual, self.eyes, W, R, settings)[:, 2:4]
        # A nasal turn tucks the apparent pupil under the inner lid. Weight
        # decentration by the sightline toward the fellow eye in head space.
        # On the temporal side the aperture already clips the pupil.
        tangent = F.normalize(mul(basis.transpose(1, 2), view), dim=1)
        medial = F.normalize(mul(basis.transpose(1, 2), center.flip(0) - center), dim=1)
        nasal = smooth(-dot(tangent, medial))
        shift = axial * nasal[:, None]
        uv = chart[:, 2:4]
        off = uv - shift[eye]
        q = tangent[eye]
        # Snell foreshortening applies only along the plane of incidence.
        local = off + q * (dot(q, off) * (width[eye] - 1.0))[:, None]
        # Continue only when the projection mismatch exceeds the observed
        # transition thickness. Keep the axial and measured response unchanged.
        evidence = smooth((1.0 - width) / softness - 1.0)
        value = torch.lerp(uv, local, evidence[eye, None])
        replacement = torch.cat(
            (chart[:, :2], value, chart[:, 4:5], value.norm(dim=1, keepdim=True), chart[:, 6:]), 1
        )
        return replacement, evidence

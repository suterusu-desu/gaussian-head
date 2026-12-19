"""MIT. Volumetric periocular lighting with finite, anatomy-measured angular support."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .archive import arrays
from .angular import AngularField
from .entrance import (
    EntranceCalibration,
    axis,
    beam_geometry,
    protect,
    radius_on_ray,
    smooth,
)


def incidence(origin, v):
    center = v[:, 18:20].mean((0, 1))
    view = F.normalize(origin - center, dim=0)
    return torch.stack([torch.ones_like(view[0]), view[0], 1.0 + view[2], view[1]])


def region(v, anchors, radius):
    """Smoothly retain the native actor outside measured joint gaze and aperture support."""
    c, n = axis(v)
    ref, a = axis(anchors)
    q = (a - n).square().sum(2)
    rim = (v[None, :, :18] - c[None, :, None]) - (anchors[:, :, :18] - ref[:, :, None])
    distance = rim.square().sum(3).mean(2) / radius.square()
    r = q / 0.315**2 + distance / 0.22**2
    k = (1.0 - r).clamp_min(0.0).pow(3)
    return k / k.sum(0, keepdim=True).clamp_min(1.0)


def emission(geo, env, changes, support):
    """Recover low-order incident field in the actor's own warped angular coordinates."""
    v = F.normalize(-geo[:, :3], dim=1)
    basis = torch.stack([torch.ones_like(v[:, 0]), v[:, 0], 1.0 + v[:, 2], v[:, 1]], 1)
    delta = torch.einsum("bsjhw,sj,bs->shw", changes, basis, support)
    luminance = env.mean(1)
    hue = (env + 0.06) / (luminance[:, None] + 0.06)
    # Limit positive changes to the existing measured emitter.
    boundary = smooth((luminance - 0.008) / 0.125)
    factor = torch.where(delta > 0.0, boundary, 0.83)
    offset = delta.clamp(min=-luminance, max=(1.04 - luminance).clamp_min(0.0))
    corrected = (env + hue * (offset * factor)[:, None]).clamp_min(0.0)
    return torch.where((support.sum(0) > 0.0)[:, None, None, None], corrected, env)


def capacity(c, change):
    """Smoothly approach the available radiance without clipping channels independently."""
    limit = torch.where(change > 0.0, 1.08 - c, c).clamp(0.012, 0.83)
    fraction = change.abs() / limit
    bound = fraction.clamp_max(0.65) + 0.35 * torch.tanh((fraction - 0.65).clamp_min(0.0) / 0.35)
    return (c + change.sign() * limit * bound).clamp_min(0.0)


class Contact(EntranceCalibration):
    extra_keys = frozenset({"emission"})

    def __init__(self, net, path):
        extended = {"angular_rows", "angular_coeff"}
        with arrays(path) as data:
            if extended.intersection(data.files):
                self.extra_keys = self.extra_keys.union(extended)
        super().__init__(net, path)
        with arrays(path) as data:
            values = data["emission"]
            if (
                values.ndim != 5
                or values.shape[:3] != (len(self.poses), 2, 4)
                or values.shape[-1] != values.shape[-2]
                or not 8 <= values.shape[-1] <= 256
                or values.dtype != np.float32
                or not np.isfinite(values).all()
                or np.max(np.abs(values)) > 8.0
            ):
                raise ValueError("Invalid emitter calibration")
            self.emitter = net.A.x.new_tensor(values)
            self.angular = AngularField(data, self) if "angular_rows" in data.files else None

    def evaluate(self, q, original, v, W, geo, env):
        """Evaluate the same bounded field for fitting and live playback."""
        fit = region(v, self.poses, self.radius)
        cam = -W[:3, :3].T @ W[:3, 3]
        active = fit.sum(0)
        gm = beam_geometry(
            geo, env, self.chart, self.hemisphere, active, self.rotate, self.power, self.reference
        )
        if env.shape[-2:] != self.emitter.shape[-2:]:
            raise ValueError("Incident chart resolution changed")
        lighting = emission(geo, env, self.emitter, fit)
        rho, cos, depth = radius_on_ray(q, v, cam, self.side, self.vertical, self.chart, self.shape)
        mix = fit / active[None, :].clamp_min(1e-8)
        table = torch.einsum("ba,brcd->arcd", mix, self.profiles)
        c, _ = protect(original, rho, cos, depth, self.globe, self.side, table, active)
        f = incidence(cam, v)
        dc = torch.einsum("bnjc,j->bnc", self.coeff, f)
        delta = (dc * fit[:, self.side, None]).sum(0)
        core = smooth((1.06 - rho) / 0.52) * smooth((cos + 0.12) / 0.35)
        permit = 1.0 - core * torch.where(self.globe, 0.84, 0.20)
        g = ((c.mean(1) + 0.028) / 0.139).clamp(0.28, 1.0)
        gain = permit * torch.where(self.globe, g, 1.0)
        height = (q[:, 1] - self.centers[self.side, 1]).abs() / self.radius[self.side]
        envelope = smooth((2.62 - height) / 0.31)
        corrected = capacity(c, delta * gain[:, None])
        adjusted = torch.lerp(original, corrected, envelope[:, None])
        result = torch.where((active[self.side] > 0.0)[:, None], adjusted, original)
        if self.angular is not None:
            result = self.angular(result, cam, v, fit, table, rho, cos, depth)
        return result, gm, lighting

    def __call__(self, field, V, W):
        x, cov, opacity, color = field
        geo, env, weight = self.reflection.packet
        result, gm, lighting = self.evaluate(x[self.ids], color[self.ids], V[self.vtx], W, geo, env)
        self.reflection.packet = (gm, lighting, weight)
        return x, cov, opacity, color.index_copy(0, self.ids, result)

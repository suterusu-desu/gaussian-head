"""MIT. Learn the angular dimensions of the entrance pupil and incident beam from raw photographs.

This pass only resolves radiance on the actor's existing ocular carriers and
the existing incident normal map. It neither inserts a new iris nor draws
anything on the rendered frame. Its support is in eye-local physical coordinates.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .archive import arrays


def smooth(t):
    f = t.clamp(0.0, 1.0)
    return f * f * (3.0 - 2.0 * f)


def axis(v):
    c = v[..., 18:20, :].mean(-2)
    return c, F.normalize(v[..., 20, :] - c, dim=-1)


def features(geo, hemisphere):
    v = F.normalize(-geo[:, :3], dim=1)
    axis = geo[:, 3:6]
    incidence = (geo[:, 6:9] * v).sum(1)
    cosine = (axis * v).sum(1)
    x, _, z = v.unbind(1)
    s = hemisphere
    b = 1.0 - incidence
    return torch.stack(
        [
            torch.ones_like(s),
            0.47 * s,
            x,
            1.0 + z,
            1.0 - cosine,
            b,
            0.40 * x * s,
            0.72 * axis[:, 0],
            0.72 * axis[:, 1],
            x * axis[:, 0],
            0.54 * b * s,
        ],
        1,
    )


def first_moment(geo, env):
    q = geo[:, 9:15].reshape(-1, 2, 3)
    J = torch.cross(q[:, 0], q[:, 1], dim=1)
    v = F.normalize(-geo[:, :3], dim=1)
    mag = geo[:, 18] * ((J * v).sum(1).abs() / J.square().sum(1).clamp_min(1e-5)).sqrt()
    values = env.mean(1)
    mean = smooth((values / values.amax((1, 2), keepdim=True).clamp_min(1e-5) - 0.34) / 0.28)
    base = (mean.sum((1, 2)) / torch.pi).clamp_min(1e-5).sqrt() * 7.3 / (values.shape[1] - 1)
    return mag * base


def beam_geometry(geo, env, chart, hemisphere, motion, rotate, power, reference):
    """Parallel-transport the two incident tangents toward the measured specular pole."""
    v = F.normalize(-geo[:, :3], dim=1)
    H = geo[:, 6:9]
    pole = geo[:, 3:6]
    x = features(geo, hemisphere)
    dual = geo[:, 9:15].reshape(-1, 2, 3)
    n = F.normalize(torch.cross(dual[:, 0], dual[:, 1], dim=1), dim=1)
    n = n * torch.sign((n * H).sum(1, keepdim=True))
    goal = F.normalize(0.72 * H + 0.28 * n + x @ rotate, dim=1)
    delta = goal - n
    amount = 0.33 * torch.rsqrt(0.33**2 + delta.square().sum(1))
    after = F.normalize(n + delta * (amount * motion)[:, None], dim=1)
    k = torch.cross(n, after, dim=1)[:, None, :].expand_as(dual)
    b = torch.cross(k, dual, dim=2)
    moved = dual + b + torch.cross(k, b, dim=2) / (1.0 + (n * after).sum(1))[:, None, None]
    moment = torch.cat((geo[:, :9], moved.flatten(1), geo[:, 15:]), 1)
    q = x @ power + reference
    radius = q[:, 0].clamp(0.165, 0.34)
    sigma = first_moment(moment, env)
    shape = (0.25**2 + (1.0 - 0.25**2) * (v * pole).sum(1).square()).sqrt()
    max_rad = (chart[:, 2:4].prod(1) * shape).sqrt() * radius
    scale = 1.0 + motion * ((sigma / max_rad.clamp_min(1.0e-4)).clamp(1.0, 2.4) - 1.0)
    result = torch.cat((geo[:, :9], moved.flatten(1) * scale[:, None], geo[:, 15:]), 1)
    return torch.where(motion[:, None] > 0.0, result, geo)


def radius_on_ray(x, v, cam, side, vertical, chart, params):
    """Entrance ellipse with a fitted depth offset and finite thickness at grazing incidence.

    The expression stays continuous on the optical axis where the screen projection of
    the pupil normal vanishes. It only uses the carrier direction in the local frame.
    """
    c, n = axis(v)
    ex = F.normalize(torch.cross(n, vertical.expand_as(n), dim=1), dim=1)
    ey = torch.cross(ex, n, dim=1)
    origin = c + chart[:, :1] * ex + chart[:, 1:2] * ey + chart[:, 4:5] * n
    ray = cam - origin
    distance = ray.norm(dim=1)
    view = F.normalize(ray, dim=1)
    rel = x - origin[side]
    along = (view[side] * rel).sum(1)
    transverse = rel - along[:, None] * view[side]
    scale = distance[side] / (distance[side] - along).clamp_min(0.01)
    radius = chart[:, 2:4].prod(1).sqrt()
    t = transverse * (scale / radius[side])[:, None]
    cos = (n * view).sum(1).clamp(-1.0, 1.0)
    h = 1.0 - cos.square()
    k, d, r = params.unbind()
    width2 = 1.0 - (1.0 - k.square()) * h
    a = (t * n[side]).sum(1)
    q = (
        t.square().sum(1)
        + ((1.0 - k.square()) * a.square() - 2.0 * d * a + d.square() * h[side]) / width2[side]
    )
    depth = ((x - c[side]) * n[side]).sum(1) / radius[side]
    return q.clamp_min(1e-10).sqrt() / r, cos[side], depth


def pigment(rho, table, side):
    pos = ((rho - 0.11) / 0.22).clamp(0.0, 4.0)
    i = pos.long()
    shade = torch.lerp(table[side, i], table[side, (i + 1).clamp_max(4)], smooth(pos - i)[:, None, None])
    return shade[:, 0], shade[:, 1]


def protect(c, rho, cosine, depth, is_globe, side, table, active):
    center, bound = pigment(rho, table, side)
    inside = smooth((1.13 - rho) / 0.37) * smooth((cosine + 0.12) / 0.35)
    energy = c.mean(1)
    excess = energy - bound.mean(1)
    body = center + 0.014 * torch.tanh((c - center) / 0.028)
    trust = (
        inside * is_globe * smooth((excess - 0.012) / 0.066) * smooth((depth - 0.60) / 0.70) * active[side]
    )
    corrected = torch.lerp(c, body, trust[:, None])
    guard = inside * torch.where(
        is_globe, torch.ones_like(inside), 0.28 + 0.72 * smooth((0.43 - energy) / 0.25)
    )
    return corrected, 1.0 - guard


class EntranceCalibration:
    """Apply after the restored actor's ocular support operator and before angular integration."""

    extra_keys = frozenset()

    def __init__(self, net, path):
        full = torch.cat([net.A.globe, net.planes.ids])
        sides = torch.cat([net.reflection.ids, net.planes.side]).long()
        with arrays(path) as a:
            keys = {"poses", "coeff", "profiles", "ids", "side", "rotate", "power", "reference", "shape"}
            if set(a.files) != keys | self.extra_keys:
                raise ValueError("Unexpected entrance calibration")
            if not np.array_equal(a["ids"], full.cpu().numpy()) or not np.array_equal(
                a["side"], sides.cpu().numpy()
            ):
                raise ValueError("Mismatched ocular carrier layout")
            n = len(a["poses"])
            shape = {
                "poses": (n, 2, 21, 3),
                "coeff": (n, len(full), 4, 3),
                "profiles": (n, 5, 2, 3),
                "rotate": (11, 3),
                "power": (11, 2),
                "reference": (2,),
                "shape": (3,),
            }
            if not 1 <= n <= 32:
                raise ValueError("Invalid number of poses")
            data = {k: a[k] for k in shape}
            if any(
                x.shape != shape[k] or x.dtype != np.float32 or not np.isfinite(x).all()
                for k, x in data.items()
            ):
                raise ValueError("Invalid entrance calibration")
            if np.max(abs(data["poses"] - net.lid_field.rest.cpu().numpy())) > 30.0:
                raise ValueError("Incompatible eye rig")
            if np.max(abs(data["coeff"])) > 10.0 or any(
                np.max(abs(data[k])) > 2.0 for k in ("rotate", "power", "reference")
            ):
                raise ValueError("Invalid calibration magnitude")
            if (
                (data["profiles"] < 0.0).any()
                or (data["profiles"] > 0.7).any()
                or (data["profiles"][:, :, 1] < data["profiles"][:, :, 0]).any()
            ):
                raise ValueError("Invalid measured pigment envelope")
            k, d, r = data["shape"]
            if not 0.035 <= k <= 0.62 or abs(d) > 0.26 or not 0.82 <= r <= 1.20:
                raise ValueError("Invalid entrance ellipse")
        T = net.A.x.new_tensor
        self.vtx = net.lid_field.vertices
        self.rest = net.lid_field.rest
        self.reflection = net.reflection
        self.chart = self.reflection.stroma.chart
        self.vertical = T([0.0, 1.0, 0.0])
        self.hemisphere = T([-1.0, 1.0])
        self.radius = self.chart[:, 2:4].prod(1).sqrt()
        self.centers = self.rest[:, 18:20].mean(1)
        self.ids = full
        self.side = sides
        self.globe = torch.arange(len(full), device=full.device) < len(net.A.globe)
        for k, value in data.items():
            setattr(self, k, T(value))

"""MIT. Posed lid support and source-calibrated ocular radiance.

Each carrier remains attached to its original anatomical field. Tarsal depth
bounds condition unsupported tails, a learned angular interval restricts excess
diffuse pupil light and measured outlines bound corneal magnification outside
the calibrated angular distribution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .archive import arrays


def _smooth(x):
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normal_cdf(x):
    return 0.5 * torch.erfc(-0.7071067811865476 * x)


def local_frame(x, cov, v, side, top, lock):
    """Local least-squares tarsal chart, evaluated at each carrier center in 3D."""
    points = v[:, :18].reshape(2, 2, 9, 3)[side, (~top).long()]
    dx = points[:, :, 0] - x[:, :1]
    weights = torch.softmax(-0.5 * (dx / 1.72).square(), dim=1)
    mean = (weights * dx).sum(1)
    yz = points[:, :, 1:]
    anchor = (weights[:, :, None] * yz).sum(1)
    diff = dx - mean[:, None]
    q = weights * diff
    fit = (q[:, :, None] * (yz - anchor[:, None])).sum(1) / ((q * diff).sum(1) + 0.04)[:, None]
    y, z = (anchor - mean[:, None] * fit).unbind(1)
    slope = fit[:, 0]
    ny = (2.0 * top.float() - 1.0) * torch.rsqrt(1.0 + slope.square())
    normal = torch.stack([-ny * slope, ny, torch.zeros_like(ny)], 1)
    edge = torch.minimum(x[:, 0] - points[:, :, 0].amin(1), points[:, :, 0].amax(1) - x[:, 0])
    gap = (v[:, 11:16, 1].mean(1) - v[:, 2:7, 1].mean(1))[side]
    front = z - x[:, 2]
    dist = (x[:, 1] - y) * ny
    along = (cov @ normal[:, :, None]).squeeze(2)
    sigma = ((along * normal).sum(1).clamp_min(0.0) + 0.19**2).sqrt()
    spatial = _smooth((front + 2.0) / 1.35) * _smooth((7.7 - front) / 2.7)
    guard = _smooth((gap - 5.35) / 2.5) * _smooth((edge - 0.5) / 2.3) * lock * spatial
    return dist, sigma, along, guard, gap


def tail_mass(dist, sigma, alpha, limits):
    return _normal_cdf((dist[:, None] - limits) / sigma[:, None]) * alpha[:, None]


def condition(x, cov, opacity, frame, limits, raw, supported, confidence):
    dist, sigma, along, guard, _ = frame
    mass = tail_mass(dist, sigma, opacity, limits)
    confidence = confidence * _smooth((dist - 0.73) / 1.22)
    cutoff = torch.lerp(torch.maximum(mass, raw), supported, confidence[:, None])
    # The most violated half-space gives a single retained Gaussian mass.
    excess = (mass - cutoff - 0.009 - 0.025 * cutoff).amax(1)
    fraction = (excess / opacity.clamp_min(1e-4)).clamp(0.0, 0.99999)
    fraction = fraction * _smooth(fraction / 0.17)
    quantile = -torch.special.ndtri(fraction.clamp(1e-7, 0.99999))
    inverse_mills = 0.3989422804014327 * torch.exp(-0.5 * quantile.square()) / (1.0 - fraction)
    u = along / sigma[:, None]
    shrink = (inverse_mills * (quantile + inverse_mills)).clamp(0.0, 0.96)
    guard = guard * (fraction > 0.0)
    delta = (guard * inverse_mills)[:, None] * u
    correction = (guard * shrink)[:, None, None] * u[:, :, None] * u[:, None, :]
    return x - delta, cov - correction, opacity * (1.0 - guard * fraction)


class Support:
    """Attach after all learned tarsal deformation, including strands."""

    def __init__(self, net, path):
        layer = net.planes
        with arrays(path) as data:
            if not np.array_equal(data["ids"], layer.ids.cpu().numpy()):
                raise ValueError("Incompatible tarsal carrier order")
            n = len(layer.ids)
            limits, raw, photo, prob = (data[k] for k in ("limits", "raw", "supported", "confidence"))
            if limits.shape != (6,) or raw.shape != (n, 6) or photo.shape != (n, 6) or prob.shape != (n,):
                raise ValueError("Invalid tarsal support shape")
            if any(not np.isfinite(x).all() for x in (limits, raw, photo, prob)):
                raise ValueError("Non-finite tarsal support")
            if (np.diff(limits) <= 0).any() or limits[0] <= 0 or limits[-1] > 8:
                raise ValueError("Invalid tarsal support planes")
            if ((raw < 0) | (raw > 1) | (photo < 0) | (photo > raw + 1e-5)).any():
                raise ValueError("Invalid tarsal mass")
            if ((prob < 0) | (prob > 1)).any():
                raise ValueError("Invalid support confidence")
            select = np.flatnonzero(prob > 0)
            T = net.A.x.new_tensor
            self.limits, self.raw = T(limits), T(raw[select])
            self.supported, self.confidence = T(photo[select]), T(prob[select])
        idx = torch.as_tensor(select, device=layer.ids.device)
        self.ids = layer.ids[idx]
        self.side = layer.side[idx]
        self.top = layer.top[idx]
        self.lock = layer.env[idx]
        self.vtx = layer.vtx
        self.rest_color = net.A.c[self.ids].mean(1)

    def __call__(self, field, V, W=None):
        x, cov, opacity, _ = field
        j = self.ids
        frame = local_frame(x[j], cov[j], V[self.vtx], self.side, self.top, self.lock)
        # Restrict truncation to carriers with a large material excursion.
        # A geometrically unsupported tail alone is insufficient evidence.
        drift = (self.rest_color - field[3][j].mean(1)).abs()
        trust = self.confidence * _smooth((drift - 0.35) / 0.19)
        values = condition(x[j], cov[j], opacity[j], frame, self.limits, self.raw, self.supported, trust)
        return tuple(a.index_copy(0, j, b) for a, b in zip(field[:3], values, strict=True)) + field[3:]


def pupil_network():
    return nn.Sequential(
        nn.Linear(17, 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Linear(32, 5),
    )


def basis(xy, n, view, side):
    r = xy.norm(dim=1)
    x, y = xy.unbind(1)
    s = 2.0 * side - 1.0
    g = n[:, :2]
    v = view[:, :2]
    a = g - v
    return torch.stack(
        [
            x * s,
            y,
            r,
            x * y * s,
            x * x,
            y * y,
            torch.exp(-6.0 * r * r),
            torch.tanh((r - 0.44) * 8.0),
            a[:, 0] * s * 2.0,
            a[:, 1] * 3.0,
            g[:, 0] * s * 1.8,
            g[:, 1] * 3.0,
            v[:, 0] * s * 2.0,
            v[:, 1] * 3.0,
            x * a[:, 0] * 3.0,
            y * a[:, 1] * 4.0,
            s * 0.5,
        ],
        1,
    ).clamp(-3.0, 3.0)


def intervals(z):
    # Conditional median, negative and positive 90th-percentile residuals.
    return (
        0.4 * (z[:, :3] - 1.0).sigmoid(),
        0.19 * (z[:, 3:4] - 1.8).sigmoid(),
        0.25 * (z[:, 4:5] - 1.4).sigmoid(),
    )


def cap_reflection(geo, env, anchors, scale, side):
    """Recover projected spot area from the angular chart's dual Jacobian and measured lobes."""
    axes = geo[:, 9:15].reshape(-1, 2, 3)
    J = torch.cross(axes[:, 0], axes[:, 1], dim=1)
    view = F.normalize(-geo[:, :3], dim=1)
    mag = geo[:, 18] * (torch.abs((J * view).sum(1)) / J.square().sum(1).clamp_min(1e-5)).sqrt()
    value = env.mean(1)
    # Use a differentiable support estimate, avoiding a pixel-count discontinuity.
    peak = value.amax((1, 2)).clamp_min(1.0e-5)
    fraction = _smooth((value / peak[:, None, None] - 0.34) / 0.28)
    base = 2.0 * (fraction.sum((1, 2)) / torch.pi).clamp_min(0.0001).sqrt() * (7.3 / (value.shape[1] - 1))
    query = torch.cat([geo[:, 3:5], view[:, :2]], 1) / scale
    distance = (query[:, None] - anchors[None, :, :4]).square().sum(2)
    distance = distance + 50.0 * (side[:, None] - anchors[None, :, 6]).abs()
    weights = (anchors[None, :, 5] - 0.5 * distance / 0.41**2).softmax(1)
    mu = weights @ anchors[:, 4]
    scatter = (weights * (anchors[None, :, 4] - mu[:, None]).square()).sum(1).clamp_min(1.0e-6).sqrt()
    # Unseen poses must not enlarge a point source beyond both the native incident
    # page and the photographed population. Decay the restriction inside calibrated support.
    permitted = torch.maximum(base, mu + 0.50 * scatter)
    support = _smooth((distance.amin(1).sqrt() - 0.45) / 0.70)
    ratio = (mag * base / permitted.clamp_min(0.5) - 1.0).clamp(0.0, 0.32)
    growth = 1.0 + ratio * support
    return torch.cat([geo[:, :9], geo[:, 9:15] * growth[:, None], geo[:, 15:]], 1), torch.stack(
        [mag * base, mag * base / growth, mu, scatter], 1
    )


ANGULAR_SCALES = (0.21, 0.18, 0.33, 0.25)


class Ocular:
    """Resolve measured optical support in a live response field.

    Construct once per restored actor after attaching the stock reflection and
    palpebral layers. Call after the strand pass and before consuming the packet.
    Neither a calibration frame nor an image is an input to this operator.
    """

    def __init__(self, net, tarsal, corneal=None):
        if corneal is None:
            root = Path(tarsal)
            tarsal, corneal = root / "tarsal.npz", root / "corneal.npz"
        self.support = Support(net, tarsal)
        m = self.reflection = net.reflection
        self.globe = net.A.globe
        self.vertices = net.lid_field.vertices
        self.rest = net.lid_field.rest
        self.chart = m.stroma.chart
        self.side = m.ids
        self.vertical = net.A.x.new_tensor([0.0, 1.0, 0.0])
        self.scales = net.A.x.new_tensor(ANGULAR_SCALES)
        self.eyes = net.A.x.new_tensor([0.0, 1.0])
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.predictor = pupil_network()
        with arrays(corneal) as d:
            keys = self.predictor.state_dict()
            if set(d.files) != set(keys) | {"anchors", "range"}:
                raise ValueError("Unexpected pupil calibration")
            if any(d[k].dtype != np.float32 or not np.isfinite(d[k]).all() for k in d.files):
                raise ValueError("Expected finite float32 pupil calibration")
            if any(d[k].shape != tuple(v.shape) or np.abs(d[k]).max() > 100.0 for k, v in keys.items()):
                raise ValueError("Invalid pupil network")
            a = d["anchors"]
            if a.ndim != 2 or a.shape[1] != 7 or not 12 <= len(a) <= 16384:
                raise ValueError("Invalid reflection coverage")
            if set(a[:, 6]) != {0.0, 1.0} or np.any((a[:, 4] <= 0.75) | (a[:, 4] >= 6.0)):
                raise ValueError("Invalid reflection bounds")
            if np.max(np.abs(a[:, :4])) > 10.0 or np.max(np.abs(a[:, 5])) > 16.0:
                raise ValueError("Invalid reflection chart")
            scale = d["range"]
            if scale.shape != (2, 1) or np.any((scale < 1.0) | (scale > 3.0)):
                raise ValueError("Invalid eye signal range")
            self.predictor.load_state_dict({k: torch.from_numpy(d[k]) for k in keys})
            self.anchors = net.A.x.new_tensor(a)
            self.range = net.A.x.new_tensor(scale)
        self.predictor.to(net.A.x).eval().requires_grad_(False)

        center = self.rest[:, 18:20].mean(1)
        normal = F.normalize(self.rest[:, 20] - center, dim=1)
        direction = net.A.x[self.globe] - center[self.side]
        depth = (direction * normal[self.side]).sum(1)
        radius = (direction - depth[:, None] * normal[self.side]).norm(dim=1)
        self.active = torch.where((depth > 3.0) & (radius < 9.5))[0]

    def resolve(self, x, c, v, W, geo, env, weights, active):
        j = self.active
        s = self.side[j]
        center = v[:, 18:20].mean(1)
        normal = F.normalize(v[:, 20] - center, dim=1)
        t = F.normalize(torch.cross(normal, self.vertical.expand_as(normal), dim=1), dim=1)
        frame = torch.stack([t, torch.cross(t, normal, dim=1), normal], 2)
        origin = -W[:3, :3].T @ W[:3, 3]
        view = F.normalize(origin - center, dim=1)
        rel = ((x[self.globe[j]] - center[s])[:, None, :] @ frame[s])[:, 0]
        cam = ((origin - center)[:, None, :] @ frame)[:, 0]
        ray = cam[s] - rel
        b = ray[:, 2:3]
        rig = self.chart[s]
        fraction = (rig[:, 4:5] - rel[:, 2:3]) * b / (b.square() + 0.0001)
        uv = (rel[:, :2] + ray[:, :2] * fraction - rig[:, :2]) / rig[:, 2:4]
        r = uv.norm(dim=1, keepdim=True)
        median, _, upper = intervals(self.predictor(basis(uv, normal[s], view[s], s)))
        original = c[self.globe[j]]
        delta = original - median * self.range[s]
        high = delta.mean(1, keepdim=True)
        # Leave ordinary pigment and native high-frequency stroma undisturbed.
        amount = _smooth((high - 1.10 * upper * self.range[s] - 0.065) / 0.060)
        amount *= _smooth((0.78 - r) / 0.29) * _smooth((rel[:, 2:3] - 5.0) / 3.0)
        amount *= _smooth((((normal * view).sum(1)[s, None]) - 0.22) / 0.32)
        amount *= active[s, None]
        target = median * self.range[s] + 0.009 * torch.tanh(delta / 0.016)
        corrected = torch.lerp(original, target, amount)
        c = c.index_copy(0, self.globe[j], corrected)

        # Split excess radiance back into the actor's existing reflection.
        # The field and measured gain determine its color and angular spread.
        peak = (env * geo[:, 15:18, None, None]).mean(1).amax((1, 2))
        spill = (original - corrected).mean(1) / peak[s].clamp_min(0.35)
        adjusted = weights[j] + self.reflection.incident.eye[j] * (1.6 * spill[:, None])
        return c, weights.index_copy(0, j, adjusted)

    def __call__(self, field, V, W):
        x, cov, opacity, c = self.support(field, V)
        geo, env, weights = self.reflection.packet
        v = V[self.vertices]
        excursion = (v[:, 20] - self.rest[:, 20]).norm(dim=1)
        active = _smooth((excursion - 0.25) / 1.25)
        restricted, self.width = cap_reflection(geo, env, self.anchors, self.scales, self.eyes)
        geo = torch.lerp(geo, restricted, active[:, None])
        c, weights = self.resolve(x, c, v, W, geo, env, weights, active)
        self.reflection.packet = (geo, env, weights)
        return x, cov, opacity, c

# SPDX-License-Identifier: MIT
"""Camera-conditioned transport of a captured source in the live corneal tangent frame."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from ...optics import smooth as sky_smooth


def smooth(x: torch.Tensor) -> torch.Tensor:
    t = x.clamp(0.0, 1.0)
    return t.pow(3) * (10.0 + t * (-15.0 + 6.0 * t))


def _unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def anchor(window, rest: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Evaluate the actor's neutral optical chart from this camera."""
    camera, axis, center, ray, t, b, correction = window.frame(rest, W)
    tangents = torch.stack((t, b), dim=1)
    matrix = window.identity2 + correction[:, 2:6].reshape(2, 2, 2)
    dual = (matrix @ tangents) * window.R[:, :, None]
    gain = (1.0 + correction[:, 6:7]) * (1.0 + correction[:, 7:10])
    chart = torch.cat((center - camera, axis, ray, dual.flatten(1), gain, window.R, window.cap), dim=1)
    return window.prism(window, chart, None, None)[0]


def _transport(chart: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    view = _unit(-chart[..., :3])
    origin = _unit(-source[..., :3])
    ray = source[..., 6:9]
    # Reflect the rest sightline into the emitter, then reconstruct the half-vector
    # from the moving cornea. The source is in head space at this camera.
    emitter = 2.0 * (origin * ray).sum(-1, keepdim=True) * ray - origin
    target = _unit(view + emitter)
    # Carry the full calibrated dual basis, including Prism's off-center shifts.
    tangent = source[..., 9:15].unflatten(-1, (2, 3))
    spin = torch.cross(ray, target, dim=-1)[..., None, :]
    twist = torch.cross(spin, tangent, dim=-1)
    scale = (1.0 + (ray * target).sum(-1, keepdim=True)).clamp_min(0.10)
    plane = tangent + twist + torch.cross(spin, twist, dim=-1) / scale[..., None]
    return target, plane


def _coverage(chart: torch.Tensor, plane: torch.Tensor, width: float) -> torch.Tensor:
    # The actual map origin is the null ray of the two Prism covectors. It can
    # differ from the initial half-vector by many degrees in an oblique view.
    center = _unit(torch.cross(plane[..., 1, :], plane[..., 0, :], dim=-1))
    cosine = (center * chart[..., 3:6]).sum(-1, keepdim=True).clamp(-1.0, 1.0)
    radius, limit = chart[..., 18:19], chart[..., 19:20]
    # Signed inward distance R sin(limbus_angle - source_angle), in millimeters.
    sine = (1.0 - cosine.square()).clamp_min(1.0e-7).sqrt()
    edge = (1.0 - limit.square()).clamp_min(0.0).sqrt()
    distance = radius * (edge * cosine - limit * sine)
    return 0.5 + 0.5 * torch.erf(distance * (2.0**-0.5 / width))


class SourceAngle:
    def __init__(self, centers: torch.Tensor, spread: torch.Tensor, width: float, scale: float, gain: float):
        self.centers = centers
        self.spread = spread
        self.width = width
        self.scale = scale
        self.gain = gain

    def novelty(self, chart: torch.Tensor) -> torch.Tensor:
        v = _unit(-chart[..., :3]).mean(-2)
        n = chart[..., 3:6].mean(-2)
        state = torch.cat((v[..., :2], n[..., :2]), dim=-1)
        delta = (state[..., None, :] - self.centers) / self.spread
        squared = delta.square().sum(-1)
        # A smooth partition avoids resets when the nearest measured pose changes.
        d2 = (squared * (-1.8 * squared).softmax(-1)).sum(-1)
        return -torch.expm1(-0.5 * d2) * smooth((d2 - 0.25) / 0.75)

    def __call__(self, chart: torch.Tensor, source: torch.Tensor, trust: torch.Tensor) -> torch.Tensor:
        target, plane = _transport(chart, source)
        novelty = self.novelty(chart)[..., None, None]
        # Complement the calibrated Sky response. A novel gaze can still
        # have a well-supported reflection, especially during an up-saccade.
        measured = sky_smooth((trust - 0.40) / 0.49)
        weight = novelty * _coverage(chart, plane, self.width) * (1.0 - measured[..., None])
        arc = (chart[..., 3:6] - source[..., 3:6]).square().sum(-1, keepdim=True)
        scale = 1.0 + self.scale * weight * smooth(arc / 0.18**2)
        ray = _unit(torch.lerp(chart[..., 6:9], target, weight))
        basis = torch.lerp(chart[..., 9:15], plane.flatten(-2), weight) * scale
        gain = torch.lerp(chart[..., 15:18], source[..., 15:18], self.gain * weight)
        out = torch.cat((chart[..., :6], ray, basis, gain, chart[..., 18:]), dim=-1)
        return torch.where((arc < 1.0e-8) | (weight < 1.0e-8), chart, out)

    @classmethod
    def from_data(cls, data, prototype):
        return cls(
            prototype.new_tensor(data["source"]),
            prototype.new_tensor(data["spread"]),
            float(data["source_width"]),
            0.5 * (float(data["source_ratio"]) - 1.0),
            0.4,
        )

    def bind(self, stage):
        window = stage.net.reflection
        rest = stage.A.r.V_rest

        def apply(module, args, output):
            chart, spectrum, weights = module.packet
            neutral = anchor(module, rest, args[2])
            features = module.beam.features(chart[:, 3:6], _unit(-chart[:, :3]), module.lr)
            trust = 1.0 / (1.0 + (features @ module.beam.factor).square().sum(1))
            module.packet = self(chart, neutral, trust), spectrum, weights

        return window.register_forward_hook(apply)


class Coverage:
    """Independent coverage in sightline space and joint view/gaze space."""

    def __init__(self, data, prototype):
        self.cells = prototype.new_tensor(data["support"])
        self.axes = prototype.new_tensor(data["directions"])
        self.spread = prototype.new_tensor(data["spread"])
        self.outer = float(data["support_radius"])
        self.inner = float(data["angular_radius"])
        self.sigma = float(data["angular_width"])
        # Express the measured source width as a local angular uncertainty
        # in the two normalized gaze coordinates of the joint chart.
        self.width = self.sigma * self.spread[2:].reciprocal().square().mean().sqrt()

    def camera(self, chart):
        view = _unit(-chart[:, :3]).mean(0)
        gaze = chart[:, 3:6].mean(0)
        point = torch.cat((view[:2], gaze[:2]))
        d2 = ((point - self.cells) / self.spread).square().sum(-1)
        distance = (d2 * (-1.8 * d2).softmax(0)).sum().sqrt()
        margin = distance - self.outer
        return smooth(margin), smooth(margin / self.width)

    def angular(self, axes):
        point = _unit(axes.mean(0))
        d2 = (self.axes - point).square().sum(-1)
        weights = (-d2 / (0.25 * self.sigma) ** 2).softmax(0)
        distance = (d2 * weights).sum().sqrt()
        return smooth((distance - self.inner) / self.sigma)

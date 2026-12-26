# SPDX-License-Identifier: MIT
"""Live, actor-bound eye transport. All active decisions use the current pose and camera."""

from __future__ import annotations

import torch

from ...optics import chamber_chart
from .chief import ChiefRay
from .emitter import Coverage, SourceAngle, anchor, smooth
from .geometry import axis, curve_offsets, dot, opened, spatial, view_planes
from .material import basis, condition
from .support import Support


def joint_confidence(conf, axes, blink, sigma):
    # A coherent sightline cannot plausibly lose one iris while the other eye
    # remains clear. Do not propagate confidence across independent closures.
    agreement = torch.exp(-0.5 * (axes[0] - axes[1]).square().sum() / sigma**2)
    link = agreement * (1.0 - (blink[0] - blink[1]).abs()).square()
    return torch.lerp(conf, conf.amax().expand_as(conf), link)


def require_integrated(net):
    if getattr(getattr(net, "planes", None), "blink_response", None) is None:
        raise ValueError("Measured gaze requires blink_response")
    if any(getattr(net, k, None) is None for k in ("opening", "lens", "reflection")):
        raise ValueError("Expected the integrated aperture, lens and cornea")
    if any(getattr(net.reflection, k, None) is None for k in ("scleral", "beam", "sky", "stroma", "prism")):
        raise ValueError("Expected a complete calibrated eye material")


class Gaze:
    """One bound operator for an integrated, articulated eye field."""

    @torch.no_grad()
    def __init__(self, net, data, *, chief_ray=False):
        require_integrated(net)
        self.refraction = ChiefRay(net.lens) if chief_ray else None
        self.stroke = net.planes.blink_response
        self.assess = net.planes.assess
        self.source = SourceAngle.from_data(data, net.A.x)
        self.coverage = Coverage(data, net.A.x)
        self.support = Support(net)
        self.idx = self.support.idx
        self.side = self.support.side
        self.near = self.support.near
        self.vtx = self.support.vtx
        self.globe = net.A.globe
        self.t = net.reflection.scleral.eye
        self.all_side = torch.cat([self.t, self.side])
        self.contour_side = torch.arange(2, device=self.t.device).repeat_interleave(18)
        self.polarity = 1.0 - 2.0 * self.all_side.to(net.A.x)
        self.all_idx = torch.cat([self.globe, self.idx])
        if len(self.all_idx.unique()) != len(self.all_idx):
            raise ValueError("Expected disjoint eye and lid material")
        x = net.A.x[self.idx]
        v = net.A.r.V_rest[self.vtx]
        rest = v.detach().cpu().numpy()
        offsets = curve_offsets(rest, data["anchor"], data["response"])
        atlas = spatial(x.cpu().numpy(), rest, self.side.cpu().numpy(), offsets)
        self.atlas = x.new_tensor(atlas)
        self.offset = x.new_tensor(offsets)
        self.origin = axis(v)
        self.rest = self.origin.mean(0)
        self.scale = x.new_tensor(data["scale"])
        stroma = net.reflection.stroma
        self.chart = stroma.chart
        if not torch.equal(self.chart, x.new_tensor(data["chart"])):
            raise ValueError("Measured gaze has a different ocular chart")
        self.distance = self.chart[:, 4]
        self.ring = self.chart[:, 2:4].mean(1)
        self.core = x.new_tensor(data["pupil"])
        self.crossing = opened(self.ring, self.ring, self.core)
        self.mid = float(data["midpoint"])
        self.width_r = float(data["softness"])
        self.luma = x.new_tensor([0.299, 0.587, 0.114])
        self.mean = x.new_tensor(data["pigment"])
        self.bound = float(data["bound"])
        self.sigma = float(data["deviation"])
        self.light = x.new_tensor(data["light"])
        self.wet = x.new_tensor(data["wet"])
        self.limit = 0.18
        guide = stroma.guide
        dark = (guide[:, 4] > 0.90) & (guide[:, 3] > 0.60)
        signal = guide[:, :3].mean(1)
        width = []
        for j in (0, 1):
            samples = signal[dark & (self.t == j)]
            if len(samples) < 8:
                raise ValueError("No measured iris pigment")
            width.append((torch.quantile(samples, 0.90) - torch.quantile(samples, 0.50)).clamp_min(1e-3))
        self.width = torch.stack(width)[self.t, None]
        self.guide = guide[:, :3]
        self.lock = smooth(guide[:, 4:5]) * smooth(guide[:, 3:4] / 0.60)
        self.design = None
        self.brow = None

    def evidence(self, pose, chart):
        axes = axis(pose)
        angular = self.coverage.angular(axes)
        camera, material = self.coverage.camera(chart)
        b, k, start, _ = self.stroke.opening(pose)
        trust = joint_confidence(self.assess(start)[1], axes, b, self.coverage.sigma)
        cosine = dot(axes, self.origin).clamp(0.0, 1.0)
        d = self.distance * (1.0 - cosine.square()).clamp_min(0.0).sqrt()
        revealed = opened(d, self.ring, self.core)
        exposed = smooth(revealed / self.crossing)
        visible = 1.0 - smooth((k - 0.25) / 0.5)
        level = trust * exposed * visible * (camera + (1.0 - camera) * angular)
        # The aperture's geometry and the iris' pigment are independently
        # supported. A known lid pose can expose an unseen corneal ray.
        pigment = material * exposed * visible
        # Outside the calibrated lateral extent, a learned displacement is
        # supported only by the overlap of the observed and live footprints.
        # Crucially the physical pigment does not have this additional gate.
        shift = (axes.mean(0) - self.rest)[:2]
        extra = (shift[0].abs() - self.scale[0]).clamp_min(0.0)
        reach = (1.0 - opened(self.distance * extra, self.ring, self.ring)) * (1.0 - k)
        motion = shift / self.scale
        gain = smooth(torch.stack([-motion[0], motion[0]])) * smooth(motion[1])
        return level, reach, gain, axes, pigment

    def before(self, stroma, args):
        window, _, V, W, _ = args
        self.level, self.reach, self.gain, self.axes, self.pigment = self.evidence(
            V[self.vtx], anchor(window, V, W)
        )

    def albedo(self, module, args, logits):
        # Limit only unsupported bright outliers in the diffuse pigment branch.
        # Phase, incident light and the measured corneal source remain separate.
        color = (logits - 2.0).sigmoid()
        delta = color - self.guide
        excess = delta.mean(1, keepdim=True) / self.width
        factor = self.lock * self.level[self.t, None] * smooth(excess - 1.0)
        aim = self.guide + delta * torch.rsqrt(1.0 + excess.square())
        value = torch.lerp(color, aim, factor)
        corrected = 2.0 + torch.logit(value.clamp(0.00001, 0.99999))
        return torch.where(factor > 0.0, corrected, logits)

    def bind(self, stage):
        stroma = stage.net.reflection.stroma
        return (
            self.source.bind(stage),
            stroma.register_forward_pre_hook(self.before),
            stroma.albedo.register_forward_hook(self.albedo),
        )

    def __call__(self, field, V, W):
        x, C, o, c = field
        v = V[self.vtx]
        gain = self.gain
        center, P = view_planes(v, W)
        align = dot(self.axes, -P[:, 2])
        coverage = self.level * gain.sum() * smooth((align - 0.40) / 0.35)
        rim = v[:, :18] + self.offset[0] + gain[0] * self.offset[1] + gain[1] * self.offset[2]

        p, cov, alpha = self.support.proxy(field, V, W, v, self.axes, self.level)
        p, cov = self.support.move(p, cov, self.atlas, gain, self.level * self.reach)
        p, cov, alpha = self.support.expose(p, cov, alpha, center, P, rim, coverage * self.reach)

        g = x[self.globe]
        chart = chamber_chart(v, g, self.t, W, g[:, :1] * 0.0, self.chart)
        evidence, pigment = None, None
        if self.refraction is not None:
            chart, evidence = self.refraction(v, W, self.t, chart, self.chart, self.width_r)
            pigment = self.pigment * gain.sum() * smooth((align - 0.40) / 0.35)
        q = dot(P[self.t, 0], g - center[self.t])
        edges = torch.bmm(v[:, :18] - center[:, None], P[:, 0, :, None]).squeeze(-1)
        color = condition(c[self.globe], chart[:, 5], q, edges, self.t, coverage, self, evidence, pigment)

        lid = c[self.idx]
        G, S = basis(self, torch.cat((g, p)), lid, rim, center, P, W, coverage, chart)
        if self.design is not None:
            self.design(G, S)
        change = torch.cat([G @ self.light, S @ self.wet])
        delta = self.limit * torch.tanh(change / self.limit)
        old = torch.cat([color, lid])
        target = torch.where(delta != 0.0, (old + delta).clamp(0.0, 1.5), old)
        diffuse = c.index_copy(0, self.all_idx, target)
        if self.brow is not None:
            diffuse = self.brow.tint(diffuse)
        return (
            x.index_copy(0, self.idx, p),
            C.index_copy(0, self.idx, cov),
            o.index_copy(0, self.idx, alpha),
            diffuse,
        )

"""Estimate incident light and its gaze-dependent differential from observed glints."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..volumetric.optics import (
    Prism,
    Sky,
    _prism_features,
    _sky_angular_features,
    coordinates,
    view_rays,
)


def incidence(direction, params):
    """Cosine of the half vector at the cornea, the bias coordinate used by Prism."""
    p = params[:3]
    d = direction
    tangent = torch.cross(d, torch.cross(-p.expand_as(d), d, dim=1), dim=1)
    height = (params[18].square() - tangent.square().sum(1, keepdim=True)).clamp_min(1e-4).sqrt()
    normal = F.normalize(tangent + d * height, dim=1)
    return (normal * params[6:9]).sum(1, keepdim=True)


@dataclass
class Glint:
    geometry: torch.Tensor
    side: int
    confidence: float
    rays: torch.Tensor

    @classmethod
    def measured(cls, side, confidence, sample, image, diffuse, aux, pair, W, K):
        xy, _, target, weight = sample
        coords = torch.as_tensor(xy, device=W.device, dtype=torch.long)
        x, y = coords.T
        direction = view_rays(coords.float() + 0.5, K, W)
        rel, factor, gain = coordinates(direction, torch.full_like(x, side), pair)
        cosine = incidence(direction, pair[side])
        transmit = factor * gain * aux[y, x, side, None]
        rgb = W.new_tensor(image[xy[:, 1], xy[:, 0]]) / 255.0
        base = diffuse[y, x]
        desired = W.new_tensor(target)
        visible = aux[y, x, 2:3]
        dark = ((0.36 - base.mean(1, keepdim=True)) / 0.2).clamp(0.0, 1.0)
        w = W.new_tensor(weight)[:, None] * confidence * (0.7 + 0.3 * visible) * (1.0 + 0.85 * dark)
        rays = torch.cat([rel, cosine, transmit, rgb - base, desired, w, base], 1)
        return cls(pair[side].clone(), side, confidence, rays)


def compose(pages, rays, params=None):
    """Apply exactly the live model's tangent transform and throughput."""
    rel = rays[:, :, :2]
    trans = rays[:, :, 3:6]
    if params is not None:
        mat = params[:, 2:6].reshape(-1, 2, 2)
        rel = rel + rel @ mat.transpose(1, 2) + rays[:, :, 2:3] * params[:, None, :2]
        trans = trans * (1.0 + params[:, None, 6:])
    emitted = F.grid_sample(pages, (rel / 3.65)[:, None], mode="bilinear", align_corners=True)
    return emitted[:, :, 0].transpose(1, 2) * trans


def huber(x, scale=0.052):
    return (x.square() + scale**2).sqrt() - scale


class Observations:
    def __init__(self, glints, reflection):
        if not glints or {g.side for g in glints} != {0, 1}:
            raise ValueError("Both eyes need registered glints")
        geo = torch.stack([g.geometry for g in glints])
        self.device = geo.device
        side = geo.new_tensor([[2 * g.side - 1] for g in glints])
        self.counts = torch.tensor([len(g.rays) for g in glints], device=self.device)
        self.start = self.counts.cumsum(0) - self.counts
        self.rays = torch.cat([g.rays for g in glints], 0)
        if not torch.isfinite(self.rays).all() or (self.counts < 1).any():
            raise ValueError("Invalid glint measurements")
        self.pupil = torch.repeat_interleave(torch.arange(len(glints), device=self.device), self.counts)
        self.features = _sky_angular_features(geo, side)
        self.prism_features = _prism_features(geo, side)
        f = reflection.beam.features(geo[:, 3:6], F.normalize(-geo[:, :3], dim=1), side)
        self.trust = 1.0 / (1.0 + (f @ reflection.beam.factor).square().sum(1, keepdim=True))
        self.strength = geo[:, 15:18].mean(1).clamp_min(0.2)
        self.all = torch.arange(len(glints), device=self.device)
        outer = self.all[geo[:, 3:5].norm(dim=1) > 0.24]
        self.wide = torch.cat([self.all, outer, outer])
        peak = geo.new_zeros(len(glints))
        peak.scatter_reduce_(0, self.pupil, self.rays[:, 9:12].mean(1), "amax")
        self.peak = peak
        confidence = geo.new_tensor([g.confidence for g in glints])
        self.clean = (confidence > 0.72) & (self.counts > 40) & (peak > 0.25)
        if not self.clean.any():
            self.clean = (confidence >= confidence.quantile(0.75)) & (peak > 0.16)
        if not self.clean.any():
            raise ValueError("No reliable glints to anchor angular illumination")

    def sample(self, pool, batch, width):
        idx = pool[torch.randint(len(pool), (batch,), device=self.device)]
        offset = (torch.rand(batch, width, device=self.device) * self.counts[idx, None]).long()
        return idx, self.rays[self.start[idx, None] + offset]

    @torch.no_grad()
    def anchor(self, sky):
        pages = sky.table(sky.code(self.features[self.clean]))
        sky.cal.copy_(0.4 * pages.mean(0, keepdim=True) + 0.6 * pages.quantile(0.65, dim=0, keepdim=True))
        light = self.rays[:, 3:6].mean(1)
        material = self.rays[:, 13:16].mean(1)
        peak = self.rays[:, 9:12].mean(1)
        clear = (peak > 0.42) & (light > 0.2) & (material < 0.27)
        if not clear.any():
            clear = (peak > 0.17) & (light > 0.12)
        if not clear.any():
            raise ValueError("No visible, high-flux corneal witnesses")
        trans = light[clear] / self.strength[self.pupil[clear]]
        center = sky.cal.mean(1).amax()
        ratio = self.peak[self.clean].median() / (trans.median() * center).clamp_min(1.0e-6)
        sky.anchor.fill_(ratio.clamp(0.88, 1.31))


def _sky_loss(sky, obs):
    ids, rays = obs.sample(obs.all, 56, 142)
    pages = sky.table(sky.code(obs.features[ids]))
    flux = compose(pages, rays)
    diff = rays[:, :, 6:9]
    target = rays[:, :, 9:12]
    weight = rays[:, :, 12]
    high = target.mean(2)
    err = 0.64 * huber(flux - diff).mean(2) + 0.36 * huber(flux - target).mean(2)
    rgb = (weight * err * (1.0 + 2.2 * high)).sum() / weight.sum().clamp_min(5.0)

    def average(v):
        return (v * weight).sum(1) / weight.sum(1).clamp_min(1.0)

    value = flux.mean(2)
    delta = value - high
    mass = huber(average(delta)).mean()
    moments = torch.stack([average(delta * rays[:, :, k]) for k in (0, 1)], 1)

    def maximum(t):
        return average(t**4).clamp_min(1.0e-8) ** 0.25

    peak = huber(maximum(value) - maximum(high)).mean()
    residual = pages - sky.reflection
    variation = sum(residual.diff(dim=k).square().mean() for k in (2, 3))
    return (
        rgb
        + 0.18 * mass
        + 0.082 * huber(moments).mean()
        + 0.107 * peak
        + 0.04 * variation
        + 0.0005 * sky.logits.square().mean()
    )


def _prism_loss(prism, obs, pages):
    ids, rays = obs.sample(obs.wide, 72, 168)
    f = obs.prism_features[ids]
    z = prism.parameters_at(f)
    env = pages[ids]
    old = compose(env, rays)
    val = compose(env, rays, z)
    w = rays[:, :, 12]
    diff = rays[:, :, 6:9]
    target = rays[:, :, 9:12]
    gold = target.mean(2)

    def avg(x):
        return (x * w).sum(1) / w.sum(1).clamp_min(0.1)

    def robust(t):
        return huber(t, 0.045)

    def score(t):
        err = 0.72 * robust(t - diff).mean(2) + 0.28 * robust(t - target).mean(2)
        return avg(err * (1.0 + gold * 2.18))

    err = score(val)
    energy = val.mean(2)
    delta = energy - gold
    moments = 0.145 * robust(avg(delta))
    for k in (0, 1):
        a = rays[:, :, k].clamp(-2.0, 2.0)
        moments = moments + 0.104 * robust(avg(a * delta)) + 0.047 * robust(avg(a.square() * delta))
    peak = robust((avg(energy**4) + 1.0e-8) ** 0.25 - (avg(gold**4) + 1.0e-8) ** 0.25)
    data = err + 0.25 * F.relu(err - score(old) - 0.003) + moments + 0.063 * peak
    drift = prism.parameters_at(f + 0.024 * torch.randn_like(f)) - z
    return data.mean() + 0.0031 * (z / prism.limits).square().mean() + 0.57 * drift.square().mean()


def _optimize(name, steps, opt, objective):
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00024)
    for j in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        opt.step()
        schedule.step()
        if j % 400 == 0 or j == steps - 1:
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {name} fitting error")
            print(name, j + 1, "training loss", float(loss.detach()), flush=True)


def fit_light(reflection, glints, emission, sky_steps=1140, prism_steps=3100):
    if emission.shape != (1, 3, 36, 36) or not ((emission >= 0.0) & (emission <= 1.03)).all():
        raise ValueError("Expected bounded angular emission")
    obs = Observations(glints, reflection)
    print(
        "paired glints", len(glints), "usable rays", len(obs.rays), "clear", int(obs.clean.sum()), flush=True
    )
    sky = Sky(emission)
    opt = torch.optim.AdamW(
        [
            {"params": [sky.global_radiance, sky.logits], "lr": 0.021},
            {"params": sky.net.parameters(), "lr": 0.005},
        ],
        weight_decay=0.0012,
    )
    _optimize("sky", sky_steps, opt, lambda: _sky_loss(sky, obs))
    sky.eval()
    obs.anchor(sky)
    with torch.no_grad():
        pages = sky.evaluate(obs.features, obs.trust)
    prism = Prism(emission)
    opt = torch.optim.AdamW(prism.parameters(), lr=0.0068, weight_decay=0.002)
    _optimize("prism", prism_steps, opt, lambda: _prism_loss(prism, obs, pages))
    return sky, prism.eval()

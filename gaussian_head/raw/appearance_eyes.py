"""Train the photographed cornea and integrated angular light on the live 3D field."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..volumetric.eyelids import mount_palpebral
from ..volumetric.optics import (
    attach_lens,
    integrate,
    mount_incident,
    mount_pupil_light,
    mount_scatter,
    mount_window,
    upgrade_ocular,
)
from ..volumetric.train.data import TrainingSamples
from ..volumetric.train.losses import at_rate, bbox, percept, radius_loss
from ..volumetric.train.stages import _frozen_parent, _mount_training_pigment
from .geometry import project


def reflected_moments(witness, predicted, error):
    """Separate direct light and diffuse error, constraining glint location, spread and energy."""
    coords, local, target, weight, confidence = witness
    i, j = torch.as_tensor(coords, device=error.device, dtype=torch.long).T
    rgb = error[j, i]
    flux = predicted[j, i, :3]
    local, target, weight = [error.new_tensor(x) for x in (local, target, weight)]
    residual = flux - target
    mass = weight.sum().clamp_min(20)
    importance = weight * (1 + 3 * target.mean(1))
    light = F.smooth_l1_loss(flux, target, reduction="none", beta=.054).mean(1)
    photo = F.smooth_l1_loss(rgb, torch.zeros_like(rgb), reduction="none", beta=.041).mean(1)
    diffuse = F.smooth_l1_loss(rgb, residual, reduction="none", beta=.055).mean(1)
    delta = residual.mean(1) * weight / (target.mean(1) * weight).sum().clamp_min(5)
    drift = (local * delta[:, None]).sum(0)
    spread = (local.square() * delta[:, None]).sum(0)
    energy = delta.sum()

    def penalty(q, eps):
        return ((eps + q.square()).sqrt() - eps**.5).sum()

    match = ((.13 * light + .127 * photo + .074 * diffuse) * importance).sum() / mass
    return float(confidence) * (match + .010 * penalty(drift, .004) + .0045 * penalty(spread, .006)
                                + .005 * penalty(energy, .003))


class EyeSamples(TrainingSamples):
    """Draw visible calibrated poses, favouring macro, rapid gaze and high-confidence reflections."""

    def __init__(self, cap, A, device):
        s = cap.sequence
        super().__init__(s, cap.driver, dev=device)
        W, K = self.W.cpu().numpy(), self.K.cpu().numpy()
        eyes = A.r.V_rest_np[[17689, 17303]]
        depth = (eyes @ W[:, :3, :3].transpose(0, 2, 1))[:, :, 2].mean(1) + W[:, 2, 3]
        scale = K[:, 0, 0] / depth
        uv = project(eyes, W, K)
        self.positions = self.W.new_tensor(uv)
        self.px_per_mm = self.W.new_tensor(scale)
        self.boxes = {}
        allowed = np.r_[np.flatnonzero(~s.check), self.neutral]
        for i in allowed:
            if W[i, 2, 2] <= .20:
                continue
            try:
                self.boxes[i] = bbox(uv[i], 18 * scale[i], 14 * scale[i])
            except RuntimeError:
                # The pupil line can fall outside the camera on a macro crop.
                continue
        if not self.boxes:
            raise ValueError("No visible training eye regions")
        valid = np.array(list(self.boxes))
        tracked = valid[valid < s.size]
        orbit = valid[valid >= s.size]
        self.glints = self.W.new_tensor(np.nan_to_num(s.observed["glint_xy"]))
        self.confidence = self.W.new_tensor(np.nan_to_num(s.observed["glint_conf"]))
        self.pools = [
            orbit, orbit[W[orbit, 1, 2] > .23], orbit[np.abs(W[orbit, 2, 0]) > .45],
            tracked[tracked < s.dyn_size], tracked[np.linalg.norm(cap.g[tracked], axis=1) > 15.],
            np.intersect1d(tracked, s.training(5)), np.intersect1d(tracked, s.training(9)),
            tracked[s.observed["glint_conf"][tracked].max(1) > .62],
        ]
        self.prob = np.array([.208, .105, .093, .172, .132, .129, .08, .081])
        self.prob *= [len(pool) > 0 for pool in self.pools]
        self.prob /= self.prob.sum()

    def draw(self, rng):
        return int(rng.choice(self.pools[int(rng.choice(len(self.pools), p=self.prob))]))

    def cost(self, i, y, target):
        b = self.boxes[i]
        rgb, truth, points = y[b], target[b], self.yx[b]
        local = (points[:, :, None] - self.positions[i]) / (self.px_per_mm[i] * 7.)
        field = torch.exp(-.85 * local.square().sum(-1)).sum(-1)
        difference = (rgb - truth).abs().mean(-1)
        red, green, blue = truth.unbind(-1)
        dark = ((red > blue + .021) & (green < .32)).float()
        glint = ((blue > red + .023) & (green > .39)).float()
        weighted = 1.45 + .72 * (dark + .65 * glint)
        q = percept(rgb, truth) + 2.7 * radius_loss(rgb, truth)
        q = q + (difference * field * weighted).sum() / field.sum().clamp_min(1.)
        if i < self.S.size:
            relative = (points[:, :, None] - self.glints[i]) / (self.px_per_mm[i] * 2.1)
            weight = (torch.exp(-.5 * relative.square().sum(-1)) * self.confidence[i]).sum(-1)
            q = q + .24 * (weight * difference).sum() / weight.sum().clamp_min(25.)
        return q


def _mount_directional(net, light):
    """Mount measured incident light and photographed pigment before optimizing any offsets."""
    upgrade_ocular(net)
    mount_window(net)
    mount_palpebral(net)
    _mount_training_pigment(net)
    mount_incident(net)
    mount_scatter(net)
    mount_pupil_light(net)
    r = net.reflection
    with torch.no_grad():
        measured = r.pigment.measured
        rgb, weight = measured[:, :3], measured[:, 3:4]
        r.intrinsic.prepare({"target": rgb.detach().cpu().numpy(), "weight": weight.detach().cpu().numpy(),
                                 "confidence": weight.detach().cpu().numpy()})
        r.guide.copy_(rgb)
        r.trust.copy_(weight.clamp(0, 1))
        r.spectrum.copy_(r.spectrum.new_tensor(light))


def _parameters(net, full):
    if not full:
        return net.lens.groups() + [(ps, .56 * lr) for ps, lr in net.reflection.groups()]
    r, lid = net.reflection, net.lid_field
    groups = [(ps, .215 * lr) for ps, lr in net.lens.groups()]
    groups += [(ps, .49 * lr) for ps, lr in net.lens.calibrate.groups()]
    groups += [(ps, lr) for ps, lr in r.groups() if ps[0] is not r.light]
    return groups + [
        ([r.pigment.adjust], .017), (list(r.pigment.light.parameters()), .0037),
        ([r.pigment.spectrum], .013), ([r.scleral.logit], .0051), ([r.beam.correction], .00031),
        ([r.incident.param], .0037), (list(r.scatter.parameters()), .001),
        ([lid.common], .014), ([lid.response], .007), (list(lid.mapper.parameters()), .0024),
    ]


def fit_optics(ctx, cap, parent, out, *, steps, rate, device, lighting=None):
    """Fit lens or directional light from complete field renders with native optical visibility."""
    full = lighting is not None
    seed = 281611 if full else 23381
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    net = _frozen_parent(ctx, parent, dev)
    if bool(net.fmt.get("lens")) != full or net.fmt.get("angular_integral"):
        raise ValueError("Expected a Dental parent for lens or a calibrated lens parent for directional training")
    net.raw_eye = True
    if full:
        light, witnesses = lighting
        _mount_directional(net, light)
    else:
        attach_lens(net)
    D = EyeSamples(cap, net.A, dev)
    lit = np.intersect1d(list(witnesses), list(D.boxes)) if full else []
    net.requires_grad_(False)
    groups = _parameters(net, full)
    params = [p.requires_grad_() for group, _ in groups for p in group]
    optimizer = torch.optim.Adam([{"params": p, "lr": lr, "start": lr} for p, lr in groups],
                                 eps=1e-9, fused=dev.type == "cuda")
    t = time.perf_counter()
    for step in range(1, steps + 1):
        i = int(rng.choice(lit)) if len(lit) and rng.random() < .14 else D.draw(rng)
        D.verify(i)
        schedule = .15 + .85 * (.5 + .5 * np.cos(np.pi * step / steps))
        at_rate(optimizer, rate * min(.42 + step / 150, 1.) * schedule)
        optimizer.zero_grad(set_to_none=True)
        e, gaze, W, K = D.args(i)
        with torch.no_grad():
            field, _, _, V, _ = net.field(e, gaze, W)
        field, penalty = net.lens(*field, V, W)
        if full:
            field, reg = net.lid_field(*field, V)
            penalty = penalty + reg
        x, cov, opacity, diffuse = field
        color, reg = net.reflection(x, V, W, diffuse)
        field = (x, cov, opacity, color)
        if full:
            y, _, flux, _ = integrate(field, W, K, net.A.bg, 720, net.A.eps, net.A.globe,
                                      net.reflection.packet, witness=True)
        else:
            y = net.raster(field, W, K, 720)[0]
        target = D.target(i)
        loss = D.cost(i, y, target) + penalty + reg
        if full and i in witnesses:
            error = y - target
            for witness in witnesses[i]:
                loss = loss + reflected_moments(witness, flux, error)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, .28, foreach=True, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step == steps or step % 100 == 0:
            print("light" if full else "lens", step, i, "loss", round(loss.item(), 7),
                  "norm", round(norm.item(), 6), "seconds", round(time.perf_counter() - t, 1), flush=True)
    dest = Path(out) / "response.pt"
    net.write(dest, steps)
    return dest

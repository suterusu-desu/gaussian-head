# SPDX-License-Identifier: MIT
"""Fit off-axis radiance without moving anatomy or erasing expression detail.

In a moving face, the same frontal camera observes a different local direction
on every deformed lid and lip. Constrain the degree-3 basis on those directions
independently for each Gaussian. The live field remains ordinary SH3.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..material import Material
from ..raster import C0, ensure_gsplat, mv, project, save_torch, shade


def mobile_indices(parts, mobile):
    """Only the restored skin, lip and lid parents. Leave eye interiors and teeth intact."""
    if mobile.shape != parts.shape or mobile.dtype != torch.bool or mobile.ndim != 1:
        raise ValueError("Expected one mobile flag per Gaussian")
    zone = (parts == 0) | ((parts >= 2) & (parts <= 5))
    return torch.nonzero(mobile & zone, as_tuple=True)[0]


def constrained_basis(gram, scale, strength=1200.0):
    """Damp SH directions already observed under expression.

    With y the vector of SH values on a deformed ray and D the diagonal
    frequency scale, gram = mean((Dy)(Dy)^T). For a proposed coefficient
    change u, minimize ||v-u||² + strength * mean((y^T D v)²).
    The residual deployed at runtime is D v. This does not require a matrix
    inversion in the renderer.
    """
    if gram.ndim != 3 or gram.shape[1:] != (16, 16) or scale.shape != (16,):
        raise ValueError("Expected one 16 by 16 Gram matrix per SH3 material sample")
    if not 0 < strength < float("inf") or not scale.isfinite().all() or not (scale > 0).all():
        raise ValueError("Invalid regularization strength")
    system = torch.eye(16, device=gram.device, dtype=gram.dtype) + strength * gram
    inverse, info = torch.linalg.inv_ex(system, check_errors=False)
    if info.any() or not inverse.isfinite().all():
        raise ValueError("Degenerate angular response system")
    return scale[None, :, None] * inverse


def rows(sequence):
    """Enumerate original exposure indices, including sparse held camera IDs."""
    if len(sequence.fits) != 5:
        raise ValueError("Angular fitting needs four calibrated held studies")
    split = sequence.split
    streams = {0: np.flatnonzero(~split.dyn_check()), 5: split.neutral_train()}
    for key in range(1, 5):
        streams[key] = split.stereo_train(np.flatnonzero(sequence.fits[key]["valid"]))
    if any(len(stream) == 0 for stream in streams.values()):
        raise ValueError("Angular fitting needs nonempty training sets")
    return streams


class Observations:
    def __init__(self, sequence, material):
        self.seq = sequence
        self.ids = rows(sequence)
        self.valid = {k: frozenset(indices) for k, indices in self.ids.items()}
        self.camera = {}
        self.lens = {}
        self.poses = material.P
        self.neutral = material.e0, material.eye0
        self.device = material.x.device
        for key, data in enumerate([sequence.raw, *sequence.fits[1:], sequence.scene]):
            w = data["W"]
            if key == 0 and "K" not in data:
                k = sequence.scene["K"]
                k = k if k.ndim == 2 else k[0]
            else:
                k = data["K"]
            if k.ndim == 2:
                k = np.repeat(k[None], len(w), axis=0)
            if k.shape != (len(w), 3, 3) or w.shape != (len(w), 4, 4):
                raise ValueError("Inconsistent camera table")
            self.camera[key] = torch.as_tensor(w, device=self.device, dtype=torch.float32)
            self.lens[key] = torch.as_tensor(k, device=self.device, dtype=torch.float32)

    def sample(self, key, i):
        if key not in self.valid or i not in self.valid[key]:
            raise ValueError("Unexpected camera outside training set")
        if key == 5:
            image = self.seq.source[self.seq.dyn_size + i]
            e, g = self.neutral
        elif key == 0:
            image = self.seq.source[i]
            e, g = self.poses["e_dyn"][i], self.poses["g_dyn"][i]
        else:
            image = self.seq.held[key][i]
            e, g = self.poses["stereo_e"][key], self.poses["stereo_g"][key]
            if key == 4:
                e, g = e[i], g[i]
        target = torch.as_tensor(image.copy(), device=self.device, dtype=torch.float32) / 255.0
        return e, g, self.camera[key][i], self.lens[key][i], target


class AngularFit(torch.nn.Module):
    def __init__(self, material, mobile, samples):
        super().__init__()
        index = self.index = mobile_indices(material.part, mobile)
        self.local = torch.searchsorted(material.face, index)
        if not len(index) or self.local[-1] >= len(material.face) or not torch.equal(material.face[self.local], index):
            raise ValueError("Expected mobile Gaussians in the transported face")
        self.harmonics = torch.nn.Parameter(torch.zeros_like(material.H[index]))
        self.diffuse = torch.nn.Parameter(torch.zeros_like(material.c[index]))
        self.base_c = material.c[index].detach()
        self.base_h = material.low_order_H[index].detach()
        self.projector = self.metric(material, samples)

    @torch.no_grad()
    def metric(self, material, samples):
        _, evaluate = ensure_gsplat()
        eye = torch.eye(16, device=material.x.device)
        scale = eye.new_tensor([1.0] + [0.98] * 3 + [0.80] * 5 + [0.65] * 7)
        n = len(self.index)
        gram = eye.new_zeros((n, 16, 16))
        count = min(len(samples.ids[0]), 60)
        motion = np.random.default_rng(2734).choice(samples.ids[0], count, replace=False)
        # Include a neighborhood of each ray to retain angular derivatives.
        axes = eye.new_tensor([[0, 0, 0], [0.14, 0, 0], [-0.14, 0, 0], [0, 0.14, 0], [0, -0.14, 0]])
        # Ask the deployed rasterizer for the basis, three coefficients per call.
        table = F.pad(eye, (0, 2)).reshape(16, 6, 3)
        probes = [table[:, j].expand(n, 16, 3).contiguous() for j in range(6)]
        for step, i in enumerate(motion):
            e, g = material.P["e_dyn"][i], material.P["g_dyn"][i]
            camera = samples.camera[0][i]
            rigid = material.deformation(e, g, None, None)
            state = material.transport(rigid, material.inherit(e))
            center = -(camera[:3, :3].T @ camera[:3, 3])
            ray = F.normalize(state[0][self.index] - center, dim=1)
            ray = F.normalize(ray + axes[step % len(axes)], dim=1)
            local = F.normalize(mv(state[3][self.local].transpose(1, 2), ray), dim=1)
            design = torch.cat([evaluate(3, local, probe) for probe in probes], dim=1)[:, :16]
            if step == 0:
                check = (design[:, 1:, None] * self.base_h).sum(1) + self.base_c
                torch.testing.assert_close(design[:, 0], design.new_full((n,), C0))
                torch.testing.assert_close(check.clamp(0, 2), shade(self.base_c, self.base_h, local),
                                           atol=2e-6, rtol=2e-5)
            column = (design * scale)[:, :, None]
            gram.add_(column * column.transpose(1, 2))
        return constrained_basis(gram / len(motion), scale)

    def coefficients(self):
        delta = self.projector @ torch.cat([self.diffuse[:, None, :], self.harmonics], 1)
        return self.base_c + C0 * delta[:, 0], self.base_h + delta[:, 1:]

    def forward(self, material, sample):
        e, g, w, k, target = sample
        i, j = self.index, self.local
        with torch.no_grad():
            rigid = material.deformation(e, g, None, None)
            state = material.transport(rigid, material.inherit(e))
            x, cov, opacity, rgb = material.radiance(state, rigid[0], w, fade=False)
            orient, expression, damp = state[-3:]
            center = -(w[:3, :3].T @ w[:3, 3])
            ray = F.normalize(mv(orient[j].transpose(1, 2), F.normalize(x[i] - center, dim=1)), dim=1)
        color = shade(*self.coefficients(), ray)
        corrected = ((color + expression[j]) * damp[j]).clamp(0.0, 2.0)
        if not getattr(self, "_checked", False):
            torch.testing.assert_close(corrected, rgb[i], rtol=1e-5, atol=1e-6)
            self._checked = True
        image = project(x, None, None, opacity, rgb.index_copy(0, i, corrected),
                        w, k, material.bg, 720, material.eps, cov=cov)[0]
        residual = (image - target).permute(2, 0, 1)[None]
        detail = residual - F.avg_pool2d(residual, 3, 1, 1, count_include_pad=False)
        return (residual.square() + 8e-5).sqrt().mean() + 0.85 * (detail.square() + 4e-5).sqrt().mean()


def fit_angles(ctx, sequence, source: Path, output: Path, epochs: int):
    """Re-estimate only mobile SH coefficients after the detailed field is reassembled."""
    if epochs < 1:
        raise ValueError("Expected at least one angular epoch")
    if output.exists():
        raise FileExistsError(output)
    with torch.no_grad():
        data = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        material = Material(replace(ctx, rest_field=source), source="mobile")
        samples = Observations(sequence, material)
        model = AngularFit(material, data["mobile"].to(material.x.device), samples)
    opt = torch.optim.Adam(model.parameters(), lr=0.0095, betas=(0.9, 0.992), eps=3e-10, fused=True)
    rng = np.random.default_rng(3647)
    for epoch in range(epochs):
        schedule = [(5, i) for i in samples.ids[5]]
        subset = rng.choice(samples.ids[0], min(len(schedule) // 4, len(samples.ids[0])), replace=False)
        schedule.extend((0, i) for i in subset)
        for key in (1, 2, 3, 4):
            schedule.extend((key, i) for i in samples.ids[key])
        opt.param_groups[0]["lr"] = 0.0095 * (0.15 + 0.85 * (1 + np.cos(epoch * np.pi / epochs)) / 2)
        losses = []
        for j in rng.permutation(len(schedule)):
            key, i = schedule[j]
            opt.zero_grad(set_to_none=True)
            value = model(material, samples.sample(key, int(i)))
            penalty = 0.0012 * (model.harmonics.square().mean() + model.diffuse.square().mean())
            (value + penalty).backward()
            opt.step()
            losses.append(value.detach())
        average = torch.stack(losses).mean().item()
        if not np.isfinite(average):
            raise ValueError("Nonfinite off-axis material loss")
        print("angular", epoch + 1, len(schedule), "frames", len(model.index), "sites", average, flush=True)
    with torch.no_grad():
        ids = model.index.cpu()
        for key, value in zip(("c", "H"), model.coefficients(), strict=True):
            if not value.isfinite().all():
                raise ValueError("Nonfinite angular coefficients")
            data[key].index_copy_(0, ids, value.cpu())
        output.parent.mkdir(exist_ok=True, parents=True)
        save_torch(output, **data)
    return output

# SPDX-License-Identifier: MIT
"""Two short native field passes. No fitting, densification or re-binding during projection."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ...volumetric.mandible import Mandible, basis, radiance_basis
from ...volumetric.raster import T, project, smooth, u8
from ...volumetric.stage import VolumetricStage
from .observations import SHOTS, plan
from .surface import SCANS


def _field(stage, p, j):
    return stage.field(p["e"][j], p["g"][j], p["W"][j], p["torso"][j])


@torch.no_grad()
def contours(ctx, out):
    stage = VolumetricStage(ctx, graph=True, base=0, fade=False, return_vertices=True, verbose=False)
    A = stage.A
    folder = out / "contours"
    folder.mkdir(exist_ok=True)
    base = A.x.cpu().numpy()
    active = (basis(base)[:, 0] > .0001) & np.isin(A.part.cpu().numpy(), (0, 1))
    anchors = []
    probe = None
    for name in SCANS:
        p = plan(out, name)
        height, width = np.load(out / name / f"{p['frame'][0]}.npy", mmap_mode="r").shape[:2]
        for j, i in enumerate(p["frame"]):
            x, C, o, rgb = _field(stage, p, j)
            V = stage.cached[-1]
            if j == 0:
                if probe is None:
                    a, b, c = V.T
                    probe = ((abs(a - 4.) < 25.) & (c < -61.) & (c > -92.)
                             & (b > 92.) & (b < 115.)).nonzero().flatten()
                    if not len(probe) or not active.any():
                        raise ValueError("No lower jaw in the neutral head frame")
                anchors.append(V[probe].cpu().numpy())
            _, alpha, attr, _ = project(x, None, None, o, rgb, stage.W, T(p["K"][j]), A.bg,
                                         (width, height), A.eps, torch.cat((A.x, x), 1), cov=C)
            a = alpha[:, :, 0]
            edge = (a > .5) & (-torch.nn.functional.max_pool2d(-a[None], 3, 1, 1)[0] < .5)
            v, u = torch.where(edge)
            samples = attr[v, u] / a[v, u, None]
            sx, sy, sz = samples[:, :3].T
            keep = (sy >= 95.) & (sy <= 122.) & (sz < -50.) & ((sx-4.).abs() < 38.)
            points = samples[keep].cpu().numpy()
            np.savez(folder / f"{name}-{i}.npz", alpha=u8(a), uv=torch.stack((u, v), 1)[keep].cpu().numpy(),
                     xyz=points[:, :3], position=points[:, 3:])
        print(name, len(p["frame"]), flush=True)
    np.savez(folder / "layout.npz", ids=np.flatnonzero(active), neutral=base[active],
             probe=probe.cpu().numpy(), anchors=np.stack(anchors))


def exposures(out, p, name):
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = deque()
        for j, i in enumerate(p["frame"]):
            queue.append((j, pool.submit(np.load, out / name / f"{i}.npy", allow_pickle=False)))
            if len(queue) >= 4:
                slot, future = queue.popleft()
                yield slot, future.result()
        for slot, future in queue:
            yield slot, future.result()


def evidence(ctx, out):
    """Accumulate per-site normal equations with the adjoint of actual visibility.

    The extra channels act as independent probes for the front-to-back
    compositing weights. Their gradients include occluders, even unchanged
    material outside the calibrated region. The local Hessian uses row sums
    of the positive compositing matrix as a diagonal majorizer.
    """
    stage = VolumetricStage(ctx, graph=True, base=0, fade=False, return_vertices=True, verbose=False)
    with np.load(out / "surface.npz") as arrays:
        jaw = Mandible(arrays, stage.device)
    A = stage.A
    idx = jaw.ids
    if not torch.allclose(A.x[idx], jaw.neutral, atol=1.e-4, rtol=0):
        raise ValueError("Surface and actor material ordering differ")
    moments = torch.zeros((len(idx), 13, 13), device=stage.device)
    rhs = torch.zeros((len(idx), 13, 3), device=stage.device)
    tag = torch.zeros((len(A.x), 4), device=stage.device, requires_grad=True)
    for name in SHOTS:
        p = plan(out, name)
        weight = .91 if name in SHOTS[:2] else .74 if name.startswith("held-") else .26
        for j, image in exposures(out, p, name):
            field = _field(stage, p, j)
            z = jaw.estimate(stage.cached[-1])
            x, C, o, c = jaw.transport(field, z)
            h, w = image.shape[:2]
            rgb, a, layers, _ = project(x, None, None, o, c, stage.W, T(p["K"][j]), A.bg,
                                         (w, h), A.eps, tag, cov=C)
            with torch.no_grad():
                raw = T(image)/255.
                diff = raw[:, :, :3] - rgb - (1.-a) * (T(p["color"][j]) - A.bg)
                skin = smooth((raw[:, :, 0] - raw[:, :, 2] - .043) / .068)
                inside = smooth((1.-raw[:, :, 3]-.72)/.27) * smooth((a[:, :, 0]-.77)/.21)
                scale = inside * skin * raw[:, :, 4] / (1. + (diff.abs().mean(-1)/.24)**2)
                signal = torch.cat((scale[:, :, None], scale[:, :, None]*diff), 2)
            m = torch.autograd.grad(layers, tag, signal.contiguous())[0][idx]
            phi = radiance_basis(stage.W, z, c[idx])
            t = weight * phi[:, :, None]
            moments.addcmul_(t, m[:, None, :1] * phi[:, None, :])
            rhs.addcmul_(t, m[:, None, 1:])
        print(name, len(p["frame"]), flush=True)
    if not torch.isfinite(moments).all() or not torch.isfinite(rhs).all() or moments[:, 0, 0].sum() <= 0:
        raise ValueError("Invalid photometric evidence")
    np.savez(out / "evidence.npz", moments=moments.cpu().numpy(), rhs=rhs.cpu().numpy())

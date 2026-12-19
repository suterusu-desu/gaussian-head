"""Visibility-weighted, luminance-preserving hair SH fit from neutral training views."""

from __future__ import annotations

import math
from hashlib import sha256

import torch
from scipy.spatial import cKDTree

from ..volumetric.context import file_sha256
from ..volumetric.material import install_hair_sh
from ..volumetric.raster import C0 as DC
from ..volumetric.raster import project


def basis(d):
    x, y, z = d.unbind(-1)
    result = torch.empty((*x.shape, 16), device=d.device, dtype=d.dtype)
    result[..., 0] = DC
    result[..., 1] = -0.48860251190292 * y
    result[..., 2] = 0.48860251190292 * z
    result[..., 3] = -0.48860251190292 * x
    c = x * x - y * y
    s = 2 * x * y
    q = z * z
    result[..., 4] = 0.5462742152960395 * s
    result[..., 5] = -1.092548430592079 * z * y
    result[..., 6] = 0.9461746957575601 * q - 0.3153915652525201
    result[..., 7] = -1.092548430592079 * z * x
    result[..., 8] = 0.5462742152960395 * c
    result[..., 9] = -0.5900435899266435 * (x * s + y * c)
    result[..., 10] = 1.445305721320277 * z * s
    result[..., 11] = (-2.285228997322329 * q + 0.4570457994644658) * y
    result[..., 12] = z * (1.865881662950577 * q - 1.119528997770346)
    result[..., 13] = (-2.285228997322329 * q + 0.4570457994644658) * x
    result[..., 14] = 1.445305721320277 * z * c
    result[..., 15] = -0.5900435899266435 * (x * c - y * s)
    return result


def _gate(coeff):
    axis = coeff[:, :, 1] - 0.4 * coeff[:, :, 0] - 0.6 * coeff[:, :, 2]
    amp = axis.norm(dim=1) / math.sqrt(4 * math.pi)
    s = ((amp - 0.09) / 0.05).clamp(0.0, 1.0)
    return s.square() * (3.0 - 2.0 * s)


def _project_chroma(coeff, directions, visibility, observed):
    """Damp unsupported chroma harmonics while keeping observed directions anchored."""
    area, p, q = observed.unbind(1)
    green = coeff[:, :, 1] - 0.4 * coeff[:, :, 0] - 0.6 * coeff[:, :, 2]
    warm = coeff[:, :, 0] - coeff[:, :, 2]
    residual = torch.stack((green, warm), dim=-1)
    residual[:, 0, 0] -= ((-0.4 * p - 0.6 * q) / area.clamp_min(0.05)).clamp(-0.05, 0.04) / DC
    residual[:, 0, 1] -= ((p - q) / area.clamp_min(0.05)).clamp(-0.055, 0.38) / DC
    Y = basis(directions)
    gram = Y.transpose(1, 2) @ (Y * visibility[:, :, None])
    ridge = 0.001 * visibility.sum(1) + 128.0
    gram.diagonal(dim1=1, dim2=2).add_(ridge[:, None])
    delta = torch.linalg.solve(gram, ridge[:, None, None] * residual)
    s = 0.299 + 0.4 * 0.587
    opponent = coeff.new_tensor([[0.587, -0.413, 0.587], [s - 1.0, s - 0.4, s]])
    return coeff + _gate(coeff)[:, None, None] * (delta @ opponent)


def _seam(x, fixed_ids, mobile_ids):
    """Restrict the fit to the hair/skin interface, with a 6 mm smooth transition."""
    tree = cKDTree(x[mobile_ids].detach().cpu().numpy())
    dist = tree.query(x[fixed_ids].detach().cpu().numpy(), workers=2, distance_upper_bound=16.0)[0]
    t = ((16.0 - x.new_tensor(dist)) / 6.0).clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


@torch.no_grad()
def hair(net, cap, observation):
    if net.fmt.get("hair_sh"):
        return {"hair_sh": net.fmt["hair_sh"]}
    A = net.A
    all_ids = A.hair
    B = torch.cat(((A.c[all_ids] / DC)[:, None], A.H[all_ids]), dim=1)
    selected = _gate(B) > 0
    taper = _seam(A.x, all_ids[selected], A.face)
    keep = taper > 0
    ids = all_ids[selected][keep]
    if not len(ids):
        return {}
    seq = cap.sequence
    indices = seq.split.neutral_train()
    visibility = A.x.new_empty((len(indices), len(ids)), dtype=torch.float16)
    chroma = A.x.new_zeros((len(ids), 3))
    cameras = []
    for j, i in enumerate(indices):
        field, _, w, k, _, source = observation(seq.size + int(i))
        x, cov, o, c = field
        cameras.append(-w[:3, :3].T @ w[:3, 3])
        target = torch.tensor(source, device=x.device, dtype=x.dtype) / 255.0
        r, g, b = target.unbind(-1)
        # Differentiate only through compositing. These are the true per-Gaussian
        # area and two visible, opacity-weighted chroma sums over the image.
        with torch.enable_grad():
            rgb = c.detach().requires_grad_(True)
            pred = project(x, None, None, o, rgb, w, k, A.bg, 720, A.eps, cov=cov)[0]
            weights = torch.stack([torch.ones_like(r), r - g, b - g], 2)
            grad = torch.autograd.grad(pred, rgb, weights)[0][ids]
        visibility[j] = grad[:, 0].half()
        chroma += grad
    if not visibility.isfinite().all() or (visibility < 0).any():
        raise ValueError("Bad hair visibility weights")
    camera = torch.stack(cameras)
    C = B[selected][keep]
    blocks = []
    for idx in torch.arange(len(ids), device=ids.device).split(256):
        dirs = torch.nn.functional.normalize(A.x[ids[idx], None] - camera[None], dim=-1)
        blocks.append(_project_chroma(C[idx], dirs, visibility[:, idx].T.to(C), chroma[idx]))
    fitted = C + taper[keep, None, None] * (torch.cat(blocks) - C)
    patch = {"sh_ids": ids, "sh_dc": (fitted[:, 0] * DC).contiguous(), "sh_lobes": fitted[:, 1:].contiguous()}
    digest = sha256()
    for tensor in patch.values():
        digest.update(tensor.cpu().numpy())
    settings = {"count": len(ids), "source_hash": file_sha256(A.rest_path), "patch_hash": digest.hexdigest()}
    install_hair_sh(net, settings, patch)
    print("Hair SH support", len(ids), "Gaussians", len(indices), "views", flush=True)
    return {"hair_sh": settings}

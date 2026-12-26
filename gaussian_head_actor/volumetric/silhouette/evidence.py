# SPDX-License-Identifier: MIT
"""Find opaque artifacts under oblique views of a captured Gaussian volume.

A sheet of near-coplanar, overlapping splats can be opaque edge-on even
though every original photograph sees through it. A conventional color
gradient then reaches only the first few contributors. Distribute excess
optical depth across the actual intersections of the rasterized ellipses,
and separately measure how much each splat supports other photographs.
Neither a hair label nor a crop is used to identify conflicting pixels.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..base_rig import quat_to_rotmat
from ..raster import ensure_gsplat


class Evidence(NamedTuple):
    """Sum over training cameras, in original unfiltered field order."""

    support: torch.Tensor
    peak_support: torch.Tensor
    debt: torch.Tensor
    distant_debt: torch.Tensor
    views: torch.Tensor
    distant_views: torch.Tensor


def transmission(photo, target, plate, background):
    """Infer the unobstructed fraction from two composites of the same subject."""
    direction = plate - background
    delta = photo - target
    tr = (delta * direction).sum(-1) / direction.square().sum().clamp_min(0.05)
    chroma = (delta - tr[..., None] * direction).abs().amax(-1)
    return tr.clamp(0.0, 1.0), 1.0 / (1.0 + (chroma / 0.06).square())


def optical_excess(alpha, pixel, tr):
    """Attribute excess optical depth in proportion to each intersection.

    If tau_i = -log(1-a_i), then sum(tau_i) = -log(T). This remains
    additive even at high coverage and is independent of sorting order.
    Allow for uncertainty in paired-plate transmission near a thin strand.
    """
    mass = -torch.log1p(-alpha.clamp(0.0, 0.999))
    total = tr.new_zeros(tr.numel()).scatter_add_(0, pixel, mass)
    upper = -(tr.flatten()[pixel] - 0.08).clamp(0.05, 1.0).log()
    excess = mass * (1.0 - upper / total[pixel].clamp_min(0.02)).clamp(0.0, 1.0)
    return excess, -torch.expm1(-total.view_as(tr))


def _intersections(meta, eligible):
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range

    height, width = eligible.shape
    gauss, pixel, _ = rasterize_to_indices_in_range(
        0, 100000, eligible[None].float(), meta["means2d"], meta["conics"], meta["opacities"],
        width, height, meta["tile_size"], meta["isect_offsets"], meta["flatten_ids"],
    )
    gauss, pixel = gauss.long(), pixel.long()
    mu = meta["means2d"][0, gauss]
    q = meta["conics"][0, gauss]
    dx = mu[:, 0] - (pixel % width + 0.5)
    dy = mu[:, 1] - (pixel // width + 0.5)
    energy = 0.5 * (q[:, 0] * dx.square() + q[:, 2] * dy.square()) + q[:, 1] * dx * dy
    return gauss, pixel, meta["opacities"][0, gauss] * torch.exp(-energy)


def measure(x, q, s, o, eps, cameras, lenses, background, backing, targets, ids):
    """Measure visible support and through-density conflicts at every training camera."""
    raster, _ = ensure_gsplat()
    # Color derivatives are exact per-splat visible ray weights.
    features = o.new_zeros((len(x), 3), requires_grad=True)
    result = Evidence(*(torch.zeros_like(o) for _ in Evidence._fields))
    check = o.new_zeros(())
    for i in ids:
        row = backing.indices[int(i)]
        photo, target = backing.frames[row].float() / 255.0, targets[row].float() / 255.0
        tr, trust = transmission(photo, target, backing.colors[row], background)
        height, width = tr.shape
        image, alpha, meta = raster(
            x, q, s, o, features, cameras[i:i+1], lenses[i:i+1], width, height,
            packed=False, eps2d=eps, near_plane=1.0, far_plane=5000.0,
        )
        opacity = alpha.detach()[0, ..., 0]
        excess = (opacity + tr - 1.0).clamp_min(0.0)
        # A second estimate protects an edge if even one nearby ray is opaque.
        nearby = -F.max_pool2d(-tr[None], 5, 1, 2)[0]
        distant = (opacity + 0.25 * tr + 0.75 * nearby - 1.0).clamp_min(0.0)
        good = trust * (1.0 - tr - excess).clamp_min(0.0)
        support = torch.autograd.grad(image, features, good[None, ..., None].expand_as(image).contiguous())[0][:, 0]
        result.support.add_(support)
        torch.maximum(result.peak_support, support, out=result.peak_support)

        with torch.no_grad():
            eligible = (excess > 0.12) & (tr > 0.22) & (trust > 0.4)
            gi, pix, incidence = _intersections(meta, eligible)
            spill, replay = optical_excess(incidence, pix, tr)
            check = torch.maximum(check, ((replay - opacity).abs() * eligible).amax())
            weight = spill * trust.flatten()[pix]
            loss = torch.stack([weight * excess.flatten()[pix], weight * distant.flatten()[pix]], dim=-1)
            sums = o.new_zeros((len(x), 2)).index_add_(0, gi, loss)
            observed = sums > 0.10 * o[:, None].clamp_min(0.01)
            result.debt.add_(sums[:, 0])
            result.distant_debt.add_(sums[:, 1])
            result.views.add_(observed[:, 0])
            result.distant_views.add_(observed[:, 1])
    if not check.isfinite() or check > 0.002:
        raise ValueError("Optical-depth replay disagrees with the live Gaussian rasterizer")
    if not all(a.isfinite().all() for a in result):
        raise ValueError("Nonfinite optical-depth evidence")
    return result


def sheet_strength(q, s, cameras):
    """Broad, nearly planar support aligned with the orbit plane.

    Two short axes denote a line or wisp. Those do not have the telltale
    large sheet aspect ratio, even if their normals happen to align.
    """
    if cameras.ndim != 3 or cameras.shape[1:] != (4, 4) or len(cameras) == 0:
        raise ValueError("Expected calibrated camera matrices")
    axis = F.normalize(cameras[:, 1, :3].median(dim=0).values, dim=0)
    rot = quat_to_rotmat(q)
    normal = torch.gather(rot, 2, s.argmin(1)[:, None, None].expand(-1, 3, 1)).squeeze(-1)
    alignment = (normal * axis).sum(1).abs()
    sizes = s.sort(1).values
    broad = ((sizes[:, 1] / sizes[:, 0].clamp_min(1e-6) - 3.0) / 7.0).clamp(0.0, 1.0)
    flat = ((0.050 - sizes[:, 0]) / 0.025).clamp(0.0, 1.0)
    return ((alignment - 0.90) / 0.079).clamp(0.0, 1.0) * broad * flat



def ratio(evidence: Evidence):
    return (evidence.debt + 2.0 * evidence.distant_debt) / (
        evidence.support + 0.45 * evidence.peak_support + 0.005
    )


def sheet_model(q, s, cameras, free, evidence: Evidence):
    """Estimate fractional confidence and inverse axes for edge-on area correction."""
    views = ((evidence.views - 2.0) / 8.0).clamp(0.0, 1.0)
    distant = ((evidence.distant_views - 1.0) / 5.0).clamp(0.0, 1.0)
    z = (sheet_strength(q, s, cameras) * ratio(evidence) * (views * distant) / 0.145).clamp(0.0, 10.0)
    idx = torch.nonzero(free & (z > 0.12)).flatten()
    strength = 1.0 - 1.0 / (1.0 + z[idx].pow(7))
    widths = s[idx]
    normalizer = widths.amin(1, keepdim=True) / widths.clamp_min(1e-7)
    inverse = normalizer[:, :, None] * quat_to_rotmat(q[idx]).transpose(1, 2)
    return idx, inverse.contiguous(), strength

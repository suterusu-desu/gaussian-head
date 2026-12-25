"""Sign-free agreement between the normal axes of neighboring surface splats.

A flat splat looks the same from both sides, so the sign of its normal carries
no information. Averaging signed normals cancels them across thin folds such as
the ear. The projector n n^T has no sign, and its weighted sum over neighbors
always has a well defined principal axis.

Implemented from the published equations of PNFSurf (arXiv:2612.24706).
"""

from __future__ import annotations

import numpy as np
import torch


def principal_axis(projectors, squarings=7):
    """Unit eigenvector of the largest eigenvalue of each positive 3x3 matrix, by repeated squaring."""
    p = projectors
    for _ in range(squarings):
        p = p / p.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1.0e-20)
        p = p @ p
    column = p.diagonal(dim1=-2, dim2=-1).argmax(-1)
    axis = p.gather(-1, column[..., None, None].expand(*p.shape[:-1], 1))[..., 0]
    return torch.nn.functional.normalize(axis, dim=-1)


def camera_visibility(geometry, W, K, size, rasterize, *, eps=0.15, floor=0.05):
    """Which cameras each splat contributes at least `floor` pixels to, after occlusion (N, V)."""
    x, q, s, o = (t.detach() for t in geometry)
    seen = []
    for w, k in zip(W, K, strict=True):
        # The blending weight is the gradient of a channel that is zero everywhere.
        probe = torch.zeros((len(x), 1), device=x.device, requires_grad=True)
        with torch.enable_grad():
            image = rasterize(
                x,
                q,
                s,
                o,
                probe,
                w[None],
                k[None],
                size,
                size,
                packed=False,
                eps2d=eps,
                near_plane=1.0,
                far_plane=5000.0,
            )[0]
            seen.append(torch.autograd.grad(image.sum(), probe)[0][:, 0] > floor)
    return torch.stack(seen, 1)


@torch.no_grad()
def neighbor_graph(points, normals, opacity, seen, *, neighbors=8, part=None):
    """Edges between nearby splats that look alike, and that the same cameras see.

    `seen` marks which cameras observe each splat (N, V). Two sides of a fold are
    close in space but share no camera, so nothing ties them together.
    """
    from scipy.spatial import cKDTree

    p = points.detach().cpu().numpy()
    distance, near = cKDTree(p).query(p, neighbors + 1)
    i = np.repeat(np.arange(len(p)), neighbors)
    j, d = near[:, 1:].reshape(-1), distance[:, 1:].reshape(-1)
    pair = np.unique(np.sort(np.stack((i, j), 1), axis=1), axis=0, return_index=True)
    i, j = (torch.as_tensor(v, device=points.device) for v in pair[0].T)
    d = torch.as_tensor(d[pair[1]], device=points.device, dtype=points.dtype)
    spacing = torch.as_tensor(
        distance[:, 1:].mean(1), device=points.device, dtype=points.dtype
    )
    seen = seen.to(points.dtype)
    shared = (seen[i] * seen[j]).sum(1) / (
        seen[i].sum(1) * seen[j].sum(1)
    ).sqrt().clamp_min(1.0)
    weight = torch.exp(-0.5 * d.square() / (spacing[i] * spacing[j]).clamp_min(1.0e-12))
    weight = (
        weight
        * (normals[i] * normals[j]).sum(1).square()
        * (opacity[i] * opacity[j]).sqrt()
        * shared
    )
    if part is not None:
        weight = weight * (part[i] == part[j])
    live = weight > 1.0e-4
    i, j, weight = i[live], j[live], weight[live]
    # Both directions of every edge, so that each splat gathers all its neighbors.
    return torch.cat((i, j)), torch.cat((j, i)), torch.cat((weight, weight))


def axis_loss(points, normals, graph, *, tangent=0.25):
    """Turn each normal toward its neighborhood's axis, and lay its neighbors in its plane."""
    i, j, weight = graph
    n = len(points)
    if not len(i):
        return normals.sum() * 0.0
    with torch.no_grad():
        other = normals[j]
        total = torch.zeros(
            n, 3, 3, device=points.device, dtype=points.dtype
        ).index_add_(
            0, i, weight[:, None, None] * other[:, :, None] * other[:, None, :]
        )
        mass = torch.zeros(n, device=points.device, dtype=points.dtype).index_add_(
            0, i, weight
        )
        axis = principal_axis(total / mass.clamp_min(1.0e-9)[:, None, None])
        # A neighborhood without a preferred direction should not steer anything.
        trust = mass * torch.einsum(
            "ni,nij,nj->n", axis, total / mass.clamp_min(1.0e-9)[:, None, None], axis
        )
        gap = (points[i] - points[j]).square().sum(1)
        scale = (weight * gap).sum() / weight.sum()
    turn = (
        trust * (1.0 - (normals * axis).sum(1).square())
    ).sum() / trust.sum().clamp_min(1.0e-9)
    lift = ((points[i] - points[j]) * axis[i]).sum(1).square() / scale.clamp_min(
        1.0e-12
    )
    return turn + tangent * (weight * lift).sum() / weight.sum()

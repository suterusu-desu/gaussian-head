"""Shading frames that ride on the mesh, and the kind of tissue of each splat."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ..base_rig import (
    PART_CORNEA,
    PART_EYE_INNER,
    PART_HAIR,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_LIP_LOWER,
    PART_LIP_UPPER,
    PART_MOUTH_SOCK,
    PART_SKIN,
    PART_TEETH_LOWER,
    PART_TEETH_UPPER,
    PART_TONGUE,
)
from ..train.normal_axis import principal_axis
from .material import CORNEA, EAR, EYE, HAIR, LID, LIP, MOUTH, SKIN, TEETH

KIND_OF_PART = {
    PART_SKIN: SKIN,
    PART_HAIR: HAIR,
    PART_LID_UPPER: LID,
    PART_LID_LOWER: LID,
    PART_LIP_UPPER: LIP,
    PART_LIP_LOWER: LIP,
    PART_EYE_INNER: EYE,
    PART_CORNEA: CORNEA,
    PART_MOUTH_SOCK: MOUTH,
    PART_TEETH_UPPER: TEETH,
    PART_TEETH_LOWER: TEETH,
    PART_TONGUE: MOUTH,
}


def vertex_normals(vertices, faces):
    """Unit normals of a posed mesh, weighted by the area of the faces around."""
    a, b, c = vertices[faces].unbind(1)
    area = torch.linalg.cross(b - a, c - a)
    total = torch.zeros_like(vertices)
    for corner in range(3):
        total = total.index_add(0, faces[:, corner], area)
    return F.normalize(total, dim=-1)


def tangent_frames(vertices, faces, corners, bary):
    """The right-handed frame (T, B, N) that the `normal` channel offsets.

    `corners` (N, 3) are the vertices v0, v1, v2 of the triangle of each splat and
    `bary` its weights b0, b1, b2 in it, both from the saved material:

        N = normalize(b0 n0 + b1 n1 + b2 n2)    n: area weighted vertex normals
        T = normalize(e - N dot(N, e))          e = v1 - v0
        B = cross(N, T)

    The shading normal is normalize(N + u T + v B) with (u, v) = `normal`. All of
    it is taken from the posed mesh, so an expression turns the frame. Returned as
    columns, (N, 3, 3).
    """
    corners = corners.long()
    n = (vertex_normals(vertices, faces)[corners] * bary[..., None]).sum(1)
    n = F.normalize(n, dim=-1)
    e = vertices[corners[:, 1]] - vertices[corners[:, 0]]
    t = F.normalize(e - n * (n * e).sum(-1, keepdim=True), dim=-1)
    return torch.stack((t, torch.linalg.cross(n, t), n), -1)


def bend(frame, offset):
    """Shading normals from frames and their (u, v) offsets."""
    t, b, n = frame.unbind(-1)
    return F.normalize(n + offset[:, :1] * t + offset[:, 1:] * b, dim=-1)


def barycentric(points, triangles):
    """Weights of the nearest location in the plane, pulled back into the triangle."""
    a, b, c = triangles.unbind(1)
    e, f, p = b - a, c - a, points - a
    ee, ef, ff = (e * e).sum(1), (e * f).sum(1), (f * f).sum(1)
    pe, pf = (p * e).sum(1), (p * f).sum(1)
    d = (ee * ff - ef * ef).clamp_min(1e-12)
    w = torch.stack(((ff * pe - ef * pf) / d, (ee * pf - ef * pe) / d), 1)
    w = torch.cat((1 - w.sum(1, keepdim=True), w), 1).clamp_min(0)
    return w / w.sum(1, keepdim=True)


def neighbors(points, count):
    """Indices and distances of the nearest points, without the point itself."""
    p = points.detach().cpu().numpy()
    d, j = cKDTree(p).query(p, count + 1, workers=-1)
    return tuple(torch.as_tensor(v[:, 1:], device=points.device) for v in (j, d))


def likelihood(log, use, rounds=3):
    """Log density of colors under a heavy tailed normal fitted to those in `use`."""
    weight = use.to(log)
    for _ in range(rounds):
        middle = (weight[:, None] * log).sum(0) / weight.sum()
        d = log - middle
        spread = (weight[:, None] * d).T @ d / weight.sum()
        spread = spread + 0.01 * torch.eye(3).to(log)
        far = (d @ torch.linalg.inv(spread) * d).sum(1)
        weight = use * 8.0 / (5.0 + far)
    return -4.0 * torch.log1p(far / 5.0) - 0.5 * torch.logdet(spread)


def tissue(part, points, triangles, seen, shown, ear, wisp, *, reach=6.0):
    """Kind of tissue of each splat.

    The rig gives ears the hair part, and every splat kept from the free cloud too,
    ears and neck included. The dark fringe carries the skin part. For all of these
    decide by color: is it more likely among the splats of the face, or among those
    that float away from the mesh as hair does? `seen` is the color of the pictures
    where a splat shows and `shown` how much it shows there. The color of the splat
    itself says little, because many of them blend in every pixel. Real ears and
    necks stand off the mesh, so distance beyond `reach` mm only counts against
    flesh. Neighbors settle what is hidden or undecided. Flesh on an ear triangle
    is ear, the rest is skin.
    """
    kind = torch.full_like(part, HAIR)
    for source, target in KIND_OF_PART.items():
        kind[part == source] = target
    doubt = (part == PART_HAIR) | wisp
    bary = barycentric(points, triangles)
    away = (points - (triangles * bary[..., None]).sum(1)).norm(dim=1)
    log, shown = torch.log(seen.clamp_min(0.004)), shown > 1.0
    face, loose = (part == PART_SKIN) & ~wisp & shown, doubt & shown & (away > reach)
    if face.any() and loose.any():
        skin = likelihood(log, face) - (away - reach).clamp_min(0.0) / 4.0
        hair = loose
        for _ in range(4):
            odds = (skin - likelihood(log, hair)).clamp(-6.0, 6.0)
            hair = loose & (odds < 0)
            if not hair.any():
                hair = loose
                break
        odds = torch.where(shown, odds, 0.0)
        ids = torch.nonzero(doubt)[:, 0]
        if len(ids) > 12:
            near = neighbors(points[ids], 12)[0]
            odds[ids] = odds[ids] + odds[ids][near].mean(1)
        flesh = doubt & (odds > 0)
        kind[doubt] = HAIR
        kind[flesh] = torch.where(ear[flesh], EAR, SKIN)
    return kind


def measured_offsets(points, axis, opacity, kind, frame, *, radius=1.5, limit=0.35):
    """Tangent offsets of the normal that the fitted splats show around each point.

    The mesh is smoother than the photographed face. Flat splats have a reliable
    axis but no reliable sign, so average the projectors of a neighborhood and take
    the sign from the mesh. What remains still differs by some ten degrees from one
    splat to the next, which a lamp from the side turns into dark blotches, so
    average the offsets once more over twice that radius.
    """
    near, distance = neighbors(points, 64)
    weight = torch.exp(-0.5 * (distance / radius).square()).to(points)
    weight = weight * opacity[near] * (kind[near] == kind[:, None])
    total = 0.2 * axis[:, :, None] * axis[:, None, :]
    for k in range(near.shape[1]):
        a = axis[near[:, k]]
        total = total + weight[:, k, None, None] * a[:, :, None] * a[:, None, :]
    local = torch.einsum("nji,nj->ni", frame, principal_axis(total))
    local = local * torch.where(local[:, 2:] < 0, -1.0, 1.0)
    offset = local[:, :2] / local[:, 2:].clamp_min(0.3)
    offset = offset * (limit / offset.norm(dim=1, keepdim=True).clamp_min(limit))
    weight = torch.exp(-0.125 * (distance / radius).square()).to(points)
    weight = (weight * (kind[near] == kind[:, None]))[..., None]
    return (offset + (weight * offset[near]).sum(1)) / (1.0 + weight.sum(1))


def surface_edges(points, kind, count=6):
    """Pairs of near splats of one kind, weighted by how close they lie."""
    near, distance = neighbors(points, count)
    i = torch.arange(len(points), device=points.device)[:, None].expand_as(near)
    spacing = distance.mean(1, keepdim=True).clamp_min(1e-6)
    weight = torch.exp(-0.5 * (distance / spacing).square()).to(points)
    keep = (kind[near] == kind[:, None]) & (i < near)
    return i[keep], near[keep], weight[keep]


def patches(points, kind, size=15.0):
    """Number of the coarse cell of tissue that each splat belongs to."""
    cell = torch.cat((torch.floor(points / size).long(), kind[:, None].long()), 1)
    return torch.unique(cell, dim=0, return_inverse=True)[1]


def longest_axis(rotation, scales):
    """Direction of a strand: the long axis of its splat."""
    k = scales.argmax(1)[:, None, None].expand(-1, 3, 1)
    return rotation.gather(2, k)[..., 0]


def flattest_axis(rotation, scales):
    k = scales.argmin(1)[:, None, None].expand(-1, 3, 1)
    return rotation.gather(2, k)[..., 0]


def sunken(middle, normal, points, *, count=64, reach=15.0):
    """How far tissue lies below the mesh around each triangle, in mm.

    A real neck can be thinner than that of the rig. What must stay under the skin
    has to start from here and not from the mesh.
    """
    tree = cKDTree(points.detach().cpu().numpy())
    distance, near = tree.query(
        middle.detach().cpu().numpy(), count, distance_upper_bound=reach, workers=-1
    )
    found = torch.as_tensor(np.isfinite(distance), device=points.device)
    near = torch.as_tensor(np.where(np.isfinite(distance), near, 0)).to(points.device)
    below = ((middle[:, None] - points[near]) * normal[:, None]).sum(2)
    below = torch.where(found, below, 0.0)
    return below.quantile(0.98, dim=1).clamp_min(0.0)


def rise(points, normal, shown, *, count=96, side=2.0, most=8.0):
    """Way from each splat up to the surface that the cameras see, in mm.

    Splats of the free cloud are almost clear and lie several mm deep, on the neck
    above all. The pictures blend that whole layer. Light has to reach it as one
    surface, or its lower half stays in the shadow of the upper one.
    """
    near, found = neighbors(points, count)[0], []
    for i in torch.arange(len(points), device=points.device).split(50_000):
        way = points[near[i]] - points[i, None]
        up = (way * normal[i, None]).sum(2)
        across = (way - up[..., None] * normal[i, None]).square().sum(2)
        weight = shown[near[i]] * torch.exp(-0.5 * across / side**2)
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-6)
        mean = (weight * up).sum(1)
        spread = (weight * (up - mean[:, None]).square()).sum(1).sqrt()
        found.append((mean + spread).clamp(0.0, most))
    return torch.cat(found)


def nearest_faces(points, centers, allowed):
    """For each point the nearest triangle among `allowed` ones."""
    allowed = np.asarray(allowed)
    j = cKDTree(centers[allowed]).query(points, workers=-1)[1]
    return allowed[j]

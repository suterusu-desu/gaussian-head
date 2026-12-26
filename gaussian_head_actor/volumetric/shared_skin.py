"""Surface-sampled expression material for refined GNM actors."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def surface_samples(points, spacing=1.55, count=6):
    """Use occupied rest-space cells, with normalized compact interpolation.

    Sampling the actor surface avoids allocating a volume. Store the assignment
    in the checkpoint so nearest-neighbour ties cannot affect playback.
    """
    from scipy.spatial import cKDTree

    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or spacing <= 0:
        raise ValueError("Expected finite 3D samples and positive spacing")
    _, inv = np.unique(np.floor(points / spacing).astype(np.int32), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    nodes = np.stack([np.bincount(inv, weights=k) for k in points.T], 1) / np.bincount(inv)[:, None]
    if len(nodes) <= count:
        raise ValueError("Insufficient skin coverage")
    distance, ids = cKDTree(nodes).query(points, count + 1)
    u = distance[:, :-1] / distance[:, -1:].clip(1.e-6)
    w = (1 - u**2)**2 * np.exp(-.5 * (distance[:, :-1] / (.72 * spacing))**2)
    w[:, 0] += 1.e-7
    return nodes, ids[:, :-1].copy(), (w / w.sum(1, keepdims=True)).astype("f")


def mixture(distances):
    """Positive partition of unity in regional landmark displacement space."""
    scale = distances.topk(min(4, distances.shape[-1]), largest=False).values[..., -1:]
    scores = -3 * distances / scale.clamp_min(.04)
    return torch.softmax(scores.clamp_min(-65), dim=-1)


@torch.no_grad()
def representatives(descriptors, count):
    """Select real poses, starting with the neutral pose, to span each region."""
    if descriptors.ndim != 2 or not 2 <= count <= len(descriptors):
        raise ValueError("Not enough training poses for the requested skin bank")
    # Farthest point sampling followed by a medoid update resists duplicates
    # from long static holds while retaining variation within frequent actions.
    index = torch.zeros((), dtype=torch.long, device=descriptors.device)
    best = descriptors.new_full((len(descriptors),), float("inf"))
    chosen = []
    for _ in range(count):
        chosen.append(index)
        best = torch.minimum(best, (descriptors - descriptors[index]).square().mean(-1))
        index = best.argmax()
    selected = torch.stack(chosen)
    labels = torch.cdist(descriptors, descriptors[selected]).argmin(1)
    for i in range(1, count):
        ids = torch.where(labels == i)[0]
        if len(ids):
            group = descriptors[ids]
            selected[i] = ids[(group - group.mean(0)).square().sum(1).argmin()]
    return selected


class SharedSkin(nn.Module):
    """One smooth material bound to rest skin. Eyes, wet lips and hair bypass it."""

    def __init__(self, net, poses=None, state=None, version=2):
        super().__init__()
        from .response import masks

        A = net.A
        dev = A.x.device
        self.count = 36
        # Indices into the non-hair subset used by transport.
        keep = (A.part[A.face] == 0) & ~A.eye_lids[A.face]
        self.register_buffer("skin", torch.where(keep)[0], persistent=False)
        full = A.face[self.skin]
        self.register_buffer("full", full, persistent=False)
        self.register_buffer("mask", keep, persistent=False)
        A.low_order_H[full] = 0.
        if state is None:
            if poses is None:
                raise ValueError("Training poses required to initialize the shared material")
            nodes, ids, weights = surface_samples(A.cf[self.skin].cpu().numpy())
            anchors = dict(points=torch.as_tensor(nodes, device=dev, dtype=A.x.dtype),
                           ids=torch.as_tensor(ids, device=dev), weights=torch.as_tensor(weights, device=dev))
        else:
            anchors = {key: state["skin_map." + key] for key in ("points", "ids", "weights")}
            if anchors["ids"].shape != (len(self.skin), 6) or anchors["weights"].shape != anchors["ids"].shape:
                raise ValueError("Incompatible skin binding")
        for key, value in anchors.items():
            self.register_buffer(key, value)
        n = len(self.points)
        weights = masks(self.points)
        self.register_buffer("regions", (weights / weights.sum(1, keepdim=True)).T.contiguous(), persistent=False)
        self.register_buffer("warmth", net.warmth.clone(), persistent=False)
        self.looks = nn.Parameter(A.x.new_zeros(4, self.count, n, 2))
        self.angular = nn.Parameter(A.x.new_zeros(5, n, 2))
        self.rig = []
        for i, sel in enumerate(net.control_pts):
            basis = A.r.B_exp.view(383, -1, 3)[:, sel].reshape(383, -1).contiguous()
            self.rig.append(basis)
            if state is None:
                desc = poses @ basis
                bank = desc[representatives(desc, self.count)]
            else:
                bank = state[f"skin_map.bank{i}"]
                if bank.shape != (self.count, basis.shape[1]):
                    raise ValueError("Unexpected skin descriptor shape")
            self.register_buffer(f"bank{i}", bank)
        if version == 2:
            self.bind_support(A)
        net.fmt["shared_skin"] = {"version": version, "nodes": n, "poses_per_region": self.count}

    def bind_support(self, material):
        from .surface_support import RootContact, coverage, fade, rigid_slivers

        self.register_buffer("support", coverage(self.points), persistent=False)
        # A dense child may cross the rigid forehead boundary even when
        # its parent remains mobile. Gate inherited motion at the child.
        self.register_buffer("mobility", fade((material.cf[:, 1:2] + 36.) / 5.), persistent=False)
        self.contact = RootContact(material)
        rejects = rigid_slivers(material.x, material.s, material.c, material.fixed)
        material.opa = material.opa.masked_fill(rejects, 0.)

    def sample(self, values):
        return (values[self.ids] * self.weights[..., None]).sum(1)

    def shade(self, e, W):
        parts = []
        for i, basis in enumerate(self.rig):
            bank = getattr(self, f"bank{i}")
            parts.append(mixture((bank - e @ basis).square().mean(-1)))
        weights = torch.stack(parts)
        # Every regional term and every spatial interpolation is convex.
        color = (weights[:, None] @ self.looks.tanh().flatten(2)).view(4, -1, 2)
        color = (color * self.regions[..., None]).sum(0)
        camera = F.normalize(-(W[:3, :3].T @ W[:3, 3]), dim=0)
        x, y, z = camera.unbind()
        direction = torch.stack((x, y, z + 1., x * y, x.square() - y.square()))
        view = (direction @ self.angular.flatten(1)).view(-1, 2)
        offset = .31 * color + .055 * view.tanh()
        if hasattr(self, "support"):
            offset = offset * self.support
        value = self.sample(offset)
        return value[:, :1] + .48 * value[:, 1:] * self.warmth

    def transport(self, extra, inherit, e, W):
        # Preserve the constant detail in Refined.paint. Remove the inherited
        # motion-dependent size and color on exactly the same support.
        if inherit is not None:
            p, r, size, color = inherit
            if hasattr(self, "mobility"):
                p = p * self.mobility
                r = r * self.mobility
            inherit = (p, r, size.masked_fill(self.mask[:, None], 0.), color.masked_fill(self.mask[:, None], 0.))
        p, r, size, opacity, color = extra
        color = color.index_add(0, self.skin, self.shade(e, W))
        return (p, r, size, opacity, color), inherit


def attach(net, *, poses=None, state=None, version=2):
    if hasattr(net, "skin_map"):
        raise ValueError("A shared skin map is already attached")
    net.skin_map = SharedSkin(net, poses, state, version)
    return net.skin_map

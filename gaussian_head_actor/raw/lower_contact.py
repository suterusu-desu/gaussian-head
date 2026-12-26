"""Anatomical calibration witnesses in the subject's own GNM frame (millimetres)."""

from __future__ import annotations

from gaussian_head_actor.limits import FACE_LIMIT
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from ..volumetric.base_rig import polar_decompose_3x3


def body(net, e):
    """Evaluate just the articulated vertices, retaining gradients to all pose coefficients."""
    r = net.A.r
    raw = torch.cat([e[:, :350].clamp(-FACE_LIMIT, FACE_LIMIT), e[:, 350:382].clamp(-14, 14),
                     e[:, 382:383].clamp(-3.5, 3.5)], 1)
    d = (raw @ r.B_exp).view(len(e), -1, 3)
    offsets = torch.zeros_like(d)
    for k, part in enumerate(net.parts):
        f = torch.cat([(e[:, :383] / net.norm)[:, net.control_slices[k]],
                       d[:, net.control_pts[k]].flatten(1) / (6 if k == 3 else 3.8)], 1)
        m = part.mapper
        z = 1.4 * torch.tanh(m.direct(f) + m.hidden(f) - m.hidden(m.neutral))
        local = (z @ part.offset).reshape(len(e), -1, 3) * part.wv
        offsets = offsets.index_add(1, part.vertices, local)
    offsets = net.disp_scale * offsets.tanh()
    for _ in range(2):
        offsets = torch.lerp(offsets, (offsets[:, net.adj] * net.wt).sum(2), .43)
    v = r.V_rest + d + offsets
    arch = v[:, net.arch]
    centre = arch.mean(1, keepdim=True)
    rotation, _ = polar_decompose_3x3((net.localfit @ (arch - centre)).transpose(1, 2))
    v = v.index_copy(1, net.arch, net.arch_ref @ rotation.transpose(1, 2) + centre)
    return torch.stack([net.articulate(pose)[0] for pose in v])


def measure(net, v):
    """Incisor height/depth, wet opening, width, corner and central/lateral lip heights."""
    r = net.A.r
    jaw = v[:, net.arch]
    centre = jaw.mean(1, keepdim=True)
    rotation = (net.localfit @ (jaw - centre)).transpose(1, 2)
    tip = rotation @ (net.inc0 - net.arch_c) + centre[:, 0]
    u = v[:, r.sticky_up.reshape(5, 19)[2]]
    l = v[:, r.sticky_lo.reshape(5, 19)[2]].flip(1)
    edges = (u + l) * .5
    width = (edges[:, -1, 0] - edges[:, 0, 0]).abs()
    corner = edges[:, [0, -1], 1].mean(1)
    top, bottom = [a[:, 7:12, 1].mean(1) for a in (u, l)]
    left, right = [a[:, [4, 5, 13, 14], 1].mean(1) for a in (u, l)]
    return torch.stack([tip[:, 1], tip[:, 2], bottom - top, width, corner, top, bottom, left, right], 1)


def _bary(n):
    i, j = np.tril_indices(n + 1)
    return np.stack([i - j, j, n - i], 1) / n


def _envelope(mesh, upper):
    """Inner/outer crown radius and support as functions of angle and height."""
    lo, hi = np.full((161, 769), 1e4), np.full((161, 769), -1e4)
    for start in range(0, len(mesh), 512):
        x, y, z = (_bary(28) @ mesh[start:start + 512]).reshape(-1, 3).T
        radius = np.hypot(x - 5, -49 - z)
        i = np.rint((y - 55) * 5).astype(int)
        j = np.rint((np.arctan2(x - 5, -49 - z) + 2.4) * 160).astype(int)
        if np.any((i < 0) | (i >= len(lo)) | (j < 0) | (j >= lo.shape[1])):
            raise ValueError("Dental supports fall outside the canonical GNM crown chart")
        np.minimum.at(lo, (i, j), radius)
        np.maximum.at(hi, (i, j), radius)
    lo, hi = ndimage.minimum_filter(lo, 3), ndimage.maximum_filter(hi, 3)
    outer = (lo < 1e3).astype(float)
    inner = lo.copy()
    for k in range(1, 9):
        if upper:
            inner[:-k] = np.minimum(inner[:-k], lo[k:] + .075 * k)
        else:
            inner[k:] = np.minimum(inner[k:], lo[:-k] + .075 * k)
    support = (inner < 1e3).astype(float)
    blur = lambda x: ndimage.gaussian_filter(x, (1.85, 1.9))
    wi, wo = blur(support), blur(outer)
    return np.stack([blur(inner * support) / wi.clip(1e-6), blur(hi * outer) / wo.clip(1e-6), wi, wo])


class Crown:
    """Prevent a lip passing into enamel or tongue passing through it from the inside."""

    def __init__(self, net):
        self.net = net
        r = net.A.r
        f, g = r.F_np, r.G
        teeth = g["teeth"][f].all(1)
        self.faces = [f[teeth & (r.tri_part_np == k)] for k in (9, 10)]
        if not all(map(len, self.faces)):
            raise ValueError("Missing enamel triangles in subject")
        charts = [_envelope(r.V_rest_np[x], i == 0) for i, x in enumerate(self.faces)]
        self.charts = torch.tensor(np.stack(charts), dtype=torch.float32)
        soft = g["tongue"] | g["upper_lip"] | g["lower_lip"]
        self.touch = np.flatnonzero(soft)
        self.inside = torch.from_numpy(g["tongue"][self.touch])
        tri = f[soft[f].any(1)]
        self.vertices, ids = np.unique(tri.ravel(), return_inverse=True)
        self.tri = ids.reshape(-1, 3)
        edges = np.stack([ids.ravel(), np.roll(self.tri, 1, axis=1).ravel()], 1)
        pairs = np.unique(np.sort(edges, axis=1), axis=0)
        tongue = g["tongue"][self.vertices]
        self.pairs = pairs[~tongue[pairs].all(1)]
        self.probe_inside = self._probes(torch.tensor(tongue, dtype=torch.float32)[None, :, None])[0, :, 0] > .5
        lining = torch.tensor(g["mouth_sock"][self.vertices], dtype=torch.float32)
        self.lining = self._probes(lining[None, :, None])[0, :, 0] > .001
        with torch.no_grad():
            v = r.V_rest[None]
            d, w, _ = self.query(v, detailed=True, rest=True)
            self.target = torch.where(w > .001, d - .035, .24).clamp_max(.24)
            d, w, _ = self.query(v)
            self.guard = torch.where(w > .05, d - .02, .3).clamp_max(.3)

    def _probes(self, v):
        return torch.cat([v, v[:, self.pairs].mean(2), v[:, self.tri].mean(2)], 1)

    def query(self, v, *, detailed=False, rest=False):
        n = self.net
        jaw = v[:, n.arch]
        mid = jaw.mean(1, keepdim=True)
        rot = (n.localfit @ (jaw - mid)).transpose(1, 2)
        if detailed:
            p, inside = self._probes(v[:, self.vertices]), self.probe_inside
        else:
            p, inside = v[:, self.touch], self.inside
        q = torch.stack([p if rest else p - n.maxilla, (p - mid) @ rot + n.arch_c])
        x, z = q[..., 0] - 5., -49. - q[..., 2]
        rad = (x.square() + z.square() + 1e-7).sqrt()
        grid = torch.stack([torch.atan2(x, z) / 2.4, (q[..., 1] - 71.) / 16.], -1)
        atlas = F.grid_sample(self.charts, grid, align_corners=True)
        d = torch.where(inside, atlas[:, 0] - rad, rad - atlas[:, 1])
        w = torch.where(inside, atlas[:, 2], atlas[:, 3])
        normal = None
        if not detailed:
            unit = torch.stack([x / rad, torch.zeros_like(rad), -z / rad], -1)
            unit = unit * torch.where(inside[:, None], -1., 1.)
            normal = torch.stack([unit[0], unit[1] @ rot.transpose(1, 2)], 1)
        return d.transpose(0, 1), w.transpose(0, 1), normal

    def violation(self, v):
        d, w, _ = self.query(v, detailed=True)
        z = (self.target - d).relu()
        pressure = (1.9 * torch.tanh(z.square() / ((z + .025) * 1.9)) * w.square()).sum(1)
        lip = ~(self.probe_inside | self.lining)
        scale = ((pressure.masked_fill(~lip, 0.).amax(1, keepdim=True) - .1) / 1.65).clamp(0, 1)
        pressure = pressure * torch.where(self.lining, scale.square() * (3 - 2 * scale), 1.)
        return (pressure.square() * (16000. * lip + 17000. * self.probe_inside)).mean(1)


class Bite:
    """Opposing incisal edge distance volume from this subject's maxillary surface."""

    def __init__(self, net, crown, ds=.155):
        r = net.A.r
        upper = r.V_rest_np[crown.faces[0]] + net.maxilla.detach().numpy()
        origin = upper.min((0, 1)) - [2., .2, 2.]
        end = upper.max((0, 1)) + [2., 3., 2.]
        n, m, p = np.ceil((end - origin) / ds).astype(int) + 1
        self.origin = torch.tensor(origin, dtype=torch.float32)
        self.scale = torch.tensor(2 / (ds * (np.array([n, m, p]) - 1)), dtype=torch.float32)
        profile = np.full((p, n), -1e3)
        for start in range(0, len(upper), 256):
            xyz = (_bary(59) @ upper[start:start + 256]).reshape(-1, 3)
            x, y, z = ((xyz - origin) / ds).T
            np.maximum.at(profile, (np.rint(z).astype(int), np.rint(x).astype(int)), y)
        solid = profile[:, None] > np.arange(m)[None, :, None]
        sdf = ndimage.distance_transform_edt(~solid).astype("f")
        sdf -= ndimage.distance_transform_edt(solid).astype("f")
        self.sdf = torch.from_numpy(ds * ndimage.gaussian_filter(sdf, .68)[None, None])
        self.bary = torch.tensor(_bary(3), dtype=torch.float32)
        self.faces = crown.faces[1]

    def cost(self, v):
        points = (self.bary @ v[:, self.faces]).flatten(1, 2)
        uvw = (points - self.origin) * self.scale - 1.
        value = F.grid_sample(self.sdf, uvw[None, None], align_corners=True, padding_mode="border")
        return (.14 - value[0, 0, 0]).relu().square().sum(1)

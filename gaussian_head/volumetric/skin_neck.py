"""Skin surface detail, brow strain, mandibular jowl/limit/mentalis, cervical/collar, recovery, cast, and auricle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch.nn.functional import normalize

from .raster import T, mv, smooth


# ---------------------------------------------------------------------------
# Surface detail (surface.py)
# ---------------------------------------------------------------------------


def surface_coordinates(x, s, L, Q, view):
    local = mv(Q.transpose(1, 2), view)
    motion = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    grad = (L.square().sum(1).clamp_min(1.0e-10).sqrt() / s.clamp_min(0.001)).log()
    return local, motion, grad


class Surface(nn.Module):
    def __init__(self, A, variant: str = "movable"):
        super().__init__()
        dev = A.x.device
        p = A.part[A.face]
        X = A.cf
        x, y, z = X.unbind(1)
        skin = (p == 0) | (p == 2) | (p == 3) | (p == 4) | (p == 5)
        border = smooth((-z - 7.0) / 21.0) * smooth((142.0 - y) / 25.0) * smooth((81.0 - (x - 4.0).abs()) / 18.0)
        below = smooth((y + 36.0) / 12.0)
        self.variant = variant
        if variant == "movable":
            orbit = smooth((33.0 - (y - 5.0).abs()) / 11.0) * smooth((31.0 - ((x - 4.0).abs() - 29.0).abs()) / 12.0)
            oral = smooth((36.0 - (y - 72.0).abs()) / 14.0) * smooth((49.0 - (x - 5.0).abs()) / 13.0)
            border = border * below * torch.maximum(orbit, oral)
        elif variant == "skin":
            border = border * smooth((y + 69.0) / 12.0)
        else:
            raise ValueError(variant)
        self.ix = (skin & (border > 0.002)).nonzero().flatten()
        self.sel = A.face[self.ix]
        self.g = border[self.ix, None]
        self.m = below[self.ix, None]
        self.x0 = X[self.ix]
        self.s0 = A.uv[self.ix]
        self.iris_rim = A.eye_lids[A.face][self.ix]
        self.dim = len(self.sel)
        self.shading = nn.Parameter(A.x.new_zeros((self.dim, 3)))
        self.adjust = nn.Parameter(A.x.new_zeros((self.dim, 7)))
        self.lobes = nn.Parameter(A.x.new_zeros((self.dim, 5)))
        self.state = nn.Parameter(A.x.new_zeros((self.dim, 4)))
        self.front = T([[0.0, 0.0, -1.0]], device=dev)
        self.span = T([[0.52, 0.52, 0.34]], device=dev)
        self.bend = T([[0.5, 0.25, 0.25]], device=dev)
        self.tone = T([[0.65, 0.1, -0.61]], device=dev)

    def forward(self, x, cov, o, c, W, L, Q):
        q = self.ix
        k = self.sel
        X = x[k]
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = F.normalize(cam - X, dim=-1)
        support = L[q]
        local, d, stretch = surface_coordinates(X - self.x0, self.s0, support, Q[q], view)
        drive = (d / 4.2).tanh() * self.m
        compression = (-stretch[:, :2].mean(1, keepdim=True) * 2.7).tanh() * self.m
        lam = self.state.tanh()
        factor = (1.0 + drive * lam[:, :1] * 0.55) * self.g
        r = self.adjust.tanh() * factor
        delta = r[:, :3] * self.span
        dx = mv(support, delta)
        dx = dx / (1.0 + dx.square().sum(1, keepdim=True) / 0.37**2).sqrt()
        active = support * (0.45 * r[:, None, 3:6]).exp()
        C = active @ active.transpose(1, 2)
        odds = (2.55 * r[:, 6]).exp()
        opacity = o[k] * odds / (1.0 + o[k] * (odds - 1.0))
        diffuse = self.shading.tanh()
        gray = diffuse.mean(1, keepdim=True)
        rgb = 0.30 * gray + 0.124 * (diffuse - gray)
        sh = self.lobes.tanh()
        diff = local - self.front
        directional = (diff * sh[:, :3]).sum(1, keepdim=True) * 0.122
        directional = directional + 0.08 * (
            diff[:, :1] * diff[:, 1:2] * sh[:, 3:4] + (diff[:, :1].square() - diff[:, 1:2].square()) * sh[:, 4:5]
        )
        chroma = 0.051 * self.tone * lam[:, 3:4] * drive
        color = (
            c[k]
            + factor * (rgb + directional)
            + self.g * (0.132 * lam[:, 1:2] * drive + 0.13 * lam[:, 2:3] * compression + chroma)
        ).clamp(0.0, 2.0)
        reg = x.new_zeros(())
        if torch.is_grad_enabled():
            reg = 0.0029 * delta.square().mean() + 0.0018 * r[:, 3:].square().mean()
            reg = reg + 0.00093 * diffuse.square().mean() + 0.0016 * sh.square().mean() + 0.00052 * lam.square().mean()
        return x.index_copy(0, k, X + dx), cov.index_copy(0, k, C), o.index_copy(0, k, opacity), c.index_copy(0, k, color), reg


def install_surface(net, variant: str):
    net.finish = Surface(net.A, variant)
    net.fmt["finish"] = variant
    net.A.record_surface = True
    net.A.finish = net.finish
    return net


# ---------------------------------------------------------------------------
# Brow Strain (strain.py)
# ---------------------------------------------------------------------------


def _strain_step(v: torch.Tensor) -> torch.Tensor:
    z = v.clamp(0.0, 1.0)
    return z.square() * (3.0 - 2.0 * z)


def _strain_knots(X: torch.Tensor) -> torch.Tensor:
    Y, Xg = torch.meshgrid(
        X.new_tensor([-48.0, -42.0, -36.0, -30.0, -24.0]),
        X.new_tensor([-23.0, -14.0, -5.0, 4.0, 13.0, 22.0, 31.0]),
        indexing="ij",
    )
    return torch.stack([Xg, Y], -1).reshape(35, 2)


def _strain_map_basis(X: torch.Tensor, support: torch.Tensor):
    D = X[:, :2, None] - _strain_knots(X).T
    sigma = X.new_tensor([6.4, 4.45])[None, :, None]
    a = F.softmax(-0.5 * (D / sigma).square().sum(1), 1)
    p = -D / sigma.square()
    da = a[:, None, :] * (p - (p * a[:, None, :]).sum(2, keepdim=True))
    x, y = X[:, :2].unbind(1)
    sx = (40.0 - (x - 4.0).abs()) / 13.0
    sy = (22.0 - (y + 36.0).abs()) / 10.0
    wx, wy = _strain_step(sx), _strain_step(sy)

    def derivative(u):
        t = u.clamp(0.0, 1.0)
        return 6.0 * t * (1.0 - t)

    dx = -torch.sign(x - 4.0) / 13.0 * derivative(sx) * wy
    dy = -torch.sign(y + 36.0) / 10.0 * derivative(sy) * wx
    w = (wx * wy)[:, None] * support
    dw = torch.stack([dx, dy], -1)[:, :, None] * support[:, None, :]
    return torch.cat([(w * a)[:, None, :], w[:, None, :] * da + dw * a[:, None, :]], 1), w


class Strain(nn.Module):
    def __init__(self, A, tissue, rank: int = 10):
        super().__init__()
        P = A.x[A.face[tissue.ix]]
        W, S = _strain_map_basis(P, tissue.support)
        chosen = S[:, 0] > 0.002
        self.ids = A.face[tissue.ix[chosen]]
        self.W = W[chosen].reshape(-1, 35).contiguous()
        self.S = S[chosen]
        self.readout = tissue.readout[:200].detach()
        self.unit = P.new_tensor([0.95, 1.12, 0.75])
        self.detail = P.new_tensor([0.16, 0.20, 0.21])
        self.identity = torch.eye(3, device=P.device)
        self.mapper = nn.Sequential(
            nn.Linear(200, 48, bias=False, device=P.device),
            nn.SiLU(),
            nn.Linear(48, rank, bias=False, device=P.device),
        )
        self.spline = nn.Parameter(P.new_zeros(6 + rank, 105))
        self.texture = nn.Parameter(P.new_zeros(6 + rank, len(self.ids) * 9))

    def signal(self, effort: torch.Tensor) -> torch.Tensor:
        v = -(effort @ self.readout)
        z = self.mapper(effort).tanh()
        pos = _strain_step((v - 0.51) / 3.12)
        neg = _strain_step((-v - 0.56) / 2.68)
        active = _strain_step((v.square().sum().clamp_min(1.0e-10).sqrt() - 0.40) / 1.85)
        return torch.cat([pos, neg, 0.7 * active * z])

    def deformation(self, t: torch.Tensor):
        nodes = (t @ self.spline).tanh().view(35, 3) * self.unit
        field = (self.W @ nodes).view(-1, 3, 3)
        grad = field[:, 1:].transpose(1, 2)
        norm = grad.square().sum((1, 2), keepdim=True).clamp_min(0.36).sqrt()
        J = self.identity + F.pad(grad * (0.60 / norm), (0, 1))
        return field[:, 0, :], J, nodes

    def forward(self, x, cov, o, c, effort):
        t = self.signal(effort)
        move, J, nodes = self.deformation(t)
        i = self.ids
        local = (t @ self.texture).view(-1, 9).tanh() * self.S
        delta = local[:, :3] * self.detail
        d = local[:, 3:6]
        shear = local[:, 6]
        a = F.pad(shear[:, None, None], (0, 2, 1, 1))
        R = J + torch.diag_embed(0.17 * d) + 0.13 * a
        P = x[i] + move + delta
        C = R @ cov[i] @ R.transpose(1, 2)
        v = o[i]
        scale = (local[:, 7] * 1.41).exp()
        opacity = v * scale / (1.0 + v * (scale - 1.0))
        color = c[i] * (0.32 * local[:, 8:9]).exp()
        reg = t.new_zeros(())
        if torch.is_grad_enabled():
            grid = nodes.view(5, 7, 3)
            variation = torch.diff(grid, dim=1).square().mean() + torch.diff(grid, dim=0).square().mean()
            reg = 0.0041 * variation + 0.0029 * nodes.square().mean() + 0.0062 * local.square().mean()
            reg = reg + 0.0003 * self.texture.square().mean() + 0.0004 * self.spline.square().mean()
        state = (x.index_copy(0, i, P), cov.index_copy(0, i, C), o.index_copy(0, i, opacity), c.index_copy(0, i, color))
        return state, reg, nodes


def install_strain(net, rank: int = 10):
    net.strain = Strain(net.A, net.tissue, rank)
    net.fmt["strain"] = rank
    return net


# ---------------------------------------------------------------------------
# Mandibular Limit, Mentalis, Jowl (jowl.py, audit/silhouette/{limit,mentalis}.py)
# ---------------------------------------------------------------------------


def jowl_ease(t: torch.Tensor) -> torch.Tensor:
    x = t.clamp(0.0, 1.0)
    return x.square() * (3.0 - 2.0 * x)


def jowl_active(e: torch.Tensor) -> torch.Tensor:
    return jowl_ease(e[200:382].norm() / 5.6)


def _limit_frames(points: torch.Tensor):
    a, b, c = points.unbind(1)
    d = torch.linalg.cross(b - a, c - a)
    area = d.norm(dim=1).clamp_min(1.0e-5)
    return (a + b + c) / 3.0, d / area[:, None], area


class Limit(nn.Module):
    def __init__(self, A, foot: float = 0.98, bias: float = 0.72, thick: float = 0.55, contract: float = 0.70):
        super().__init__()
        self.foot = foot
        self.bias = bias
        self.thick = thick
        self.contract = contract
        x, y, z = A.x.detach().unbind(1)
        m = jowl_ease((y - 87.0) / 18.0) * jowl_ease((-50.0 - z) / 16.0) * jowl_ease((123.0 - y) / 9.0) * jowl_ease((55.0 - (x - 5.0).abs()) / 14.0)
        ix = torch.where((m > 0.0) & (A.part == 0))[0]
        self.register_buffer("ix", ix, persistent=False)
        faces = torch.as_tensor(A.r.F_np, device=x.device, dtype=torch.long)
        self.register_buffer("faces", faces[A.b[ix]], persistent=False)
        r0 = A.s.detach()[ix].square().sum(1).clamp_min(0.005).sqrt()
        self.register_buffer("src", r0, persistent=False)
        self.register_buffer("mask", m[ix], persistent=False)
        self.register_buffer("eye", torch.eye(3, dtype=x.dtype, device=x.device), persistent=False)

    def forward(self, V, x, cov, gate=1.0):
        k = self.ix
        p, s = x[k], cov[k]
        center, n, _ = _limit_frames(V[self.faces])
        radius = s.diagonal(dim1=1, dim2=2).sum(1).clamp_min(1.0e-6).sqrt()
        growth = radius / self.src
        amount = self.mask * jowl_ease((growth - 1.15) / 0.75) * jowl_ease((radius - 1.10) / 1.25) * gate
        ratio = (self.foot * self.src / radius).clamp(max=1.0)
        scale = 1.0 - amount * (1.0 - ratio)
        c = s * scale[:, None, None].square()
        normal = (n[:, None] @ c @ n[:, :, None])[:, 0, 0].clamp_min(1.0e-5).sqrt()
        shrink = amount * (1.0 - (self.thick / normal).clamp(max=1.0))
        G = self.eye - shrink[:, None, None] * (n[:, :, None] * n[:, None, :])
        c = G @ c @ G.transpose(1, 2)
        height = ((p - center) * n).sum(1)
        inward = amount * (self.bias * (1.0 - ratio) + self.contract * (height - 0.55).clamp_min(0.0))
        u = p - inward[:, None] * n
        return x.index_copy(0, k, u), cov.index_copy(0, k, c)


class Mentalis(nn.Module):
    def __init__(self, A, surface_path: Path):
        super().__init__()

        def put(name, v):
            self.register_buffer(name, v, persistent=False)

        with np.load(surface_path, allow_pickle=False) as d:
            for key in ("center", "project", "span"):
                put(key, A.x.new_tensor(d[key]))
        face = A.face
        x, y, z = A.x[face].detach().unbind(1)
        mask = jowl_ease((y - 75.0) / 14.0) * jowl_ease((-z - 53.0) / 14.0) * jowl_ease((122.0 - y) / 9.0) * jowl_ease((43.0 - (x - 5.0).abs()) / 12.0)
        mask = mask * (A.part[face] == 0)
        sel = torch.where(mask > 1.0e-5)[0]
        pos = A.x.detach()[face[sel]].cpu().numpy()
        d_nn, idx = cKDTree(pos).query(pos, k=24, workers=1)
        width = A.s.detach()[face[sel]].amax(1).cpu().numpy()
        w = np.exp(-0.5 * (d_nn / 1.65) ** 2) * np.clip(width[idx], 0.15, 1.5)
        put("neighbor", torch.as_tensor(idx, dtype=torch.long, device=face.device))
        put("weights", A.x.new_tensor(w / w.sum(1, keepdims=True))[:, :, None])
        put("mask", mask[sel, None])
        put("ix", sel)

    def extrapolation(self, e: torch.Tensor) -> torch.Tensor:
        d = e[200:382].clamp(-3.5, 3.5) - self.center
        radius = (d @ self.project).square().sum().clamp_min(1.0e-8).sqrt()
        return jowl_ease((radius - self.span[0]) / (self.span[1] - self.span[0]))

    def forward(self, e: torch.Tensor, dc: torch.Tensor) -> torch.Tensor:
        d = dc[self.ix]
        tangent = (d[self.neighbor] * self.weights).sum(1)
        stable = 0.69 * tangent + 0.055 * torch.tanh((d - tangent) / 0.055)
        w = self.extrapolation(e) * self.mask
        return dc.index_copy(0, self.ix, d + w * (stable - d))


def jowl_region(p: torch.Tensor) -> torch.Tensor:
    x, y, z = p.unbind(-1)
    return jowl_ease((y - 82.0) / 14.0) * jowl_ease((132.0 - y) / 17.0) * jowl_ease((-37.0 - z) / 20.0) * jowl_ease((61.0 - (x - 5.0).abs()) / 18.0)


def jowl_axes(p: torch.Tensor) -> torch.Tensor:
    a, b, c = p.unbind(1)
    t = normalize(b - a, dim=-1, eps=1.0e-6)
    n = normalize(torch.cross(t, c - a, dim=-1), dim=-1, eps=1.0e-6)
    return torch.stack((t, torch.cross(n, t, dim=-1), n), 2)


def jowl_basis(p: torch.Tensor, nodes: np.ndarray, selector=jowl_region, bandwidth: float = 6.0):
    x = p.detach().cpu().numpy()
    dist, near = cKDTree(nodes).query(x, k=16)
    offset = nodes[near] - x[:, None]
    f = np.exp(-0.5 * (dist / bandwidth) ** 2)
    f /= f.sum(1, keepdims=True)
    d = offset / (bandwidth**2)
    grad = f[:, :, None] * (d - (f[:, :, None] * d).sum(1, keepdims=True))
    delta = np.eye(3) * 0.002
    xx = torch.from_numpy(x.astype(np.float64))
    a = selector(xx).numpy()
    v = xx[:, None, :]
    b = torch.as_tensor(delta)
    da = ((selector(v + b) - selector(v - b)) / 0.004).numpy()
    G = a[:, None, None] * grad + da[:, None, :] * f[:, :, None]
    B = np.concatenate([(a[:, None] * f)[:, :, None], G], axis=2)
    assert np.max(abs(B[:, :, 0].sum(1) - a)) < 1.0e-6
    return torch.as_tensor(near, dtype=torch.long, device=p.device), p.new_tensor(B.transpose(0, 2, 1)).contiguous()


class Jowl(nn.Module):
    def __init__(self, A, rank: int = 12):
        super().__init__()

        def put(k, t):
            self.register_buffer(k, t, persistent=False)
            return t

        raw = A.x.detach()
        ids = put("ids", torch.where((jowl_region(raw) > 1.0e-6) & (A.part == 0))[0])
        p = raw[ids]
        xyz = p.cpu().numpy().astype(np.float64)
        knots = 8.0 * np.unique(np.round(xyz / 8.0), axis=0)
        near, B = jowl_basis(p, knots)
        put("near", near)
        put("B", B)
        put("mask", B[:, 0].sum(1))
        put("knots", p.new_tensor(knots))
        _, d = cKDTree(knots).query(knots, k=8)
        put("edge", torch.as_tensor(d[:, 1:], device=p.device))
        faces = torch.as_tensor(A.r.F_np, device=p.device, dtype=torch.long)[A.b[ids]]
        tri, eid = torch.unique(faces, dim=0, return_inverse=True)
        put("tri", tri)
        put("eid", eid)
        rest = A.r.V_rest.detach()
        put("t0", jowl_axes(rest[tri]))
        put("I", torch.eye(3, dtype=p.dtype, device=p.device))
        g = A.r.G
        dom = ((jowl_region(rest) > 0.2) | ((rest[:, 1] > 66.0) & (rest[:, 1] < 90.0) & (rest[:, 2] < -64.0))) & torch.as_tensor(
            g["skin_exterior"], device=p.device
        )
        lower = torch.where(torch.as_tensor(g["lower_teeth_and_gums"], device=p.device))[0]
        probes = torch.cat([torch.where(dom)[0][::26], lower[::43]])
        put("anchors", probes)
        put("ref", rest[probes])
        self.map = nn.Sequential(nn.Linear(3 * len(probes), 64, device=p.device), nn.SiLU(), nn.Linear(64, rank, bias=False, device=p.device))
        self.kernel = nn.Parameter(p.new_zeros(rank + 1, len(knots) * 6))
        self.local = nn.Parameter(p.new_zeros(len(p), 4))
        put("white", p.new_tensor([[0.63, -0.06, -0.56]]))
        self.rank = rank

    def law(self, V):
        d = ((V[self.anchors] - self.ref) / 13.0).flatten()
        z = self.map(torch.stack((d, torch.zeros_like(d))))
        z = (z[0] - z[1]).tanh()
        code = torch.cat([z.new_ones(1), z])
        return (code @ self.kernel).reshape(-1, 6).tanh(), z

    def forward(self, V, x, cov, o, c, regularize: bool = False, gate=1.0):
        k = self.ids
        a, z = self.law(V)
        u = (self.B @ a[self.near]) * gate
        amp = 3.25
        shift = amp * u[:, 0, :3]
        grad = amp * u[:, 1:, :3].transpose(1, 2)
        Q = self.t0 @ jowl_axes(V[self.tri]).transpose(1, 2)
        G = grad @ Q[self.eid]
        size = G.square().sum((1, 2)).clamp_min(1.0e-9).sqrt()
        J = self.I + G * (0.58 / size).clamp(max=1.0)[:, None, None]
        s = J @ cov[k] @ J.transpose(1, 2)
        light = u[:, 0, 3:]
        local = self.local.tanh() * self.mask[:, None] * gate
        rgb = c[k] + 0.153 * light[:, 1:2] + 0.076 * light[:, 2:] * self.white + 0.078 * local[:, :3]
        density = (light[:, 0] * 1.36 + local[:, 3] * 0.74).exp()
        alpha = o[k].view(-1)
        alpha = alpha * density / (1.0 + alpha * (density - 1.0))
        result = (
            x.index_copy(0, k, x[k] + shift),
            cov.index_copy(0, k, s),
            o.index_copy(0, k, alpha.reshape_as(o[k])),
            c.index_copy(0, k, rgb),
        )
        if not regularize:
            return result
        lap = (a[:, None] - a[self.edge]).square().mean()
        bending = size.square().mean() + 4.0 * (size - 0.36).clamp_min(0.0).square().mean()
        reg = (
            0.012 * bending
            + 0.005 * lap
            + 0.0013 * a.square().mean()
            + 0.00008 * z.square().mean()
            + 0.0041 * local.square().mean()
            + 0.00014 * shift.square().mean()
        )
        return result, reg, (shift.norm(dim=1).amax(), size.amax(), (size > 0.58).float().mean())


def install_jowl(net, config: dict):
    A = net.A
    if config.get("mental"):
        surf_path = A.ctx.resolve_calibration("mentalis_surface", "audit/silhouette/surface.npz")
        net.mentalis = Mentalis(A, surf_path)
    if config.get("limit"):
        net.rim_limit = Limit(A)
    if config.get("rank"):
        net.jowl = Jowl(A, config["rank"])
    net.fmt["jaw_material"] = config
    return net


# ---------------------------------------------------------------------------
# Cervical & Torso Collar (cervical.py, collar.py, shoulder/{unbind,guard,elastic}.py)
# ---------------------------------------------------------------------------


def cervical_region(p: torch.Tensor) -> torch.Tensor:
    x, y, z = p.unbind(-1)
    d = (x - 6.0).abs()
    a = jowl_ease((y - 64.0) / 29.0) * jowl_ease((z + 66.0) / 28.0) * jowl_ease((39.0 - z) / 34.0)
    b = jowl_ease((187.0 - y) / 30.0) * jowl_ease((81.0 - d) / 27.0)
    return a * b


class Cervical(nn.Module):
    def __init__(self, A, rank: int = 16):
        super().__init__()
        self.rank = rank
        x = A.x.detach()

        def put(name, v):
            self.register_buffer(name, v, persistent=False)
            return v

        ref = A.r.V_rest.detach()
        selected = (A.part == 0) & (cervical_region(x) > 1.0e-5)
        ids = put("ids", torch.where(selected)[0])
        p = x[ids]
        tri = torch.as_tensor(A.r.F_np, device=x.device, dtype=torch.long)[A.b[ids]]
        body = A.r.W_lbs[0][tri].mean(1)
        put("neck", body)
        s = cervical_region(p)
        put("scale", s)
        put("white", p.new_tensor([0.54, 0.0, -0.48]))
        put("unit", torch.eye(3, device=x.device, dtype=x.dtype))
        put("radius", A.s[ids].norm(dim=1).clamp_min(0.07))
        tri, eid = torch.unique(tri, dim=0, return_inverse=True)
        put("faces", tri)
        put("frame", jowl_axes(ref[tri]))
        put("eid", eid)
        knots = 8.5 * np.unique(np.round(p.cpu().numpy().astype(np.float64) / 8.5), axis=0)
        put("nodes", p.new_tensor(knots))
        near, weights = jowl_basis(p, knots, selector=cervical_region, bandwidth=6.8)
        put("near", near)
        put("weights", weights)
        _, ngh = cKDTree(knots).query(knots, k=9)
        put("neighbors", torch.as_tensor(ngh[:, 1:], device=x.device))
        g = A.r.G
        exterior = torch.as_tensor(g["skin_exterior"], device=x.device)
        lower = torch.as_tensor(g["lower_teeth_and_gums"], device=x.device)
        mask = exterior & (ref[:, 1] > 60.0) & (ref[:, 1] < 118.0) & (ref[:, 2] < -30.0)
        contact = exterior & (cervical_region(ref) > 0.72)
        chain = torch.cat([torch.where(mask)[0][::32], torch.where(contact)[0][::22], torch.where(lower)[0][::61]])
        put("links", chain)
        put("rest", ref[chain])
        put("pose_unit", x.new_tensor([18.0, 14.0, 14.0, 12.0, 14.0, 12.0]))
        self.mapper = nn.Sequential(
            nn.Linear(len(chain) * 3 + 18, 64, device=x.device),
            nn.SiLU(),
            nn.Linear(64, 48, device=x.device),
            nn.SiLU(),
            nn.Linear(48, rank, bias=False, device=x.device),
        )
        self.kernel = nn.Parameter(p.new_zeros(rank, 7 * len(knots)))
        self.fine = nn.Parameter(p.new_zeros(rank, len(p) * 2))
        self.color = nn.Parameter(p.new_zeros(len(p), 3))

    def driver(self, V, e, pose):
        d = (V[self.links] - self.rest) / 14.0
        q = pose / self.pose_unit
        u = torch.cat([d.flatten(), q, q, q])
        v = self.mapper(torch.stack([u, torch.zeros_like(u)]))
        effort = jowl_ease((e[200:382].square().sum() / 26.0 + q.square().sum()).clamp_min(0.0))
        return (v[0] - v[1]).tanh() * effort, effort

    def forward(self, V, e, pose, x, C, o, c, regularize: bool = False):
        k = self.ids
        z, amp = self.driver(V, e, pose)
        a = (z @ self.kernel).reshape(-1, 7).tanh()
        b = (z @ self.fine).reshape(-1, 2).tanh() * self.scale[:, None]
        u = self.weights @ a[self.near]
        delta = u[:, 0, :3] * 5.25
        H = 5.25 * u[:, 1:, :3].transpose(1, 2)
        R = self.frame @ jowl_axes(V[self.faces]).transpose(1, 2)
        G = H @ R[self.eid]
        size = G.square().sum((1, 2)).clamp_min(1.0e-10).sqrt()
        J = self.unit + G * torch.rsqrt(1.0 + (size / 0.70).square())[:, None, None]
        r = C[k].diagonal(dim1=1, dim2=2).sum(1).clamp_min(1.0e-6).sqrt()
        growth = jowl_ease((r / self.radius - 1.2) / 1.1) * jowl_ease((r - 1.25) / 1.75)
        m = self.scale * (0.32 + 0.68 * self.neck)
        h = 0.27 * u[:, 0, 4] - 0.36 * growth * m * amp
        J = J * h.exp()[:, None, None]
        cov = J @ C[k] @ J.transpose(1, 2)
        odds = (1.42 * u[:, 0, 3] + 0.74 * b[:, 1]).exp()
        alpha = o[k].flatten()
        density = (alpha * odds) / (1.0 + alpha * (odds - 1.0))
        raw = c[k]
        dk = u[:, 0, 5:6] * 0.55 + b[:, :1] * 0.21
        local = self.color.tanh() * self.scale[:, None] * amp
        tint = 0.095 * u[:, 0, 6:7] * self.white + 0.084 * local
        color = raw + (0.09 + raw.clamp(0.015, 0.96)) * dk + tint
        result = (
            x.index_copy(0, k, x[k] + delta),
            C.index_copy(0, k, cov),
            o.index_copy(0, k, density.view_as(o[k])),
            c.index_copy(0, k, color),
        )
        if not regularize:
            return result
        du = (a[:, None] - a[self.neighbors]).square().mean()
        clip = (color.clamp(max=0.0).square() + (color - 1.35).clamp_min(0.0).square()).mean()
        reg = (
            0.0031 * du
            + 0.0025 * a.square().mean()
            + 0.0055 * size.square().mean()
            + 0.00006 * delta.square().mean()
            + 0.00016 * z.square().mean()
            + 0.0054 * b.square().mean()
            + 0.0032 * local.square().mean()
            + 0.02 * clip
            + 0.016 * (size - 0.58).clamp_min(0.0).square().mean()
        )
        return result, reg, (delta.norm(dim=1).amax(), size.amax(), h.abs().amax(), b.std(), clip)


def install_cervical(net, settings: dict):
    assert net.fmt["jaw_material"]["anchor"]
    net.cervical = Cervical(net.A, rank=settings["rank"])
    net.torso = net.A.x.new_zeros(6)
    net.fmt["cervical"] = settings
    return net


def _collar_ramp(t: torch.Tensor):
    x = t.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x), 6.0 * x * (1.0 - x)


def _collar_rotation(pose: torch.Tensor) -> torch.Tensor:
    y, x, z = torch.deg2rad(pose[:3]).unbind(0)
    cy, cx, cz = y.cos(), x.cos(), z.cos()
    sy, sx, sz = y.sin(), x.sin(), z.sin()
    return torch.stack(
        (
            cy * cz - sx * sy * sz,
            -cx * sz,
            sy * cz + sx * cy * sz,
            cy * sz + sx * sy * cz,
            cx * cz,
            sy * sz - sx * cy * cz,
            -cx * sy,
            sx,
            cx * cy,
        )
    ).reshape(3, 3)


class Collar(nn.Module):
    def __init__(self, A):
        super().__init__()
        ref = A.x.detach()
        x, y, z = ref.unbind(1)
        a, da = _collar_ramp((y - 57.0) / 89.0)
        b, db = _collar_ramp((z + 59.0) / 40.0)
        c, dc = _collar_ramp((y - 113.0) / 48.0)
        h, dh = _collar_ramp((y - 90.0) / 60.0)
        inv = (A.part != 0).to(ref)
        g = 1.0 - inv + inv * h
        m = b + (1.0 - b) * c
        w = a * m * g
        dy = g * m * da / 89.0 + g * a * (1.0 - b) * dc / 48.0 + a * m * inv * dh / 60.0
        dz = a * (1.0 - c) * db * g / 40.0
        grad = torch.stack((0.0 * dy, dy, dz), 1)
        ix = torch.where((w > 0.00001) & (A.part <= 1))[0]
        self.register_buffer("ix", ix, persistent=False)
        self.register_buffer("weight", w[ix, None], persistent=False)
        self.register_buffer("gradient", grad[ix, None, :], persistent=False)
        self.register_buffer("pivot", ref.new_tensor([5.0, 58.0, 8.0]), persistent=False)
        self.register_buffer("eye", torch.eye(3, dtype=ref.dtype, device=ref.device), persistent=False)

    def forward(self, x, cov, pose):
        r = _collar_rotation(pose) - self.eye
        k = self.ix
        p = x[k]
        d = (p - self.pivot) @ r.T + pose[3:]
        J = self.eye + self.weight[:, :, None] * r + d[:, :, None] * self.gradient
        return x.index_copy(0, k, p + self.weight * d), cov.index_copy(0, k, J @ cov[k] @ J.transpose(1, 2))


@torch.no_grad()
def _collar_unbind(A, rig: Collar, span: float = 35.0) -> Collar:
    if getattr(rig, "protected", False):
        raise ValueError("bind before guard")
    k = rig.ix
    _, y, z = A.x[k].unbind(1)
    a, da = _collar_ramp((y - 57.0) / 89.0)
    b, db = _collar_ramp((z + 59.0) / 40.0)
    c, dc = _collar_ramp((y - 113.0) / 48.0)
    h, dh = _collar_ramp((y - 90.0) / span)
    inv = (A.part[k] != 0).to(y)
    g = 1.0 - inv + inv * h
    m = b + (1.0 - b) * c
    w = a * m * g
    dy = g * m * da / 89.0 + g * a * (1.0 - b) * dc / 48.0 + a * m * inv * dh / span
    dz = a * (1.0 - c) * db * g / 40.0
    grad = torch.stack((0.0 * dy, dy, dz), 1)
    rig.weight.copy_(w[:, None])
    rig.gradient.copy_(grad[:, None, :])
    return rig


def _guard_factor(p: torch.Tensor):
    x, y, z = p.unbind(-1)
    X, dX = _collar_ramp(((x - 5.0).abs() - 20.0) / 24.0)
    Y, dY = _collar_ramp((y - 128.0) / 32.0)
    Z, dZ = _collar_ramp((z + 28.0) / 40.0)
    value = 1.0 - (1.0 - X) * (1.0 - Y) * (1.0 - Z)
    grad = torch.stack(
        (
            dX * (x - 5.0).sign() * (1.0 - Y) * (1.0 - Z) / 24.0,
            dY * (1.0 - X) * (1.0 - Z) / 32.0,
            dZ * (1.0 - X) * (1.0 - Y) / 40.0,
        ),
        -1,
    )
    return value, grad


def _elastic_factor(p: torch.Tensor):
    x, y, z = p.unbind(-1)
    X, dX = _collar_ramp(((x - 5.0).abs() - 14.0) / 37.0)
    Y, dY = _collar_ramp((y - 113.0) / 51.0)
    Z, dZ = _collar_ramp((z + 26.0) / 47.0)
    value = 1.0 - (1.0 - X) * (1.0 - Y) * (1.0 - Z)
    grad = torch.stack(
        (
            dX * (x - 5.0).sign() * (1.0 - Y) * (1.0 - Z) / 37.0,
            dY * (1.0 - X) * (1.0 - Z) / 51.0,
            dZ * (1.0 - X) * (1.0 - Y) / 47.0,
        ),
        -1,
    )
    return value, grad


@torch.no_grad()
def bind_body(A, track: str = "unified") -> Collar:
    if track == "unified":
        rig = _collar_unbind(A, Collar(A))
        f, df = _elastic_factor(A.x[rig.ix])
        rig.gradient.mul_(f[:, None, None]).add_(rig.weight[:, :, None] * df[:, None, :])
        rig.weight.mul_(f[:, None])
        rig.protected = True
        return rig
    rig = Collar(A)
    if track == "guarded":
        f, df = _guard_factor(A.x[rig.ix])
        rig.gradient.mul_(f[:, None, None]).add_(rig.weight[:, :, None] * df[:, None, :])
        rig.weight.mul_(f[:, None])
        rig.protected = True
    return rig


def load_torso_angles(ctx, track: str = "unified", n: int = 1392) -> np.ndarray:
    if track == "none":
        return np.zeros((n, 6), "f")
    throat_path = ctx.resolve_calibration("torso_refined", "audit/throat/refined.npz")
    with np.load(throat_path, allow_pickle=False) as d:
        q = d["poses"]
    if q.shape != (1152, 6) or not np.isfinite(q).all():
        raise ValueError("invalid torso track")
    result = np.pad(q, ((0, n - 1152), (0, 0))).astype("f")
    if track == "reverse":
        return result
    if track == "unified":
        shoulder_path = ctx.resolve_calibration("shoulder_refined", "measure/rotation/shoulder/refined.npz")
    elif track in ("all", "guarded"):
        shoulder_path = ctx.resolve_calibration("shoulder_tracks", "measure/rotation/shoulder/tracks.npz")
    else:
        shoulder_path = Path(track)
    with np.load(shoulder_path, allow_pickle=False) as f:
        data = f["poses"]
        if data.ndim != 2 or data.shape[1] != 6 or len(data) not in [672, 1152]:
            raise ValueError("invalid torso arc")
        if not np.isfinite(data).all() or np.any(abs(data) > 40.0):
            raise ValueError("unsafe torso registration")
        result[:672] = data[:672]
    return result


# ---------------------------------------------------------------------------
# Skin Recovery, Cervical Cast, and Preauricular Auricle (likeness/{recovery,cast}, auricle)
# ---------------------------------------------------------------------------


class Recovery:
    @torch.no_grad()
    def __init__(self, A, archive: Path):
        with np.load(archive, allow_pickle=False) as f:
            ids, center, anchor, move, radius = (f[k] for k in ("ids", "center", "anchor", "move", "radius"))
        if ids.ndim != 1 or not len(ids) or ids.dtype.kind != "i" or ids[0] < 0 or ids[-1] >= len(A.x) or (np.diff(ids) <= 0).any():
            raise ValueError("unexpected recovery ids")
        if any(q.shape != (len(ids), 3) or q.dtype != np.float32 or not np.isfinite(q).all() for q in (center, anchor, move)):
            raise ValueError("bad recovery vectors")
        if abs(anchor).max() > 0.24 or abs(move).max() > 0.16 or radius.shape != () or not 0.2 < float(radius) < 5.0:
            raise ValueError("unexpected recovery range")
        self.ids = torch.as_tensor(ids, dtype=torch.long, device=A.x.device)
        self.center = A.x.new_tensor(center)
        if not torch.all(A.part[self.ids] == 0) or torch.linalg.norm(A.x[self.ids] - self.center, dim=1).max() > 8.0:
            raise ValueError("recovery expects matching skin geometry")
        self.offset = A.x.new_tensor(move)
        self.amplitude = A.x.new_tensor(anchor - move)
        self.inv = 1.0 / float(radius) ** 2

    def apply(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        k = self.ids
        d = x[k] - self.center
        ds = d.square().sum(-1, keepdim=True)
        z = self.offset + self.amplitude / (1.0 + self.inv * ds)
        return c.index_copy(0, k, (c[k] + z).clamp(0.0, 2.0))


class Cast:
    @torch.no_grad()
    def __init__(self, A, archive: Path):
        with np.load(archive, allow_pickle=False) as q:
            for k in ("jawkey", "rest", "unit", "dv", "U", "gp", "M", "mode", "ids", "near", "weight", "gain"):
                v = q[k]
                if not np.isfinite(v).all():
                    raise ValueError("non-finite " + k)
                dtype = torch.long if v.dtype.kind in ("i", "u") else A.x.dtype
                setattr(self, k, torch.as_tensor(v, device=A.x.device, dtype=dtype))
        if not torch.all(A.part[self.ids] == 0) or self.mode.ndim != 2 or self.M.shape[1] != self.mode.shape[0]:
            raise ValueError("unexpected cervical carrier layout")
        self.gp0 = (-0.5 * self.gp.square().sum(dim=1)).exp()

    def latent(self, V: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        q = torch.cat([((V[self.jawkey] - self.rest) / self.dv).flatten(), pose / self.unit])
        z = self.U @ q
        r = z.square().sum()
        amp = 1.0 - (-2.0 * r).exp()
        g = (-0.5 * (self.gp - z).square().sum(dim=1)).exp() - self.gp0 * (-0.5 * r).exp()
        return (g @ self.M) * amp

    def delta(self, V: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        h = self.latent(V, pose)
        b = h @ self.mode
        p = (self.weight * b[self.near]).sum(1)
        return (24.0 / 255.0) * torch.tanh(self.gain * p / 24.0)

    def apply(self, V: torch.Tensor, pose: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        z = self.delta(V, pose)
        return c.index_copy(0, self.ids, (c[self.ids] + z[:, None]).clamp(0.0, 2.0))


def _auricle_support(A, ids: torch.Tensor) -> torch.Tensor:
    x, y, z = A.x[ids].unbind(1)
    side = jowl_ease(((x - 4.0).abs() - 47.0) / 8.0)
    side = side * jowl_ease((z + 59.0) / 15.0) * jowl_ease((18.0 - z) / 14.0)
    side = side * jowl_ease((y + 14.0) / 18.0) * jowl_ease((71.0 - y) / 15.0)
    side = side * jowl_ease((62.0 - y) / 8.0) * jowl_ease((z + 45.0) / 11.0)
    return side * (A.part[ids] == 0).to(x.dtype)


@torch.no_grad()
def install_auricle(net, amount: float = 1.0) -> None:
    if hasattr(net, "loose_lock") or getattr(net, "pinna_bound", False):
        raise ValueError("Bind auricle once before cranial calibration")
    if not 0.0 <= amount <= 1.0:
        raise ValueError("Expected bounded support")
    A = net.A
    F_surf = A.finish
    if net.finish is not F_surf:
        raise ValueError("Different surface instances")
    G = 1.0 - amount * _auricle_support(A, F_surf.sel)[:, None]
    F_surf.g = F_surf.g * G
    if hasattr(net, "recovery"):
        R = net.recovery
        M = 1.0 - amount * _auricle_support(A, R.ids)[:, None]
        R.offset = R.offset * M
        R.amplitude = R.amplitude * M
    net.pinna_bound = True

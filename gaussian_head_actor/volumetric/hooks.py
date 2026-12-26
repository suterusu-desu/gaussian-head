"""Stage runtime hooks: brow pressure, lip pressure, periorbital arc/fibers, elevation, canthus, cranial lock, brow glint."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn.functional import normalize

from .raster import mv, shade
from .skin_neck import surface_coordinates


def _step(v: torch.Tensor) -> torch.Tensor:
    u = v.clamp(0.0, 1.0)
    return u.square() * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# MidPressure & PressureTransport (pressure.py, fold_command.py, fold_transport.py)
# ---------------------------------------------------------------------------


def part_fingerprint(part) -> str:
    h = hashlib.sha256()
    for name, x in sorted(part.state_dict().items()):
        h.update(name.encode())
        h.update(x.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def _corridor(position: torch.Tensor) -> torch.Tensor:
    x, y, z = position.unbind(1)
    return (_step((19.0 - (x - 4.0).abs()) / 7.0) * _step((y + 27.0) / 9.0) * _step((8.0 - y) / 10.0) * _step((-z - 58.0) / 14.0))[:, None]


def _pressure_weights(brow: torch.Tensor) -> torch.Tensor:
    p, q = _step(-brow).unbind(-1)
    opposing = _step(brow[..., 1])
    return torch.stack([p * q, p * (1.0 - q) * (1.0 - opposing), (1.0 - p) * q, p * (1.0 - q) * opposing], -1)


class MidPressure:
    def __init__(self, net, codes, brow):
        A = net.A
        p = net.parts[2]
        dtype = A.x.dtype
        device = A.x.device
        self.codes = torch.as_tensor(codes, dtype=dtype, device=device)
        if self.codes.shape != (4, p.mapper.k):
            raise ValueError("unsupported midpoint rank")
        if not torch.isfinite(self.codes).all():
            raise ValueError("invalid calibrated code")
        self.brow = brow
        g = _corridor(A.cf[p.index]) * p.w
        v = _corridor(A.r.V_rest[p.vertices]) * p.wv
        self.ix = (g[:, 0] > 0.0).nonzero().flatten()
        self.vx = (v[:, 0] > 0.0).nonzero().flatten()
        self.detail = (p.detail.detach().view(p.mapper.k, -1, 11)[:, self.ix] * g[self.ix]).flatten(1).contiguous()
        self.offset = (p.offset.detach().view(p.mapper.k, -1, 3)[:, self.vx] * v[self.vx]).flatten(1).contiguous()

    def residual(self, z: torch.Tensor) -> torch.Tensor:
        w = _pressure_weights(self.brow)
        return w @ self.codes - w.sum() * z

    def __call__(self, part, args, out):
        dv, dx, penalty, z = out
        dz = self.residual(z)
        dv = dv.index_add(0, self.vx, (dz @ self.offset).reshape(-1, 3))
        dx = dx.index_add(0, self.ix, (dz @ self.detail).reshape(-1, 11))
        return dv, dx, penalty, z


class PressureTransport:
    def __init__(self, net, ids, delta, brow):
        device = net.A.x.device
        self.ids = torch.as_tensor(ids, device=device, dtype=torch.long)
        self.delta = torch.as_tensor(delta, device=device, dtype=net.A.x.dtype)
        if self.delta.shape != (5, len(self.ids), 3):
            raise ValueError("invalid midpoint displacement")
        self.brow = brow

    def offset(self) -> torch.Tensor:
        b, l, r, m = _pressure_weights(self.brow).unbind()
        h = _step(self.brow[0])
        return (torch.stack([b, l, r * (1.0 - h), m, r * h]) @ self.delta.flatten(1)).view(-1, 3)

    def apply(self, V: torch.Tensor) -> torch.Tensor:
        return V.index_add(0, self.ids, self.offset())


def bind_pressure(net, d: dict, brow: torch.Tensor):
    if part_fingerprint(net.parts[2]) != str(d["pressure_hash"]):
        raise ValueError("stale muscle calibration")
    if "pressure_vertices" in d:
        net.brow_transport = PressureTransport(net, d["pressure_vertices"], d["pressure_step"], brow)
    cmd = MidPressure(net, d["pressure_codes"], brow)
    return net.parts[2].register_forward_hook(cmd)


# ---------------------------------------------------------------------------
# Vermilion Lip Pressure Hook (lower/vermilion.py, lower/folds.py)
# ---------------------------------------------------------------------------


def _vermilion_mask(p: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    x, y, z = p.unbind(-1)
    r = ((0.65 * (x - 5.6)).square() + (1.10 * (y - 73.8)).square()).sqrt()
    return (
        _step((r / scale - 3.0) / 3.3)
        * _step(((y - 73.8).abs() - 0.28) / 2.4)
        * _step((-z - 86.0) / 6.0)
        * _step((23.0 - (x - 5.0).abs()) / 6.0)
        * _step((85.0 - y) / 3.0)
        * _step((y - 61.0) / 3.0)
    )


@torch.no_grad()
def _vermilion_code(net, coeff) -> torch.Tensor:
    x = torch.as_tensor(coeff, dtype=net.norm.dtype, device=net.norm.device).reshape(182)
    basis = net.A.r.B_exp[200:382].view(182, -1, 3)[:, net.control_pts[3]].flatten(1) / 6.0
    return net.parts[3].mapper(torch.cat((x / net.norm[200:382], x @ basis)))[0]


@torch.no_grad()
def bind_lip_pressure(net, coeff, effort: torch.Tensor):
    part = net.parts[3]
    A = net.A
    if tuple(effort.shape) != (1,) or effort.device != A.x.device or effort.dtype != A.x.dtype:
        raise ValueError("expected one mutable pressure signal matching the field dtype and device")
    if tuple(coeff.shape) != (182,):
        raise ValueError("expected the calibrated lower 182-vector")
    kind = A.part[A.face[part.index]]
    ids = torch.where((kind == 4) | (kind == 5))[0]
    support = _vermilion_mask(A.x[A.face[part.index[ids]]].detach(), 0.8)
    active = torch.where(support > 1.0e-5)[0]
    ix = ids[active]
    weight = 0.75 * support[active, None]
    reference = _vermilion_code(net, coeff)
    end = (reference @ part.detail).view(-1, 11)[ix] * part.w[ix]

    def hook(module, args, out):
        dv, features, reg, z = out
        live = features[ix]
        regional = live + (end - live) * (weight * effort[0])
        return dv, features.index_copy(0, ix, regional), reg, z

    return part.register_forward_hook(hook)


# ---------------------------------------------------------------------------
# Periorbital Arc, Fibers, Brow, Elevation (arc.py, fiber.py, supraorbital.py, maintain.py)
# ---------------------------------------------------------------------------


def brow_envelope(X: torch.Tensor, part: torch.Tensor) -> torch.Tensor:
    x, y, z = X.unbind(1)
    side = (x - 4.0).abs()
    v = _step((y + 23.5) / 6.0) * _step((-y - 3.5) / 3.5)
    h = _step((side - 6.0) / 7.0) * _step((56.0 - side) / 6.0)
    return v * h * _step((-z - 57.0) / 14.0) * (part == 0)


def _fit_fibers(X: np.ndarray, V: np.ndarray, skin: np.ndarray, k: int = 24, span: float = 4.2):
    index = np.flatnonzero(skin)
    r, i = cKDTree(V[index]).query(X, k=k, workers=2)
    nn = index[i]
    app = V[nn].astype(np.float64)
    w = np.exp(-0.5 * (r / span) ** 2)
    w /= w.sum(1, keepdims=True).clip(min=1e-14)
    mu = (app * w[:, :, None]).sum(1)
    centered = app - mu[:, None]
    gram = centered.transpose(0, 2, 1) @ (w[:, :, None] * centered)
    B = (w[:, :, None] * centered) @ np.linalg.inv(gram + np.eye(3)[None] * (span * 0.14) ** 2)
    h = w + np.einsum("nkd,nd->nk", B, X - mu)
    return nn, np.ascontiguousarray(np.concatenate([h[:, :, None], B], 2).swapaxes(1, 2), "f")


class Arc:
    @torch.no_grad()
    def __init__(self, A, V0: torch.Tensor, raised: torch.Tensor, command: torch.Tensor):
        self.command = command
        x, y, z = V0.unbind(1)
        a = x - 4.0
        knots = x.new_tensor([14.0, 24.0, 34.0, 44.0])
        knots = torch.cat((knots, -knots))
        self.sides = (knots < 0).long()
        region = A.r.G
        skin = torch.as_tensor(region["skin_exterior"] & ~(region["eyes"] | region["eyelid_keepabove"] | region["ears"]), device=x.device)
        lateral = _step((a.abs() - 6.0) / 8.0) * _step((58.0 - a.abs()) / 9.0)
        falloff = _step((y + 38.0) / 20.0) * _step((-y - 2.0) / 9.75) * _step((-z - 42.0) / 18.0)
        weight = skin * lateral * falloff
        self.ids = k = (weight > 0.0001).nonzero().flatten()
        self.rest = V0[k, 1].clone()
        self.ref = raised[k, 1] - self.rest
        dist = (a[k, None] - knots) / 5.5
        score = -0.5 * (dist.square() + ((y[k, None] + 12.0) / 3.8).square())
        self.read = torch.softmax(score, dim=0).T.contiguous()
        w = torch.softmax(-0.5 * dist.square(), dim=1)
        self.write = w * weight[k, None]
        self.direction = x.new_tensor([[0.0, 1.0, 0.0]])
        self.reference = self.read @ self.ref

    def correction(self, V: torch.Tensor) -> torch.Tensor:
        h = self.command[self.sides].clamp(0.0, 1.0)
        deviation = self.read @ (V[self.ids, 1] - self.rest) - self.reference * h
        pressure = 1.0 - (1.0 - h) ** 5
        active = _step(deviation / 0.55)
        d = (deviation - 0.08).clamp(0.0, 4.25) * active
        return -self.write @ (1.16 * pressure * d)

    def apply(self, V: torch.Tensor) -> torch.Tensor:
        return V.index_add(0, self.ids, self.correction(V)[:, None] * self.direction)


class Fibers:
    @torch.no_grad()
    def __init__(self, A, neutral, W: torch.Tensor, metric, rest=None):
        dev = A.x.device
        env = brow_envelope(A.x, A.part)
        self.metric = torch.as_tensor(metric, dtype=A.x.dtype, device=dev)
        if self.metric.shape != (2, 100, 100):
            raise ValueError("Expected a pair of 100 by 100 donor metrics")
        self.ids = k = (env > 0.0005).nonzero().flatten()
        self.w = env[k]
        x, C, o, c = neutral
        self.X = x[k].clone()
        self.C = C[k].clone()
        self.o = o[k].clone()
        self.dc = A.c[k]
        self.H = A.low_order_H[k]
        self.side = (self.X[:, 0] < 4.0).long()
        self.rest = A.r.V_rest if rest is None else rest
        self.I = torch.eye(3, dtype=self.X.dtype, device=dev)
        self.shade = shade
        self.delta = c[k] - self.neutral_color(W)
        mask = A.r.G
        skin = mask["skin_exterior"] & ~(mask["eyelid_keepabove"] | mask["eyes"] | mask["ears"])
        ids, w = _fit_fibers(self.X.cpu().numpy(), self.rest.cpu().numpy(), skin)
        self.verts = torch.as_tensor(ids, device=dev)
        self.B = torch.as_tensor(w, device=dev)

    def neutral_color(self, W: torch.Tensor) -> torch.Tensor:
        camera = -(W[:3, :3].T @ W[:3, 3])
        return self.shade(self.dc, self.H, normalize(self.X - camera, dim=1))

    def target(self, V: torch.Tensor, W: torch.Tensor):
        d = V - self.rest
        motion = self.B @ d[self.verts]
        X = self.X + motion[:, 0]
        J = self.I + motion[:, 1:].transpose(1, 2)
        C = J @ self.C @ J.transpose(1, 2)
        color = (self.delta + self.neutral_color(W)).clamp(0.0, 2.0)
        return X, C, self.o, color

    def gate(self, e: torch.Tensor, brow=None) -> torch.Tensor:
        scores = e[:200].reshape(2, 1, 100) @ self.metric
        distance = scores[:, 0].norm(dim=-1)
        active = _step((distance - 17.0) / 21.0)
        if brow is not None:
            active = active + (1.0 - active) * _step((brow - 0.06) / 0.57)
        return self.w * active[self.side]

    def apply(self, field, V: torch.Tensor, e: torch.Tensor, W: torch.Tensor, strength: float = 0.9, brow=None):
        target = self.target(V, W)
        z = self.gate(e, brow) * strength
        out = []
        for source, alt in zip(field, target):
            weight = z.reshape((-1,) + (1,) * (source.ndim - 1))
            out.append(source.index_copy(0, self.ids, torch.lerp(source[self.ids], alt, weight)))
        return tuple(out)


class Brow:
    @torch.no_grad()
    def __init__(self, fibers: Fibers, table, values: torch.Tensor):
        self.f = fibers
        self.values = values
        x = fibers.X
        p = x.new_tensor(table)
        assert p.shape == (10, 3) and p[:, 1:].abs().max() < 1.35
        dx = x[:, :1] - p[None, :, 0]
        score = -0.5 * (dx / 7.3).square()
        side = (x[:, :1] < 4.0) == (p[None, :, 0] < 4.0)
        blend = score.masked_fill(~side, -80.0).softmax(1)
        grad = blend * ((blend * dx).sum(-1, keepdim=True) - dx) / 7.3**2
        raw = blend @ p[:, 1:]
        d = grad @ p[:, 1:]
        tangent = ((x[:, 0:1] - 4.0) * 0.011).clamp(-0.58, 0.58)
        self.v = torch.cat([raw, tangent * raw[:, :1]], 1)
        du = torch.cat([d, tangent * d[:, :1] + 0.011 * raw[:, :1]], 1)
        self.J = du[:, :, None] * x.new_tensor([1.0, 0.0, 0.0])
        self.mix = fibers.w
        self.linear = self.J @ fibers.C
        self.quad = self.linear @ self.J.transpose(1, 2)
        self.linear = self.linear + self.linear.transpose(1, 2)

    def apply(self, field, W: torch.Tensor):
        f = self.f
        t = self.values[:2][f.side]
        w = self.values[2:][f.side] * self.mix
        x = f.X + t[:, None] * self.v
        z = t[:, None, None]
        cov = f.C + z * (self.linear + z * self.quad)
        c = (f.delta + f.neutral_color(W)).clamp(0.0, 2.0)

        def move(src, dest):
            coeff = w.reshape(-1, *([1] * (src.ndim - 1)))
            return src.index_copy(0, f.ids, torch.lerp(src[f.ids], dest, coeff))

        return tuple(move(v, u) for v, u in zip(field, (x, cov, f.o, c)))


class Elevation(Brow):
    @torch.no_grad()
    def __init__(self, fibers: Fibers, table, values: torch.Tensor, gaze: torch.Tensor, opened, W: torch.Tensor, band=None):
        super().__init__(fibers, table, values)
        self.gaze = gaze
        f = fibers
        x, C, o, c = (u[f.ids] for u in opened[:4])
        neutral = f.neutral_color(W) + f.delta
        y = -f.X[:, 1]
        limit = 0.0
        if band is None:
            start, width = 7.4, 6.0
        else:
            start, width = map(float, band[:2])
            if len(band) == 3:
                limit = float(band[2])
            if not (3.5 <= start <= 8.0 and 3.0 <= width <= 7.0 and 0.0 <= limit <= 3.0):
                raise ValueError("Outside observed tissue")
        u = ((y - start) / width).clamp(0.0, 1.0)
        h = _step(u)
        slope = -u * (1.0 - u) * (6.0 / width)
        if limit:
            spread = (f.C[:, 1, 1] + 0.14 * f.C[:, 2, 2]).clamp_min(0.0001).sqrt()
            test = (C[:, 1, 1] + 0.14 * C[:, 2, 2]).clamp_min(0.0001).sqrt()
            detail = _step((limit - torch.maximum(spread, test)) / (limit * 0.52))
            old = ((y - 7.4) / 6.0).clamp(0.0, 1.0)
            h = torch.lerp(_step(old), h, detail)
            slope = torch.lerp(-old * (1.0 - old), slope, detail)
        dx = x - f.X
        depth = band is not None and len(band) in (5, 6)
        if depth:
            back, front, comp = map(float, band[2:5])
            if not (88.0 <= back < front <= 99.0 and front - back >= 1.0 and 0.0 <= comp <= 1.0):
                raise ValueError("Invalid anterior brow transition")
            layer = _step((-f.X[:, 2] - back) / (front - back))
            if len(band) == 6:
                cutoff = float(band[5])
                if not 3.5 <= cutoff <= 6.0:
                    raise ValueError("Invalid orbital clearance")
                span = (f.C[:, 1, 1] + 0.14 * f.C[:, 2, 2]).clamp_min(0.0001).sqrt()
                layer = layer * _step((y - span - cutoff) / 1.55)
            foot = ((y - 3.5) / 3.5).clamp(0.0, 1.0)
            edge = -6.0 * foot * (1.0 - foot) / 3.5
            slope = slope + comp * edge * h / _step(foot).clamp_min(0.2)
            slope = slope * (0.76 / (0.001 - slope * dx[:, 1]).clamp_min(0.76)).clamp_max(1.0)
        self.dx = dx * h[:, None]
        self.do = (o - f.o) * h
        self.dc = (c - neutral) * h[:, None]
        stretch = slope[:, None] * dx
        adapted = torch.lerp(f.C, C, h[:, None, None])
        J = f.I + stretch[:, :, None] * f.X.new_tensor([0.0, 1.0, 0.0])
        self.dC = J @ adapted @ J.transpose(1, 2) - f.C
        if depth:
            old = ((y - 7.4) / 6.0).clamp(0.0, 1.0)
            t = _step(old)
            self.dx = torch.lerp(dx * t[:, None], self.dx, layer[:, None])
            self.do = torch.lerp((o - f.o) * t, self.do, layer)
            self.dc = torch.lerp((c - neutral) * t[:, None], self.dc, layer[:, None])
            D = f.I + ((-old * (1.0 - old))[:, None] * dx)[:, :, None] * f.X.new_tensor([0.0, 1.0, 0.0])
            S = torch.lerp(f.C, C, t[:, None, None])
            self.dC = torch.lerp(D @ S @ D.transpose(1, 2) - f.C, self.dC, layer[:, None, None])
        m = self.J @ self.dC
        self.qcov = m @ self.J.transpose(1, 2)
        self.lcov = m + m.transpose(1, 2)

    def apply(self, field, W: torch.Tensor):
        f = self.f
        t = self.values[:2][f.side]
        m = self.values[2:][f.side] * self.mix
        h = _step(-self.gaze[1] / 29.0) * (1.0 - 0.09 * t)
        x = f.X + t[:, None] * self.v + h[:, None] * self.dx
        z = t[:, None, None]
        cov = f.C + z * (self.linear + z * self.quad) + h[:, None, None] * (self.dC + z * (self.lcov + z * self.qcov))
        c = (f.delta + f.neutral_color(W) + h[:, None] * self.dc).clamp(0.0, 2.0)
        o = f.o + h * self.do

        def move(src, dest):
            coeff = m.reshape(-1, *([1] * (src.ndim - 1)))
            return src.index_copy(0, f.ids, torch.lerp(src[f.ids], dest, coeff))

        return tuple(move(v, u) for v, u in zip(field, (x, cov, o, c)))


# ---------------------------------------------------------------------------
# Canthus Cheek Compression (canthus/crow.py)
# ---------------------------------------------------------------------------


def _canthus_support(A, vertex: bool = False, *, pressure: bool = False):
    R = A.r
    X = R.V_rest if vertex else A.cf
    x, y, z = X.T
    a = (x - 4.0).abs()
    rim = R.V_rest[torch.cat([v for p in R.eye_rim_tensors for v in p])]
    distance = torch.as_tensor(cKDTree(rim.cpu().numpy()).query(X.cpu().numpy(), workers=2)[0], dtype=X.dtype, device=X.device)
    if vertex:
        eligible = torch.as_tensor(R.G["skin_exterior"] & ~(R.G["eyes"] | R.G["ears"]), device=X.device)
        corner = _step((a - 38.0) / 11.0) * _step((y + 10.0) / 12.0)
        pad = _step((y - 7.0) / 11.0)
        weight = _step((a - 13.0) / 11.0) * _step((67.0 - a) / 15.0) * _step((48.0 - y) / 18.0)
        safe = _step((distance - 2.0) / 7.0)
    else:
        eligible = A.part[A.face] == 0
        corner = _step((a - 39.0) / 8.0) * _step((y + 6.0) / 7.0)
        pad = _step((y - 8.5) / 5.8)
        weight = _step((a - 15.0) / 10.0) * _step((65.0 - a) / 10.0) * _step((37.0 - y) / 12.0)
        safe = _step((distance - 1.8) / 4.0)
    support = weight * torch.maximum(corner, pad) * safe * _step((-z - 33.0) / 22.0) * eligible
    if pressure:
        # The fold runs lateral to the lid. Keep the same bare rim around the globe.
        outer = _step((a - 36.0) / 5.0) * _step((67.0 - a) / 8.0) * _step((-z - 29.0) / 16.0)
        height = _step((y + 10.0) / 6.0) * _step((29.0 - y) / 12.0)
        return support, outer * height * _step((distance - 1.8) / 3.3) * eligible
    return support


def _canthus_recipe(command: torch.Tensor, *, aligned: bool = False):
    s, j, sl, sr = command.clamp(0.0, 1.0).unbind()
    if aligned:
        r = _step((s - 0.60) / 0.40)
        u = _step((j - 0.13) / 0.71)
        v = _step((j - (0.52 + 0.20 * r)) / (0.36 + 0.08 * r))
        w = _step((j - (0.68 + 0.04 * r)) / (0.42 + 0.23 * r))
    else:
        u = _step(j / 0.30)
        v = _step((j - 0.30) / 0.26)
        w = _step((j - 0.56) / 0.44)
    arch = torch.stack((1.0 - u, u - v, v - w, w))
    q = torch.stack((sl, sr))
    pressure = q * (1.0 - 0.30 * s)
    smile = s * (1.0 - 0.70 * q)
    mix = torch.stack((_step((sl - 0.35) / 0.62), sr * 0.0))
    coeff = torch.cat((smile[:, None] * arch, torch.stack((pressure * (1.0 - mix), pressure * mix), dim=1)), 1)
    effort = _step((s + q - s * q - 0.06) / 0.59)
    return coeff, effort * (0.79 - 0.42 * q), effort * (0.965 - 0.095 * q)


def _packed_extra(extra, ids):
    dp, rot, scale, alpha, color = extra
    return torch.cat((dp[ids], rot[ids], scale[ids], alpha[ids, None], color[ids]), 1)


class Canthus:
    @torch.no_grad()
    def __init__(self, net, poses, command: torch.Tensor, *, aligned: bool = False):
        self.aligned = bool(aligned)
        A = net.A
        poses = np.asarray(poses)
        if poses.shape not in ((6, 385), (8, 385)) or not np.isfinite(poses).all():
            raise ValueError("expected 6 or 8 finite canonical GNM donors")
        if command.shape != (4,) or command.device != A.x.device:
            raise ValueError("expected 4 device commands")
        self.cmd = command
        self.paired = len(poses) == 8
        vmask = _canthus_support(A, True)
        if self.paired:
            mmask, broad = _canthus_support(A, pressure=True)
        else:
            mmask = _canthus_support(A)
        self.v = (vmask > 0.0001).nonzero().flatten()
        self.m = (mmask > 0.0001).nonzero().flatten()
        self.vw = vmask[self.v, None]
        self.mw = mmask[self.m, None]
        points = A.r.V_rest[self.v].cpu().numpy()
        distance, nn = cKDTree(points).query(points, k=24, workers=2)
        self.near = torch.as_tensor(nn, dtype=torch.long, device=A.x.device)
        w = np.exp(-0.5 * (distance / 2.0) ** 2)
        self.kernel = torch.as_tensor(w / w.sum(1, keepdims=True), dtype=A.x.dtype, device=A.x.device)[:, :, None]
        self.roll = 0.5 * (self.vw + (self.vw[self.near] * self.kernel).sum(1)) * _step((self.vw + 0.08) / 0.20)
        self.vside = (A.r.V_rest[self.v, 0] < 4.0).long()
        self.mside = (A.cf[self.m, 0] < 4.0).long()
        self.zero = A.x.new_zeros(385)
        v_list = []
        m_list = []
        donors = torch.as_tensor(poses, dtype=A.x.dtype, device=A.x.device)
        for sample in [self.zero, *donors[:6].unbind()]:
            e = sample[:383]
            V, extra, _, _ = net.correct(A.geometry(e, sample[383:]), e)
            v_list.append(V[self.v])
            m_list.append(_packed_extra(extra, self.m))
        self.v0 = v_list[0]
        self.m0 = m_list[0]
        self.vbank = (torch.stack(v_list[1:]) - self.v0).flatten(1)
        self.mbank = (torch.stack(m_list[1:]) - self.m0).flatten(1)
        self.vi = torch.arange(len(self.v), device=A.x.device)
        self.mi = torch.arange(len(self.m), device=A.x.device)
        if self.paired:
            support = torch.zeros_like(broad)
            support[self.m] = self.mw[:, 0]
            weights = torch.maximum(0.965 * support, broad)
            self.pm = ((weights > 0.0001) | (support > 0.0)).nonzero().flatten()
            self.pw = weights[self.pm, None]
            self.take = torch.searchsorted(self.pm, self.m)
            x = A.cf[self.pm, 0]
            self.pside = (x < 4.0).long()
            self.lateral = _step(((x - 4.0).abs() - 29.0) / 13.0)[:, None]
            # Each side uses the matching oblique capture, evaluated once on the current actor.
            self.press_v = torch.empty_like(self.v0)
            self.press_m = self.m0.new_empty((len(self.pm), 13))
            for side, sample in enumerate(donors[6:]):
                e = sample[:383]
                V, extra, _, _ = net.correct(A.geometry(e, sample[383:]), e)
                vi, mi = self.vside == side, self.pside == side
                self.press_v[vi] = V[self.v[vi]]
                self.press_m[mi] = _packed_extra(extra, self.pm[mi])

    def apply(self, V, extra):
        coeff, g, h = _canthus_recipe(self.cmd, aligned=self.aligned)
        v = self.v
        m = self.m
        target = self.v0 + (coeff @ self.vbank).view(2, -1, 3)[self.vside, self.vi]
        shade_t = self.m0 + (coeff @ self.mbank).view(2, -1, 13)[self.mside, self.mi]
        if self.paired:
            # Isolated squeeze recruits the cheek later than a smile.
            s = _step(self.cmd[0])
            q = self.cmd[2:4].clamp(0.0, 1.0)
            t = _step(torch.lerp(q.square(), q, s))
            target = torch.lerp(target, self.press_v, t[self.vside, None])
            g = g + t * (0.79 - g)
        dv = target - V[v]
        dv = (dv[self.near] * self.kernel).sum(1) * (g[self.vside, None] * self.roll)
        dv = 0.8 * dv / torch.sqrt(1.0 + dv.square().sum(1, keepdim=True) / 3.8**2)
        V = V.index_add(0, v, dv)
        if self.paired:
            current = _packed_extra(extra, self.pm)
            d = current[self.take]
        else:
            d = _packed_extra(extra, m)
        blend = d + (shade_t - d) * (h[self.mside, None] * self.mw)
        if self.paired:
            m = self.pm
            base = current.index_copy(0, self.take, blend)
            pressed = current + (self.press_m - current) * self.pw
            zone = torch.lerp(self.lateral, torch.ones_like(self.lateral), s)
            blend = torch.lerp(base, pressed, t[self.pside, None] * zone)
        dp, rot, scale, alpha, color = blend.split((3, 3, 3, 1, 3), 1)
        result = tuple(x.index_copy(0, m, y) for x, y in zip(extra, (dp, rot, scale, alpha[:, 0], color)))
        return V, result


# ---------------------------------------------------------------------------
# Cranial Forelock Lock & BrowGlint (forelock.py, canthus/glint.py)
# ---------------------------------------------------------------------------


@torch.no_grad()
def protect_transport(net):
    """Limit incidental motion before binding brow hooks or caching the live field."""
    if getattr(net, "_cranial_guard", False):
        raise ValueError("Cranial guard already installed")
    A = net.A
    y = A.cf[:, 1:2]
    if y.shape != A.foot.shape or y.shape != net.gain.shape or not torch.isfinite(y).all():
        raise ValueError("Invalid cranial support geometry")
    # A raised brow can carry a child into the protected y <= -36 mm band.
    # Allow 2 mm of travel, then restore transport smoothly over 5 mm.
    mobility = _step((y + 34.0) / 5.0)
    if A.prior_delta:
        if A.rid.shape != (len(y),) or A.D.w.ndim != 2 or A.D.w.shape[1] != 1:
            raise ValueError("Invalid cranial parent map")
        # A stationary child can still inherit pose deltas from a shared parent.
        family = torch.ones_like(A.D.w)
        family.scatter_reduce_(0, A.rid[:, None], mobility, reduce="amin")
        A.D.w.mul_(family)
    A.foot.mul_(mobility)
    net.gain.mul_(mobility)
    net._cranial_guard = True


class LooseLock:
    @torch.no_grad()
    def __init__(self, A, neutral, W, idx, weight):
        self.fn = shade
        k = self.idx = torch.as_tensor(idx, dtype=torch.long, device=A.x.device)
        self.mix = torch.as_tensor(weight, dtype=A.x.dtype, device=A.x.device)
        self.x, self.cov, self.o, c = [a[k].clone() for a in neutral]
        self.color = A.c[k]
        self.H = A.low_order_H[k]
        self.offset = c - self.lobe(W)

    def lobe(self, W):
        cam = -(W[:3, :3].T @ W[:3, 3])
        return self.fn(self.color, self.H, normalize(self.x - cam, dim=1))

    def bind(self, field, W):
        v = (self.x, self.cov, self.o, (self.offset + self.lobe(W)).clamp(0.0, 2.0))

        def lerp_t(a, b):
            z = self.mix.view((-1,) + (1,) * (a.ndim - 1))
            return a.index_copy(0, self.idx, torch.lerp(a[self.idx], b, z))

        return tuple(lerp_t(a, b) for a, b in zip(field, v))


class Cranial(LooseLock):
    @torch.no_grad()
    def __init__(self, net, e, g, W, ids, mix):
        A = net.A
        self.fn = shade
        k = self.idx = torch.as_tensor(ids, dtype=torch.long, device=A.x.device)
        self.mix = torch.as_tensor(mix, dtype=A.x.dtype, device=A.x.device)
        assert torch.all(A.part[k] == 0) and self.mix.shape == k.shape
        assert torch.all((self.mix >= 0) & (self.mix <= 1))
        bare = {"final_skin": False} if hasattr(net, "recovery") else {}
        field = net.field(e, g, W, fade=False, **bare)[0]
        self.x, self.cov, self.o = [a[k].clone() for a in field[:3]]
        state = net.components(e, g, W)[0]
        self.p = state[0][k]
        ix = torch.searchsorted(A.face, k)
        assert torch.equal(A.face[ix], k)
        self.Q = state[3][ix].transpose(1, 2).contiguous()
        self.color = A.c[k]
        self.H = A.low_order_H[k]
        self.base = state[4][ix]
        self.damp = state[5][ix] if torch.is_tensor(state[5]) else state[5]
        M = A.finish
        j = torch.searchsorted(M.sel, k).clamp_max(len(M.sel) - 1)
        valid = M.sel[j] == k
        D = M.ix[j]
        X = self.p
        L = A.deformed_support[D]
        _, d, s = surface_coordinates(X - M.x0[j], M.s0[j], L, A.tangent_frame[D], X)
        drive = (d / 4.2).tanh() * M.m[j]
        compress = (-s[:, :2].mean(1, keepdim=True) * 2.7).tanh() * M.m[j]
        lam = M.state[j].tanh()
        blend = M.g[j] * valid[:, None]
        self.factor = (1.0 + drive * lam[:, :1] * 0.55) * blend
        self.sh = M.lobes[j].tanh()
        self.front = M.front
        diffuse = M.shading[j].tanh()
        gray = diffuse.mean(1, keepdim=True)
        self.shift = 0.30 * gray + 0.124 * (diffuse - gray)
        chroma = 0.051 * M.tone * lam[:, 3:4] * drive
        self.tint = blend * (0.132 * lam[:, 1:2] * drive + 0.13 * lam[:, 2:3] * compress + chroma)
        self.offset = 0.0
        err = (self.lobe(W) - field[3][k]).abs()
        assert err.max() < 0.0002

    def lobe(self, W):
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = normalize(cam - self.p, dim=-1)
        local = mv(self.Q, view)
        rgb = self.fn(self.color, self.H, normalize(-local, dim=1))
        rgb = ((rgb + self.base) * self.damp).clamp(0.0, 2.0)
        diff = local - self.front
        sh = self.sh
        direction = (diff * sh[:, :3]).sum(1, keepdim=True) * 0.122
        direction = direction + 0.08 * (
            diff[:, :1] * diff[:, 1:2] * sh[:, 3:4] + (diff[:, :1].square() - diff[:, 1:2].square()) * sh[:, 4:5]
        )
        return (rgb + self.factor * (self.shift + direction) + self.tint).clamp(0.0, 2.0)


class BrowGlint:
    @torch.no_grad()
    def __init__(self, A, *, broad: bool = False, family: bool = True):
        env = brow_envelope(A.x, A.part)
        y = A.c.mean(-1)
        ids = ((env > 0.20) & (y > 1.0)).nonzero().flatten()
        if not broad:
            ids = ids[y[ids] > 1.22]
            pos = A.x[ids]
            d2 = (pos[:, None, :] - pos[None, :, :]).square().sum(2)
            core = ((d2 > 0.0) & (d2 < 0.35**2)).any(1)
            if family:
                c = A.c[ids]
                sibling = (c[:, None, :] - c[None, :, :]).abs().amax(2) < 1.0e-5
                core = core | (sibling & (d2 < 1.5**2) & core[None, :]).any(1)
            ids = ids[core]
        self.ids = ids
        self.mix = ((y[ids] - 1.0) / 0.21).clamp(0.0, 1.0) * ((env[ids] - 0.2) / 0.55).clamp(0.0, 1.0)
        self.mix = self.mix[:, None]

    def apply(self, c: torch.Tensor) -> torch.Tensor:
        y = c[self.ids]
        z = (y.mean(1, keepdim=True) - 0.64).clamp_min(0.0)
        offset = self.mix * z.square() / (z + 0.15)
        return c.index_copy(0, self.ids, (y - offset).clamp_min(0.0))

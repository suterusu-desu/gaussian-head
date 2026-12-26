"""Oral cavity, dental arch finish, lining clearance, irradiance portal, wetline, and sublingual modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree
from torch.nn.functional import normalize


def _ramp(v: torch.Tensor) -> torch.Tensor:
    z = v.clamp(0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def _np_smooth(v: np.ndarray) -> np.ndarray:
    a = v.clip(0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def _separation(triangle: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    a, b, c = triangle.unbind(1)
    d, e, p = b - a, c - a, x - a
    dd, de, ee, dp, ep = [(u * v).sum(1) for u, v in ((d, d), (d, e), (e, e), (d, p), (e, p))]
    den = (dd * ee - de * de).clamp_min(1.0e-6)
    u = (ee * dp - de * ep) / den
    v = (dd * ep - de * dp) / den
    bary = torch.stack([1.0 - u - v, u, v], 1).clamp(0.0, 1.0)
    bary = bary / bary.sum(1, keepdim=True).clamp_min(1.0e-6)
    nearest = (triangle * bary.unsqueeze(2)).sum(1)
    return torch.linalg.vector_norm(x - nearest, dim=1)


# ---------------------------------------------------------------------------
# Cavity (audit/cavity.py)
# ---------------------------------------------------------------------------


class Cavity(nn.Module):
    def __init__(self, A):
        super().__init__()
        r = A.r
        tags = A.part.cpu().numpy()
        tri = A.b.cpu().numpy()
        F = r.F_np
        face = r.V_rest_np[F].astype("float64")
        z = face[tri, :, 2].mean(1)
        lining = np.flatnonzero((tags == 8) & (z > -64.0))
        tongue = np.flatnonzero((tags == 11) & (z > -79.0))
        ids = np.r_[lining, tongue]

        def bind(k, v, dt=torch.float32):
            self.register_buffer(k, torch.as_tensor(v, dtype=dt, device=A.x.device), persistent=False)

        bind("ids", ids, torch.long)
        bind("vtx", F[tri[ids]], torch.long)
        f = face[tri[lining]]
        p = A.x[lining].detach().cpu().numpy()
        st = (np.linalg.pinv((f[:, 1:] - f[:, :1]).transpose(0, 2, 1)) @ (p - f[:, 0])[:, :, None])[:, :, 0]
        b = np.column_stack([1.0 - st.sum(1), st]).clip(0.0, 1.0)
        b /= b.sum(1, keepdims=True)
        bind("bary", b)
        bind("freq", np.bincount(tri[lining])[tri[lining]])
        self.count = [len(lining), len(tongue)]
        arch = np.flatnonzero(((tags == 9) | (tags == 10)) & (z > -80.0))
        bind("arch", arch, torch.long)
        dc = A.c[arch].detach().amax(1).clamp(0.0, 1.0)
        bind("sun", 0.082 + 1.2 * dc)
        a = torch.as_tensor(z[arch], dtype=dc.dtype, device=dc.device)
        bind("shadow", _ramp((a + 76.0) / 14.0))

    def forward(self, V, x, cov, o, c, cover: bool = True, tint: bool = True, attach: bool = True, teeth: bool = True):
        j = self.ids
        P = x[j]
        D = cov[j]
        op = o[j]
        rgb = c[j]
        faces = V[self.vtx]
        mid = faces.mean(1)
        lining, tongue = faces.split(self.count)
        A, B = P.split(self.count)
        CA, CB = D.split(self.count)
        O, T = op.split(self.count)
        m, n = mid.split(self.count)
        w = _ramp((m[:, 2] + 54.0) / 10.0)
        q = _ramp((B[:, 2] + 64.0) / 9.0)
        if attach:
            off = B - n
            d = off.norm(dim=1)
            B = B - q[:, None] * _ramp((d - 1.6) / 2.0)[:, None] * 0.8 * off
        if cover:
            pos = (self.bary[:, :, None] * lining).sum(1)
            A = torch.lerp(A, pos, w[:, None] * 0.92)
            e = lining - m[:, None]
            DD = (e.transpose(1, 2) @ e) * (2.7 / (self.freq + 1.0))[:, None, None]
            CA = CA + w[:, None, None] * DD
            O = O + 0.87 * w * (1.0 - O)
        if tint:
            z = torch.cat([_ramp((m[:, 2] + 66.0) / 12.0), q])
            base = rgb.amax(1)
            k = (1.0 + (base / 0.068).square()).rsqrt()
            rgb = rgb * (1.0 - z * (1.0 - k))[:, None]
        if teeth:
            value = c[self.arch]
            k = (1.0 + (value.amax(1) / self.sun).pow(4.0)).rsqrt().sqrt()
            value = value * (1.0 - self.shadow * (1.0 - k))[:, None]
            c = c.index_copy(0, self.arch, value)
        return (
            x.index_copy(0, j, torch.cat([A, B])),
            cov.index_copy(0, j, torch.cat([CA, CB])),
            o.index_copy(0, j, torch.cat([O, T])),
            c.index_copy(0, j, rgb),
        )


# ---------------------------------------------------------------------------
# EnamelFinish -> ColorFinish -> ContactFinish -> OpticFinish -> IrradianceFinish
# -> VermilionFinish -> OcclusalFinish -> SublingualFinish
# ---------------------------------------------------------------------------


class EnamelFinish(nn.Module):
    def __init__(self, A, plate_path: Path):
        super().__init__()
        with np.load(plate_path) as D:
            def bind(k, v, dtype=torch.float32):
                self.register_buffer(k, torch.as_tensor(v, dtype=dtype, device=A.x.device), persistent=False)

            ids = D["ids"].astype(np.int64)
            tags = D["tags"]
            count = len(D["area"])
            assert len(ids) == len(np.unique(ids))
            assert np.array_equal(A.part[ids].detach().cpu().numpy(), tags)
            assert np.array_equal(np.flatnonzero(np.isin(A.part.detach().cpu().numpy(), (9, 10))), ids[:count])
            if np.max(np.abs(A.x[ids].detach().cpu().numpy() - D["coord"])) > 0.001:
                raise ValueError("Carrier layout mismatch, recompute finish")
            for k in ("guide", "basis", "support", "op", "bias", "power", "limit", "area", "reach"):
                bind(k, D[k])
            bind("all_ids", ids, torch.long)
            bind("lip", D["lip"], torch.long)
            self.soft = float(D["soft"])
            self.count = int(count)
            self.counts = [self.count, len(ids) - self.count]
            j = ids[count:]
            bind("lining_tri", A.r.F_np[A.b[j].detach().cpu().numpy()], torch.long)
            bind("base", A.c[j].detach().amax(1))
            bind("eye", torch.eye(3))

    def forward(self, n, V, x, cov, o, c):
        i, j = self.all_ids.split(self.counts)
        lips = V[self.lip].flatten()
        jaw = V[n.arch].mean(0)
        centered = torch.cat([lips, jaw]) - self.guide
        z = centered @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        support = _ramp((distance - 0.83) / 1.80)
        geo = torch.cat([lips - n.oral_rest.flatten(), jaw - n.arch_c]) / 10.0
        gain = 1.0 + 0.53 * torch.tanh(n.lighting @ n.dentfeat(geo))
        rgb = c[i]
        lum = rgb.amax(1)
        peak = (lum - self.limit * gain).clamp_min(0.0)
        shrink = self.power * (peak - 0.072 * torch.tanh(peak / 0.072)) / lum.clamp_min(0.01)
        ivory, wet = self.bias.split(self.counts)
        rgb = (rgb * (1.0 - shrink).unsqueeze(1) + (ivory * gain).unsqueeze(1)).clamp(0.0, 2.0)
        r, g, b = rgb.unbind(1)
        shadow = 0.89 * _ramp((0.55 - r) / 0.35)
        rgb = torch.stack([r, g - shadow * (g - r + 0.01).clamp_min(0.0), b - shadow * (b - r + 0.02).clamp_min(0.0)], 1).clamp_min(0.0)
        offset = _separation(V[self.lining_tri], x[j])
        lining = c[j]
        y = lining.amax(1)
        gate_val = _ramp((lining[:, 1] - lining[:, 0] + 0.128) / 0.13) * _ramp((y - self.base + 0.06) / 0.16)
        weight = gate_val * _ramp((y - 0.26) / 0.27) * _ramp((offset - 0.52) / 0.77) * self.reach
        allowed = 1.0 - (self.soft + (0.98 - self.soft) * support) * weight
        lining = (lining + wet[:, None]).clamp(0.0, 2.0)
        c = c.index_copy(0, self.all_ids, torch.cat([rgb, lining]))
        op = torch.cat([o[i], o[j] * allowed]) * self.op
        o = o.index_copy(0, self.all_ids, op.clamp(0.0, 1.0))
        cov = cov.index_copy(0, i, cov[i] + self.area[:, None, None] * self.eye)
        return x, cov, o, c


class ColorFinish(EnamelFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path):
        super().__init__(A, plate_path)
        with np.load(dye_path) as D:
            if not np.array_equal(D["bias"], self.bias.detach().cpu().numpy()):
                raise ValueError("Pigment correction does not match plate")
            active = np.flatnonzero(np.abs(D["color"]).max(1) > 1.0e-6)
            rgb = D["color"][active]
            self.register_buffer("carriers", self.all_ids[active], persistent=False)
            self.register_buffer("colour", torch.tensor(rgb, device=A.x.device), persistent=False)
            self.register_buffer("weights", torch.tensor(active[active < self.count], device=A.x.device, dtype=torch.long), persistent=False)
            self.colour_counts = [len(self.weights), len(active) - len(self.weights)]

    def forward(self, n, V, x, cov, o, c):
        x, cov, o, c = super().forward(n, V, x, cov, o, c)
        ctr = V[n.arch].mean(0)
        geo = torch.cat([(V[n.lip] - n.oral_rest).flatten(), ctr - n.arch_c]) / 10.0
        gain = 1.0 + 0.53 * torch.tanh(n.lighting[self.weights] @ n.dentfeat(geo))
        tooth, soft = self.colour.split(self.colour_counts)
        delta = torch.cat([tooth * gain[:, None], soft])
        rgb = (c[self.carriers] + delta).clamp(0.0, 2.0)
        return x, cov, o, c.index_copy(0, self.carriers, rgb)


class OralSupport(nn.Module):
    """Exact port of audit/arch16/support_b.py (variant='roll')."""

    def __init__(self, A, blade: bool = True, lining: bool = True, surface: bool = True, lip: bool = True):
        super().__init__()
        self.blade = blade
        self.lining = lining
        self.surface = surface
        self.lip = lip

        def bind(k, v, dtype=torch.float32):
            self.register_buffer(k, torch.as_tensor(v, dtype=dtype, device=A.x.device), persistent=False)

        long_t = torch.long
        tags = A.part.detach().cpu().numpy()
        face = A.r.F_np[A.b.detach().cpu().numpy()]
        xyz = A.r.V_rest_np[face].mean(1)
        px, py, pz = xyz.T
        dx = np.abs(px - 5.0)
        rest = A.x.detach().cpu().numpy()
        colour = A.c.detach().cpu().numpy()
        lower = (tags == 5) & (dx < 6.0) & (pz < -94.0) & (py < 76.0)
        upper = (tags == 4) & (dx < 6.0) & (pz < -94.0) & (py > 70.0)
        for name, side in [("upper_rim", upper), ("lower_rim", lower)]:
            bind(name, face[side].reshape(-1), long_t)
        j = np.flatnonzero((tags == 8) & (pz < -75.0) & (dx < 27.0) & (py > 54.0) & (py < 74.0))
        bind("wall", j, long_t)
        bind("plane", face[j], long_t)
        bind("extent", _np_smooth((-pz[j] - 75.0) / 10.0) * _np_smooth((27.0 - dx[j]) / 9.0))
        bind("sense", np.tanh((74.0 - py[j]) / 0.6))
        rim = np.flatnonzero(((tags == 5) | ((tags == 8) & (py > 73.1))) & (py < 85.0) & (pz < -72.0) & (dx < 24.0))
        bind("rim", rim, long_t)
        bind("lift", _np_smooth((85.0 - py[rim]) / 9.0) * _np_smooth((-pz[rim] - 72.0) / 9.0) * _np_smooth((24.0 - dx[rim]) / 9.0))
        bind("ey", [0.0, 1.0, 0.0])
        bind("incisal_center", [5.18, 72.44, -89.28])
        k = np.flatnonzero((tags == 11) & (rest[:, 2] < -63.0))
        bind("tongue", k, long_t)
        _, knn = cKDTree(rest[k]).query(rest[k], 28)
        bind("pigment", np.median(colour[k][knn], 1))
        bind("eye", np.eye(3))

    def forward(self, n, V, x, cov, o, c, support):
        hi = V[self.upper_rim, 1].mean()
        lo = V[self.lower_rim, 1].mean()
        gape = _ramp((lo - hi - 18.0) / 10.0)
        if self.lining:
            j = self.wall
            delta = (x[j, 1] - V[self.plane][:, :, 1].mean(1)) * self.sense
            uncertainty = (cov[j, 1, 1] + 0.35**2).sqrt()
            outside = 0.5 + 0.5 * torch.erf((delta - 0.65) / (1.41421356 * uncertainty))
            amount = gape * (0.14 + 0.82 * support)
            o = o.index_copy(0, j, o[j] * (1.0 - amount * self.extent * outside))
        v = V[n.arch]
        center = v.mean(0)
        R = n.localfit @ (v - center)
        k = self.tongue
        xyz = (x[k] - center) @ R.T + n.arch_c
        a, b, h = xyz.unbind(1)
        u = a - 5.0
        depth = -87.56 + 0.032 * u.square() + 0.16 * (b - 72.0) - h
        reach = _ramp((16.0 - u.abs()) / 6.0) * _ramp((b - 70.0) / 2.5) * _ramp((83.0 - b) / 6.0)
        if self.blade:
            beta = 0.79 * reach
            divisor = (depth.square() + 0.12).sqrt()
            press = beta * 0.5 * (depth + divisor)
            x = x.index_copy(0, k, x[k] + press[:, None] * R[2])
            amount = 0.3 * beta * (1.0 + depth / divisor)
            D = self.eye - amount[:, None, None] * torch.outer(R[2], R[2])
            cov = cov.index_copy(0, k, D @ cov[k] @ D.transpose(1, 2))
        if self.surface:
            rgb = c[k]
            mask = _ramp((b - 66.0) / 3.0) * _ramp((79.0 - b) / 3.0) * _ramp((depth + 6.0) / 4.0) * _ramp((19.0 - u.abs()) / 5.0)
            white = _ramp((rgb[:, 1] - 0.63) / 0.27) * _ramp((rgb[:, 1] - rgb[:, 0] + 0.34) / 0.22)
            target = self.pigment + 0.14 * torch.tanh((rgb - self.pigment) / 0.23)
            c = c.index_copy(0, k, torch.lerp(rgb, target, (0.88 * white * mask * gape)[:, None]).clamp(0.0, 2.0))
        if self.lip:
            lip = V[self.lower_rim].mean(0)
            offset = (lip - center) @ R.T + n.arch_c - self.incisal_center
            tension = _ramp((-offset[1] - 0.8) / 1.05)
            along = _ramp((-offset[2] - 4.1) / 1.3)
            d = 0.60 * tension * along * gape * self.lift
            x = x.index_copy(0, self.rim, x[self.rim] + d[:, None] * self.ey)
        return x, cov, o, c


class ContactFinish(ColorFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, upper: bool = True, lower: bool = False):
        super().__init__(A, plate_path, dye_path)
        self.contact = OralSupport(A, blade=lower, lining=upper, surface=lower, lip=lower)

    def forward(self, n, V, x, cov, o, c):
        x, cov, o, c = super().forward(n, V, x, cov, o, c)
        lips = V[self.lip].flatten()
        jaw = V[n.arch].mean(0)
        centered = torch.cat([lips, jaw]) - self.guide
        z = centered @ self.basis
        dist = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        score = _ramp((dist - 0.83) / 1.80)
        return self.contact(n, V, x, cov, o, c, score)


class OralOptics(nn.Module):
    def __init__(self, A, cheek: bool = True, seam: bool = True, tip: bool = True):
        super().__init__()
        self.cheek = cheek
        self.seam = seam
        self.tip = tip

        def bind(k, v, dtype=torch.float32):
            self.register_buffer(k, torch.as_tensor(v, dtype=dtype, device=A.x.device), persistent=False)

        tags = A.part.detach().cpu().numpy()
        tri = A.b.detach().cpu().numpy()
        F = A.r.F_np
        xyz = A.r.V_rest_np[F].mean(1)
        x, y, z = xyz[tri].T
        lat = np.abs(x - 5.0)
        if cheek:
            ids = np.flatnonzero((tags == 8) & (lat > 14.0) & (z < -55.0) & (y > 50.0) & (y < 94.0))
            skin = np.unique(tri[(tags == 0) & (lat > 11.0) & (z < -49.0) & (y > 39.0) & (y < 108.0)])
            links, lookup = np.unique(tri[ids], return_inverse=True)
            _, nearest = cKDTree(xyz[skin]).query(xyz[links], 7)
            bind("wall", ids, torch.long)
            bind("patch", F[skin[nearest]], torch.long)
            bind("lookup", lookup, torch.long)
            reach = _np_smooth((lat[ids] - 14.0) / 6.0) * _np_smooth((-z[ids] - 55.0) / 9.0) * _np_smooth((y[ids] - 50.0) / 7.0) * _np_smooth((94.0 - y[ids]) / 6.0)
            bind("reach", reach)
        if seam:
            j = np.flatnonzero((tags == 8) & (y > 73.4) & (y < 86.0) & (z < -72.0) & (lat < 29.0))
            bind("lining", j, torch.long)
            bind("mucosa", F[tri[j]], torch.long)
            bind("lining_dc", A.c[j].detach())
            reach = _np_smooth((y[j] - 73.4) / 1.8) * _np_smooth((86.0 - y[j]) / 4.0) * _np_smooth((-z[j] - 72.0) / 9.0) * _np_smooth((29.0 - lat[j]) / 8.0)
            bind("extent", reach)
        if tip:
            e = np.flatnonzero(tags == 9)
            bind("enamel", e, torch.long)
            bind("local", np.searchsorted(np.flatnonzero((tags == 9) | (tags == 10)), e), torch.long)
            bind("bound", (0.12 + A.c[e].detach().amax(1) * 1.12).clamp(0.26, 0.85))
        bind("I", np.eye(3))

    def forward(self, n, V, x, cov, o, c, support, rims, gain=None):
        a = V[rims.lower_rim].mean(0)
        b = V[rims.upper_rim].mean(0)
        gap = a[1] - b[1]
        free = support * _ramp((gap - 8.0) / 8.0)
        if self.cheek:
            j = self.wall
            t = V[self.patch]
            p, q, r = t.unbind(2)
            normal = normalize(torch.linalg.cross(q - p, r - p), dim=2)
            axis = normalize(normal.mean(1), dim=1)
            plane = (normal * t.mean(2)).sum(2).mean(1)
            delta = (x[j] * normal.mean(1)[self.lookup]).sum(1) - plane[self.lookup]
            h = axis[self.lookup]
            C = cov[j]
            var = (h[:, None] @ C @ h[:, :, None]).flatten()
            margin = 0.38 + 0.34 * (var + 0.012).sqrt()
            diff = delta + margin
            radius = (diff.square() + 0.072).sqrt()
            strength = self.reach * (0.18 + 0.81 * support)
            slide = 0.5 * (diff + radius) * strength
            x = x.index_copy(0, j, x[j] - slide[:, None] * h)
            factor = 0.21 * strength * (1.0 + diff / radius)
            J = self.I - factor[:, None, None] * h[:, :, None] * h[:, None, :]
            cov = cov.index_copy(0, j, J @ C @ J.transpose(1, 2))
        if self.seam:
            j = self.lining
            t = V[self.mucosa]
            pts = x[j]
            dy = t[:, :, 1].mean(1) - pts[:, 1]
            separation = _separation(t, pts)
            risk = _ramp((dy - 0.6) / 1.65) * _ramp((separation - 0.98) / 1.14)
            rgb = c[j]
            low = _ramp((self.lining_dc[:, 1] - rgb[:, 1] - 0.022) / 0.143)
            weight = free * self.extent * risk * low
            target = self.lining_dc + 0.065 * torch.tanh((rgb - self.lining_dc) / 0.21)
            c = c.index_copy(0, j, torch.lerp(rgb, target, weight[:, None]).clamp(0.0, 2.0))
            o = o.index_copy(0, j, o[j] * (1.0 - 0.63 * weight))
        if self.tip:
            j = self.enamel
            xx, yy, zz = (x[j] - n.maxilla).unbind(1)
            outer = _ramp(((xx - 5.0).abs() - 3.0) / 9.0) * _ramp((yy - 65.0) / 4.0)
            wall = _ramp((yy - 64.0) / 2.0) * _ramp((-zz - 67.0) / 2.0)
            variance = (0.176**2) * (0.22 + 0.78 * outer) * wall * free
            C = cov[j]
            K = C + 0.016 * self.I
            tr = K.diagonal(dim1=1, dim2=2).sum(1)
            moment = 0.5 * (tr.square() - K.square().sum((1, 2))).clamp_min(1.0e-6)
            ratio = (moment / (moment + variance * (2.0 * tr + 3.0 * variance))).sqrt()
            cov = cov.index_copy(0, j, C + variance[:, None, None] * self.I)
            o = o.index_copy(0, j, o[j] * (0.32 + 0.68 * ratio))
            if gain is None:
                ctr = V[n.arch].mean(0)
                geo = torch.cat([(V[n.lip] - n.oral_rest).flatten(), ctr - n.arch_c]) / 10.0
                gain = 1.0 + 0.53 * torch.tanh(n.lighting[self.local] @ n.dentfeat(geo))
            rgb = c[j]
            value = rgb.amax(1)
            excess = (value - self.bound * gain).clamp_min(0.0)
            shrink = 0.90 * (excess - 0.037 * torch.tanh(excess / 0.037)) / value.clamp_min(0.02)
            restore = 1.0 - free * wall * outer * shrink
            c = c.index_copy(0, j, rgb * restore[:, None])
        return x, cov, o, c


class OpticFinish(ContactFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, upper: bool = True, lower: bool = False, cheek: bool = True, seam: bool = True, tip: bool = True):
        super().__init__(A, plate_path, dye_path, upper=upper, lower=lower)
        self.optics = OralOptics(A, cheek=cheek, seam=seam, tip=tip)

    def forward(self, n, V, x, cov, o, c):
        x, cov, o, c = ColorFinish.forward(self, n, V, x, cov, o, c)
        lips = V[self.lip].flatten()
        jaw = V[n.arch].mean(0)
        z = (torch.cat([lips, jaw]) - self.guide) @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        score = _ramp((distance - 0.83) / 1.80)
        x, cov, o, c = self.contact(n, V, x, cov, o, c, score)
        return self.optics(n, V, x, cov, o, c, score, self.contact)


class OralIrradiance(nn.Module):
    def __init__(self, A):
        super().__init__()
        tags = A.part.detach().cpu().numpy()
        face = A.r.F_np[A.b.detach().cpu().numpy()]
        rest = A.r.V_rest_np[face].mean(1)
        mid = np.abs(rest[:, 0] - 5.0) < 5.0

        def bind(k, v, dtype=torch.long):
            self.register_buffer(k, torch.as_tensor(v, dtype=dtype, device=A.x.device), persistent=False)

        bind("upper", np.unique(face[(tags == 4) & mid]))
        bind("lower", np.unique(face[(tags == 5) & mid]))
        bind("incisal", [5.18, 72.44, -89.28], torch.float32)
        bind("ids", np.flatnonzero(((tags == 8) & (rest[:, 2] < -57.0)) | (tags == 10) | (tags == 9)))

    def band(self, n, V):
        def peak(v):
            return (v * torch.softmax(v * 4.0, 0)).sum()

        a, b = V[self.upper], V[self.lower]
        gap = (-peak(-b[:, 1]) - peak(a[:, 1])).clamp_min(0.02)
        front = -0.5 * (peak(-a[:, 2]) + peak(-b[:, 2]))
        arch = V[n.arch]
        ctr = arch.mean(0)
        R = n.localfit @ (arch - ctr)
        edge = (self.incisal - n.arch_c) @ R + ctr
        depth = (edge[2] - front).clamp_min(0.0)
        ratio = gap / (gap.square() + 4.0 * depth.square()).sqrt()
        return gap, front, ratio, depth

    def forward(self, n, V, x, c, support):
        gap, front, ratio, depth0 = self.band(n, V)
        j = self.ids
        depth = (x[j, 2] - front).clamp_min(0.0)
        fraction = gap / (gap.square() + 4.0 * depth.square()).sqrt()
        narrow = _ramp((0.298 - ratio) / 0.089)
        deep = _ramp((0.68 - ratio) / 0.24) * _ramp((depth0 - 13.0) / 2.9) * support
        active = (narrow + (1.0 - narrow) * deep) * _ramp((depth - 5.0) / 6.0)
        rgb = c[j]
        intensity = rgb.amax(1)
        excess = (intensity - 0.026 - fraction).clamp_min(0.0)
        reduction = active * (excess - 0.055 * torch.tanh(excess / 0.055)) / intensity.clamp_min(0.01)
        return c.index_copy(0, j, rgb * (1.0 - reduction)[:, None])


class IrradianceFinish(OpticFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, **options):
        super().__init__(A, plate_path, dye_path, **options)
        self.portal = OralIrradiance(A)

    def forward(self, n, V, x, cov, o, c):
        x, cov, o, c = super().forward(n, V, x, cov, o, c)
        pose = torch.cat([V[self.lip].flatten(), V[n.arch].mean(0)])
        z = (pose - self.guide) @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        return x, cov, o, self.portal(n, V, x, c, _ramp((distance - 0.83) / 1.80))


class WetLine(nn.Module):
    def __init__(self, A):
        super().__init__()

        def bind(name, value, dtype=torch.long):
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=A.x.device), persistent=False)

        ids = np.flatnonzero(A.part.detach().cpu().numpy() == 5)
        face = A.b.detach().cpu().numpy()[ids]
        F = A.r.F_np
        rest = A.r.V_rest_np[F[face]]
        y = rest.mean(1)
        n = np.cross(rest[:, 1] - rest[:, 0], rest[:, 2] - rest[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None].clip(0.0001)
        outer = np.unique(face[(n[:, 2] < -0.68) & (y[:, 1] > 75.0) & (y[:, 1] < 84.0)])
        if len(outer) < 14:
            raise ValueError("Insufficient lower-lip patch support")
        extent = _np_smooth((-n[:, 1] - 0.37) / 0.48) * _np_smooth((77.0 - y[:, 1]) / 1.6)
        extent *= _np_smooth((24.0 - abs(y[:, 0] - 5.0)) / 8.0) * _np_smooth((-y[:, 2] - 84.0) / 7.0)
        wet = np.flatnonzero(extent > 0.0)
        patch = F[outer]
        centers = A.r.V_rest_np[patch].mean(1)
        _, near = cKDTree(centers).query(y[wet], 14)
        facets, inverse = np.unique(face[wet], return_inverse=True)
        bind("ids", ids[wet])
        bind("scale", extent[wet], torch.float32)
        bind("patch", patch)
        bind("near", near)
        bind("facets", F[facets])
        bind("lookup", inverse)
        bind("eye", np.eye(3), torch.float32)

    def forward(self, V, x, cov, support):
        def normals(v):
            n = torch.linalg.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], dim=1)
            return normalize(n, dim=1, eps=0.0001)

        j = self.ids
        p = V[self.patch]
        a = x[j, None] - p.mean(1)[self.near]
        n = normals(p)[self.near]
        weights = torch.softmax(-0.19 * a.square().sum(2), 1)
        axis = normalize((n * weights[:, :, None]).sum(1), dim=1, eps=0.015)
        edge = (weights * (n * a).sum(2)).sum(1)
        C = cov[j]
        sigma = (axis[:, None] @ C @ axis[:, :, None]).flatten().clamp_min(0.0001).sqrt()
        outward = -normals(V[self.facets])[self.lookup, 2]
        mask = self.scale * _ramp((0.64 - outward) / 0.55) * _ramp((edge + 1.05) / 0.9) * support
        violation = edge + 0.64 + 0.45 * sigma
        radius = (violation.square() + 0.045).sqrt()
        slide = 0.5 * (violation + radius) * mask
        amount = 0.29 * mask * (1.0 + violation / radius)
        J = self.eye - amount[:, None, None] * axis[:, :, None] * axis[:, None, :]
        x = x.index_copy(0, j, x[j] - slide[:, None] * axis)
        cov = cov.index_copy(0, j, J @ C @ J.transpose(1, 2))
        return x, cov


class VermilionFinish(IrradianceFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, wetline: bool = True, **options):
        super().__init__(A, plate_path, dye_path, **options)
        self.wetline = WetLine(A) if wetline else None

    def forward(self, n, V, x, cov, o, c):
        x, cov, o, c = super().forward(n, V, x, cov, o, c)
        if self.wetline is not None:
            pose = torch.cat([V[self.lip].flatten(), V[n.arch].mean(0)])
            z = (pose - self.guide) @ self.basis
            distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
            support = _ramp((distance - 0.83) / 1.80)
            x, cov = self.wetline(V, x, cov, support)
        return x, cov, o, c


def _chart(p: torch.Tensor):
    u, y, z = p.unbind(-1)
    u = u - 5.0
    return u, y - 72.0, z + 89.0 - 0.032 * u.square()


def _travel(p: torch.Tensor, seat, pressure):
    u, y, z = _chart(p)
    cap = _ramp((17.0 - u.abs()) / 5.0) * _ramp((z + 6.0) / 4.0) * _ramp((12.0 - z) / 5.0)
    cap = cap * _ramp((y + 8.0) / 5.0) * _ramp((10.0 - y) / 4.0)
    T = 0.8 * z + 0.6 * y
    depth = -0.6993 - 0.026205 * u - 0.00159 * u.square() - 0.1032 * T - 0.6 * z + 0.8 * y
    g = 0.04050384 * u - 0.026205
    norm = (g.square() + 0.73808**2 + 0.68256**2).sqrt()
    delta = (depth + 0.17) / norm
    press = 0.5 * (delta + (delta.square() + 0.085).sqrt())
    excess = (press - 3.75).clamp_min(0.0)
    press = press - excess + excess / (1.0 + excess / 0.75)
    span = _ramp((15.5 - u.abs()) / 6.4) * _ramp((T + 3.9) / 3.8) * _ramp((13.0 - T) / 4.0)
    a = pressure * span * press / norm
    return torch.stack([-a * g, -seat * cap - 0.73808 * a, 0.68256 * a], -1)


class OcclusalFinish(VermilionFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, cal_path: Path | None = None, seat: bool = True, relief: bool = True, pigment: bool = False, tissue: bool = False, **options):
        super().__init__(A, plate_path, dye_path, **options)
        self.seat = seat
        self.relief = relief
        self.pigment = pigment
        self.tissue = tissue

        def bind(k, v, dtype=torch.float32):
            self.register_buffer(k, torch.as_tensor(v, device=A.x.device, dtype=dtype), persistent=False)

        tags = A.part.detach().cpu().numpy()
        bind("mandible", np.flatnonzero(tags == 10), torch.long)
        basis = np.eye(3, dtype="f") * 0.32
        bind("steps", np.vstack([np.zeros((1, 3)), basis, -basis]))
        if pigment or tissue:
            assert cal_path is not None
            with np.load(cal_path) as d:
                if pigment:
                    ids = np.flatnonzero(np.isin(tags, [9, 10]))[d["enamel"]]
                    bind("crown", ids, torch.long)
                    bind("width", np.where(tags[ids] == 9, 0.089, 0.11)[:, None])
                    for k in ("light", "near"):
                        bind(k, d[k], torch.long)
                    for k in ("weight", "tone", "authority"):
                        bind(k, d[k])
                if tissue:
                    if not np.all(tags[d["blade"]] == 11) or not np.all(tags[d["linked"]] == 11):
                        raise ValueError("Rebuild calibration for tongue layout")
                    if np.max(np.abs(A.x.detach().cpu().numpy()[d["blade"]] - d["origin"])) > 0.001:
                        raise ValueError("Rebuild calibration for tongue positions")
                    for k in ("blade", "linked"):
                        bind(k, d[k], torch.long)
                    for k in ("budget", "wet", "confidence"):
                        bind(k, d[k])

    def modify(self, n, V, x, cov, o, c):
        v = V[n.arch]
        center = v.mean(0)
        R = n.localfit @ (v - center)
        lips = V[self.lip].flatten()
        z = (torch.cat([lips, center]) - self.guide) @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        support = _ramp((distance - 0.83) / 1.80)
        rim = V[self.contact.lower_rim].mean(0)
        gap = rim[1] - V[self.contact.upper_rim, 1].mean()
        if self.tissue:
            raw = (x[self.blade] - center) @ R.T + n.arch_c
        if self.seat or self.relief:
            h = ((rim - center) @ R.T + n.arch_c)[1] - 72.0
            d = 0.46 * (1.0 - torch.tanh((h + 0.58) / 1.10)) * _ramp((gap - 24.0) / 8.5) * support if self.seat else 0.0
            e = 0.65 * support * _ramp((gap - 20.0) / 9.0) if self.relief else 0.0
            k = self.contact.tongue
            p = (x[k] - center) @ R.T + n.arch_c
            travel = _travel(p[:, None] + self.steps, d, e)
            delta, plus, minus = travel.split([1, 3, 3], dim=1)
            J = self.eye + R.T @ ((plus - minus).transpose(1, 2) / 0.64) @ R
            cov = cov.index_copy(0, k, J @ cov[k] @ J.transpose(1, 2))
            x = x.index_copy(0, k, x[k] + delta[:, 0] @ R)
            if self.seat:
                i = self.mandible
                x = x.index_copy(0, i, x[i] - d * R[1])
        free = support * _ramp((gap - 13.0) / 9.0)
        if self.pigment:
            geo = torch.cat([lips - n.oral_rest.flatten(), center - n.arch_c]) / 10.0
            g = 1.0 + 0.53 * torch.tanh(n.lighting[self.light] @ n.dentfeat(geo))
            gain = (g[self.near] * self.weight).sum(1)
            rgb = c[self.crown]
            diff = rgb - self.tone * gain[:, None]
            scale = 0.82 * free * self.authority
            c = c.index_copy(0, self.crown, rgb - scale[:, None] * (diff - self.width * torch.tanh(diff / self.width)))
        if self.tissue:
            j = self.blade
            u, y, z = _chart(raw)
            near = (c[self.linked, 0].clamp(0.0, 0.86) * self.budget).sum(1)
            gain = (near / self.wet[:, 0].clamp_min(0.13)).clamp(0.45, 1.25)
            pigment = self.wet * (0.43 + 0.57 * gain)[:, None]
            margin = _ramp((17.0 - u.abs()) / 6.0) * _ramp((12.0 - z) / 6.0) * _ramp((z + 4.0) / 3.0)
            reach = margin * _ramp((y + 9.0) / 6.0) * _ramp((10.0 - y) / 4.0) * (0.44 + 0.56 * _ramp((y + 4.0) / 3.0))
            factor = 0.93 * free * reach * self.confidence
            rgb = c[j]
            diff = rgb - pigment
            c = c.index_copy(0, j, rgb - factor[:, None] * (diff - 0.121 * torch.tanh(diff / 0.121)))
        return x, cov, o, c

    def forward(self, n, V, x, cov, o, c):
        return self.modify(n, V, *super().forward(n, V, x, cov, o, c))


class SublingualFinish(OcclusalFinish):
    def __init__(self, A, plate_path: Path, dye_path: Path, cal_path: Path, split: bool = True, tissue: bool = True, pigment: bool = True, **options):
        super().__init__(A, plate_path, dye_path, cal_path, tissue=tissue, pigment=pigment, **options)
        self.split_pressure = split

        def bind(name, x, dtype=torch.float32):
            self.register_buffer(name, torch.as_tensor(x, dtype=dtype, device=A.x.device), persistent=False)

        tags = A.part.detach().cpu().numpy()
        face = A.r.F_np[A.b.detach().cpu().numpy()]
        if split:
            x, y, z = A.r.V_rest_np[face].mean(1).T
            extent = _np_smooth((24.0 - abs(x - 5.0)) / 12.0) * _np_smooth((87.0 - y) / 9.0) * _np_smooth((-z - 78.0) / 12.0)
            lower = (tags == 5) | ((tags == 8) & (y > 73.1)) | ((tags == 0) & (y > 76.0))
            ids = np.flatnonzero((extent > 0.0) & lower)
            bind("redline", ids, torch.long)
            bind("falloff", extent[ids])
            bind("down", [0.0, 1.0, 0.0])
        if tissue:
            bind("blade_faces", face[self.blade.detach().cpu().numpy()], torch.long)
        if pigment:
            i = torch.as_tensor(np.flatnonzero(tags[self.crown.detach().cpu().numpy()] == 10), dtype=torch.long, device=A.x.device)
            for k in ["crown", "near", "weight", "authority", "tone"]:
                setattr(self, k, getattr(self, k)[i])
            bind("residual", [0.007, 0.011, 0.007])

    def _radiance(self, n, V, x, c, center, R, support, gap):
        if self.tissue:
            j = self.blade
            u, y, z = _chart((x[j] - center) @ R.T + n.arch_c)
            faces = V[self.blade_faces]
            normal = normalize(torch.linalg.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0], dim=1), dim=1, eps=0.001)
            ventral = _ramp((normal[:, 1] + 0.38) / 1.1)
            rgb = c[j]
            outside = _ramp((1.0 - z) / 5.0)
            rim = _ramp((y + 3.6) / 4.4) * _ramp((17.0 - z) / 8.0)
            fold = outside * ventral
            recessed = (1.0 - outside) * rim
            nearby = (c[self.linked, 0].clamp(0.0, 0.86) * self.budget).sum(1)
            tone = (nearby / self.wet[:, 0].clamp_min(0.13)).clamp(0.58, 1.19)
            shade = 1.0 - 0.14 * fold - 0.23 * recessed * (0.63 + 0.37 * ventral)
            base = self.wet * ((0.53 + 0.47 * tone) * shade)[:, None]
            delta = rgb - base
            width = (0.19 - 0.12 * fold - 0.07 * recessed)[:, None]
            bright = _ramp((rgb[:, 1] - 0.49) / 0.32) * _ramp((rgb[:, 1] - rgb[:, 0] + 0.35) / 0.2)
            risk = torch.maximum(rim, outside * (0.54 + 0.46 * ventral))
            limit = torch.maximum(bright * _ramp((y + 6.0) / 5.0) + 0.3 * fold, 0.68 * recessed + outside * (0.39 + 0.61 * ventral)).clamp(0.0, 1.0)
            weight = _ramp((gap - 13.0) / 8.0) * support * self.confidence * torch.maximum(limit, bright * risk)
            c = c.index_copy(0, j, rgb - weight[:, None] * (delta - width * torch.tanh(delta / (1.5 * width))))
        if self.pigment:
            geo = torch.cat([(V[self.lip] - n.oral_rest).flatten(), center - n.arch_c]) / 10.0
            g = 1.0 + 0.53 * torch.tanh(n.lighting[self.light] @ n.dentfeat(geo))
            gain = (g[self.near] * self.weight).sum(1)
            rgb = c[self.crown]
            diff = rgb - self.tone * gain[:, None] - self.residual
            scale = 0.90 * _ramp((gap - 15.0) / 10.0) * support * self.authority
            c = c.index_copy(0, self.crown, rgb - scale[:, None] * (diff - 0.065 * torch.tanh(diff / 0.12)))
        return c

    def modify(self, n, V, x, cov, o, c):
        v = V[n.arch]
        center = v.mean(0)
        R = n.localfit @ (v - center)
        lips = V[self.lip].flatten()
        z = (torch.cat([lips, center]) - self.guide) @ self.basis
        distance = torch.linalg.vector_norm(self.support - z, dim=1).amin()
        support = _ramp((distance - 0.83) / 1.80)
        rim = V[self.contact.lower_rim].mean(0)
        gap = rim[1] - V[self.contact.upper_rim, 1].mean()
        p0 = (rim - center) @ R.T + n.arch_c
        h = p0[1] - 72.0
        if self.seat or self.relief:
            d = 0.46 * (1.0 - torch.tanh((h + 0.58) / 1.10)) * _ramp((gap - 24.0) / 8.5) * support if self.seat else 0.0
            if self.split_pressure:
                d = 0.38 * d
            e = 0.65 * support * _ramp((gap - 20.0) / 9.0) if self.relief else 0.0
            k = self.contact.tongue
            p = (x[k] - center) @ R.T + n.arch_c
            travel = _travel(p[:, None] + self.steps, d, e)
            delta, plus, minus = travel.split([1, 3, 3], dim=1)
            J = self.eye + R.T @ ((plus - minus).transpose(1, 2) / 0.64) @ R
            cov = cov.index_copy(0, k, J @ cov[k] @ J.transpose(1, 2))
            x = x.index_copy(0, k, x[k] + delta[:, 0] @ R)
            if self.seat:
                i = self.mandible
                x = x.index_copy(0, i, x[i] - d * R[1])
        if self.split_pressure:
            tension = _ramp((gap - 23.0) / 7.0) * _ramp((1.0 - h) / 2.25) * _ramp((-p0[2] - 92.68) / 2.1)
            step = 0.70 * tension * (0.23 + 0.77 * support)
            axis = 0.36 * R[1] + 0.64 * self.down
            j = self.redline
            x = x.index_copy(0, j, x[j] + step * self.falloff[:, None] * axis)
        c = self._radiance(n, V, x, c, center, R, support, gap)
        return x, cov, o, c

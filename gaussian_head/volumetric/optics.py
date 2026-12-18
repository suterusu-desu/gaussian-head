"""Physical corneal refraction, ocular photometry, factored angular reflection, sky, prism, and stroma."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_rig import CORNEAL_APEX_INDEX, LIMBUS_POINT_INDEX, SCLERA_SIDE_INDICES
from .raster import T, project, smooth


def unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1, eps=1.0e-8)


def _np_unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-7)


def anatomy(r):
    """Fit corneal anterior cap centers, axes, radii, and limbus cosines from GNM markers."""
    names = ("right", "left")
    p = r.V_rest_np.astype(float)
    c = np.stack([p[list(SCLERA_SIDE_INDICES[n])].mean(0) for n in names])
    a = np.stack([p[CORNEAL_APEX_INDEX[n]] for n in names])
    l = np.stack([p[LIMBUS_POINT_INDEX[n]] for n in names])
    normal = _np_unit(a - c)
    R = np.sum((a - l) ** 2, axis=-1) / (2.0 * np.sum((a - l) * normal, axis=-1))
    center = a - normal * R[:, None]
    limit = np.sum((l - center) * normal, axis=-1) / R
    return c, normal, R, center, limit


# ---------------------------------------------------------------------------
# Finite-distance meridional corneal ray bundle & Jacobian (ray_bundle)
# ---------------------------------------------------------------------------


def ray_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x * y).sum(-1, keepdim=True)


def ray_vec(x: torch.Tensor) -> torch.Tensor:
    return x.square().sum(-1, keepdim=True).clamp_min(1.0e-14).sqrt()


def ray_out(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(-1) * y.unsqueeze(-2)


def ray_tangent(axis: torch.Tensor, X: torch.Tensor):
    z = ray_dot(axis, X)
    u = X - z * axis
    r = ray_vec(u)
    return z, r, u / r


def meridional_optics(theta, b, d, R, index):
    st, ct = theta.sin(), theta.cos()
    length = ((d - R * ct).square() + (R * st).square()).sqrt()
    m = d / (index * length)
    sinbeta = m * st
    cosbeta = (1.0 - sinbeta.square()).clamp_min(1.0e-6).sqrt()
    beta_prime = m * (ct - d * R * st.square() / length.square()) / cosbeta
    sn = st * cosbeta - ct * sinbeta
    cs = ct * cosbeta + st * sinbeta
    tan = sn / cs.clamp_min(1.0e-5)
    h = R * ct - b
    rad = R * st - h * tan
    slope = R * (ct + st * tan) - h * (1.0 + tan.square()) * (1.0 - beta_prime)
    return rad, slope, tan, st, ct


def in_material(X, n, R, index, b, axial, I):
    z, r, t = ray_tangent(n, X)
    st = (r / R).clamp(0.0, 0.983)
    ct = (1.0 - st.square()).sqrt()
    sb = st / index
    cb = (1.0 - sb.square()).sqrt()
    tan = (st * cb - ct * sb) / (ct * cb + st * sb)
    h = R * ct - b
    k = 1.0 - ct / (index * cb)
    a = r - h * tan
    da = 1.0 + st * tan / ct - h * (1.0 + tan.square()) * k / (R * ct)
    perp = I - ray_out(n, n) - ray_out(t, t)
    J = ray_out(t, t * da + n * (axial * tan)) + ray_out(n, n * axial) + perp * (a / r).unsqueeze(-1)
    return n * b + t * a, J


def bundle(X, v, d, R, index, I, depth=0.38, iterations: int = 5):
    b, a, t = ray_tangent(v, X)
    theta = (a / ((R + (index - 1.0) * b) / index).clamp_min(0.5)).clamp(0.0, 0.967).asin()
    for _ in range(iterations):
        pred, slope, tan, st, ct = meridional_optics(theta, b, d, R, index)
        theta = (theta - (pred - a) / slope.clamp_min(0.32)).clamp(0.0, 1.48)
    pred, slope, tan, st, ct = meridional_optics(theta, b, d, R, index)
    grad = (t - tan * v) / slope.clamp_min(0.32)
    u = R * st
    w = R * ct
    bp = b + depth * (w - b)
    ratio = (d - bp) / (d - w)
    ap = u * ratio
    db = (1.0 - depth) * v - (depth * u) * grad
    da = w * ratio * grad - u / (d - w) * (db + u * ratio * grad)
    J = ray_out(v, db) + ray_out(t, da) + (I - ray_out(v, v) - ray_out(t, t)) * (ap / a).unsqueeze(-1)
    point = t * ap + v * bp
    normal = v * ct + t * st
    return point, J, normal, slope, (pred - a).abs()


# ---------------------------------------------------------------------------
# Corneal refraction Lens & oculus Calibration / Intrinsic
# ---------------------------------------------------------------------------


def _oculus_gradient(t: torch.Tensor) -> torch.Tensor:
    u = t.clamp(0.0, 1.0)
    return 6.0 * u * (1.0 - u)


def oculus_correction(x, s, normal, delta, J, I):
    z = (x * normal).sum(1, keepdim=True)
    t = x - normal * z
    r = t.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
    vr = (9.2 - r) / 3.54
    vz = (z - 5.1) / 3.0
    ar, az = smooth(vr), smooth(vz)
    w = ar * az
    dw = ar * _oculus_gradient(vz) * normal / 3.0 - az * _oculus_gradient(vr) * (t / r) / 3.54
    u = delta + (J @ (x - 11.0 * normal).unsqueeze(-1)).squeeze(-1)
    A = I + w.unsqueeze(2) * J + u.unsqueeze(2) * dw.unsqueeze(1)
    return (x + w * u, A @ s @ A.transpose(1, 2)), A


class Calibration(nn.Module):
    def __init__(self, A):
        super().__init__()
        self.eye = torch.arange(2, device=A.x.device).repeat_interleave(
            torch.tensor([len(A.eye_r), len(A.eye_l)], device=A.x.device)
        )
        self.eye3 = A.I
        self.align = nn.Sequential(
            nn.Linear(10, 56, device=A.x.device),
            nn.SiLU(),
            nn.Linear(56, 36, device=A.x.device),
            nn.SiLU(),
            nn.Linear(36, 12, device=A.x.device),
        )
        self.size = A.x.new_tensor([1.05, 0.92, 0.45, 0.075, 0.065, 0.09, 0.065, 0.092, 0.086, 0.05, 0.05, 0.09])
        nn.init.zeros_(self.align[-1].weight)
        nn.init.zeros_(self.align[-1].bias)

    def forward(self, x, cov, feats, center, n, Q):
        shape = self.align(feats).tanh()
        response = shape * self.size
        d = (Q @ response[:, :3, None]).squeeze(2)
        J = Q @ response[:, 3:].reshape(2, 3, 3) @ Q.transpose(1, 2)
        i = self.eye
        (v, s), _ = oculus_correction(x - center[i], cov, n[i], d[i], J[i], self.eye3)
        return v + center[i], s, 0.00019 * shape.square().mean()

    def groups(self):
        return [(list(self.align.parameters()), 0.0023)]


class Intrinsic(nn.Module):
    def __init__(self, A):
        super().__init__()
        n = len(A.globe)
        self.register_buffer("target", A.x.new_zeros((n, 3)))
        self.register_buffer("weight", A.x.new_zeros((n, 1)))
        self.register_buffer("confidence", A.x.new_zeros((n, 1)))
        self.adjust = nn.Parameter(A.x.new_zeros((n, 4)))

    def prepare(self, d):
        for key in ("target", "weight", "confidence"):
            q = getattr(self, key)
            q.copy_(q.new_tensor(d[key]))

    def forward(self, base):
        u = self.adjust.tanh()
        b = u[:, :3]
        f = self.weight * (1.0 - 0.18 * u[:, 3:4]).clamp(0.0, 1.23)
        observed = self.target + 0.14 * b + 0.063 * b.mean(1, keepdim=True)
        delta = observed - base
        shade = delta.mean(1, keepdim=True)
        toned = base + f.clamp(0.0, 1.0) * (delta - 0.421 * shade)
        return toned, 0.00091 * u.square().mean()

    def groups(self):
        return [([self.adjust], 0.0075)]


class Lens(nn.Module):
    def __init__(self, A):
        super().__init__()
        r = A.r
        dev = r.device
        self.idx = A.globe
        self.eye = torch.arange(2, device=dev).repeat_interleave(
            torch.tensor([len(A.eye_r), len(A.eye_l)], device=dev)
        )
        names = ("right", "left")
        self.sclera = torch.as_tensor([SCLERA_SIDE_INDICES[n] for n in names], device=dev)
        self.apex = torch.as_tensor([CORNEAL_APEX_INDEX[n] for n in names], device=dev)
        c, n, R, _, lim = anatomy(r)
        self.R = T(R[:, None], device=dev)
        self.limit = T(lim[:, None], device=dev)
        self.id = torch.eye(3, device=dev)
        axis = T(n, device=dev)[self.eye]
        z, rad, _ = ray_tangent(axis, A.x[self.idx] - T(c, device=dev)[self.eye])
        q = smooth((6.15 - rad) / 1.62) * smooth((z - 7.8) / 1.8)
        self.center = (q[:, 0] > 0.0001).nonzero().flatten()
        self.fraction = q[self.center]
        self.side = self.eye[self.center]
        self.pupil = self.idx[self.center]
        self.curvature = nn.Parameter(T([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], device=dev))
        self.ocular = nn.Parameter(torch.zeros((len(self.idx), 9), device=dev))
        self.adapt = nn.Sequential(
            nn.Linear(10, 40, device=dev),
            nn.SiLU(),
            nn.Linear(40, 12, device=dev),
            nn.Tanh(),
        )
        self.gain = nn.Parameter(torch.zeros((12, len(self.idx)), device=dev))
        self.axisp = T([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], device=dev)
        self.warm = T([[0.34, 0.03, -0.24]], device=dev)
        self.bent = T([0.95, 1.0, 1.08], device=dev)
        self.sym = T([[-1.0], [1.0]], device=dev)

    def forward(self, x, cov, o, c, V, W):
        center = V[self.sclera].mean(1)
        delta = V[self.apex] - center
        n = unit(delta)
        axis = unit(torch.cross(n, self.axisp, dim=-1))
        second = torch.cross(axis, n, dim=-1)
        local = torch.stack([axis, second, n], -1)
        cam = -(W[:3, :3].T @ W[:3, 3])
        calibration = self.curvature.tanh()
        radius = self.R + 0.62 * calibration[:, 0:1]
        C = V[self.apex] - n * radius
        view = unit(cam - C)
        D = ray_vec(cam - C)
        eye = self.eye
        feats = torch.cat([n, view, (view * n), self.sym], -1)
        a = self.adapt(feats)
        ac = a @ self.gain
        illum = torch.cat([ac[0, : self.split], ac[1, self.split :]])[:, None]
        gain = 0.29 * torch.tanh(illum)
        ix = self.idx
        y = self.ocular.tanh()
        X = x[ix] + 0.39 * (local[eye] @ y[:, :3, None]).squeeze(-1)
        S = cov[ix] * torch.exp(0.73 * y[:, 3:4, None])
        opacity = torch.sigmoid(torch.logit(o[ix].clamp(1.0e-5, 0.99999)) + 2.6 * y[:, 4])
        tone = 0.52 * y[:, 5:6] + 0.14 * y[:, 6:9]
        L = (c[ix] + tone + gain * self.bent).clamp(0.0, 1.5)
        q = self.center
        s = self.side
        N = n[s]
        R = radius[s]
        incident = view[s]
        dist = D[s]
        rel = X[q] - C[s]
        axis_z = ray_dot(rel, N)
        eta = 1.336
        depth = R - (2.53 + 0.48 * calibration[s, 1:2]) + 0.24 * (axis_z - R + 1.41)
        material, back = in_material(rel, N, R, eta, depth, 0.24, self.id)
        ref = 0.46 + 0.16 * calibration[s, 2:3]
        Y, J, normal, slope, miss = bundle(material, incident, dist, R, eta, self.id, depth=ref)
        trust = smooth((ray_dot(normal, N) - self.limit[s] + 0.17) / 0.16)
        trust = trust * smooth((slope - 0.36) / 1.45) * smooth((1.45 - miss) / 1.4)
        trust = trust * smooth((ray_dot(incident, N) + 0.05) / 0.39)
        mix = self.fraction * trust
        E = torch.lerp(self.id, J @ back, mix[:, :, None])
        U = E @ S[q] @ E.transpose(1, 2)
        S = S.index_copy(0, q, U)
        X = X.index_copy(0, q, torch.lerp(X[q], C[s] + Y, mix))
        penalty = 0.00051 * y.square().mean() + 0.00028 * self.gain.square().mean() + 0.00017 * calibration.square().mean()
        if hasattr(self, "calibrate"):
            X, S, drift = self.calibrate(X, S, feats, center, n, local)
            penalty = penalty + drift
        return (x.index_copy(0, ix, X), cov.index_copy(0, ix, S), o.index_copy(0, ix, opacity), c.index_copy(0, ix, L)), penalty

    def groups(self):
        return [([self.ocular], 0.012), ([self.gain], 0.006), ([self.curvature], 0.0042), (list(self.adapt.parameters()), 0.002)]


def attach_lens(net):
    A = net.A
    net.fmt["lens"] = True
    A.physical_eye = True
    net.lens = Lens(A)
    net.lens.split = len(A.eye_r)
    return net


def upgrade_ocular(net):
    assert hasattr(net, "lens")
    A = net.A
    net.lens.calibrate = Calibration(A)
    net.reflection.intrinsic = Intrinsic(A)
    net.fmt["ocular_photometry"] = True
    return net


# ---------------------------------------------------------------------------
# Reflection, Window, Beam, Sclera, Pigment, Incident, Scatter, PupilLight
# ---------------------------------------------------------------------------


class Reflection(nn.Module):
    def __init__(self, A):
        super().__init__()
        self.idx = A.globe
        r = A.r
        dev = r.device
        self.ids = torch.arange(2, device=dev).repeat_interleave(
            torch.tensor([len(A.eye_r), len(A.eye_l)], device=dev)
        )
        c, n, R, C, lim = anatomy(r)
        self.C = T(c, device=dev)
        self.n = T(n, device=dev)
        self.R = T(R[:, None], device=dev)
        self.cap = T(lim[:, None], device=dev)
        self.origin = T(np.linalg.norm(C - c, axis=-1)[:, None], device=dev)
        self.apex = torch.tensor([17689, 17303], device=dev)
        self.up = T([0.0, 1.0, 0.0], device=dev).expand(2, 3)
        self.lr = T([[-1.0], [1.0]], device=dev)
        spec_path = A.ctx.resolve_calibration("specular_init", "poses3/specular.npz", required=False)
        if spec_path is not None and spec_path.is_file():
            params = T(np.load(spec_path)["x"], device=dev)
        else:
            params = torch.zeros(13, dtype=torch.float32, device=dev)
        self.register_buffer("cal", params)
        self.front = T([0.0, 0.0, -1.0], device=dev)
        self.align = nn.Sequential(nn.Linear(5, 40, device=dev), nn.SiLU(), nn.Linear(40, 4, device=dev))
        nn.init.zeros_(self.align[-1].weight)
        nn.init.zeros_(self.align[-1].bias)
        self.lobes = nn.Parameter(torch.zeros((1, 3, 28, 28), device=dev))
        self.ambient = nn.Parameter(torch.zeros((len(self.idx), 4), device=dev))
        self.lateral = nn.Parameter(torch.zeros((len(self.idx), 4), device=dev))
        self.eye_axis = unit(A.x[self.idx] - self.C[self.ids])
        self.front_share = smooth(((self.eye_axis * self.n[self.ids]).sum(1, keepdim=True) - 0.60) / 0.31)
        self.eta = T([0.9, 1.0, 1.11], device=dev)
        self.spread = nn.Parameter(T([0.0], device=dev))

    def frame(self, V, W):
        p = self.cal
        first = unit(torch.cat([p[:2], self.front[2:]]))
        L = unit(p[2] * first + (1.0 - p[2]) * (first @ W[:3, :3]))
        n = unit(V[self.apex] - self.C)
        C = self.C + self.origin * n
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = unit(cam - C)
        H = unit(view + L)
        t = unit(torch.cross(H, self.up, dim=1))
        b = torch.cross(t, H, dim=1)
        features = torch.cat([n[:, :2], view[:, :2], self.lr], 1)
        offset = features @ p[3:].reshape(-1, 2)
        correction = self.align(features).tanh()
        z = offset + 0.85 * correction[:, :2]
        H = unit(H + (t * z[:, 0:1] + b * z[:, 1:]) / self.R)
        T0 = unit(torch.cross(H, self.up, dim=1))
        T1 = torch.cross(T0, H, dim=1)
        return cam, n, C, H, T0, T1, correction

    def forward(self, x, V, W, c):
        cam, n, C, H, t, b, change = self.frame(V, W)
        ix = self.idx
        s = self.ids
        v = unit(cam - x[ix])
        u = x[ix] - C[s]
        a = (u * v).sum(1, keepdim=True)
        rem = self.R[s].square() - (u * u).sum(1, keepdim=True) + a.square()
        disp = rem.clamp_min(1.0e-4).sqrt() - a
        normal = unit(u + disp * v)
        cos_n = (normal * n[s]).sum(1, keepdim=True)
        active = smooth((cos_n - self.cap[s] + 0.018) / 0.07) * smooth(rem * 0.30)
        scale = 1.0 + 0.18 * change[:, 2:3] + 0.11 * self.spread.tanh()
        du = (normal * t[s]).sum(1, keepdim=True)
        dv = (normal * b[s]).sum(1, keepdim=True)
        rel = torch.cat([du, dv], 1) * self.R[s] * scale[s]
        positive = smooth(((normal * H[s]).sum(1, keepdim=True) - 0.5) * 3.0)
        field = torch.sigmoid(self.lobes - 3.0) - 0.04742587
        energy = F.grid_sample(field, (rel / 3.7)[None, None], mode="bilinear", align_corners=True)[0, :, 0, :].T
        spec = energy * active * positive * (1.0 + 0.28 * change[s, 3:4])
        tone = self.ambient.tanh()
        gain = tone[:, :1] * 0.79
        chroma = 0.10 * (tone[:, 1:] - tone[:, 1:].mean(1, keepdim=True))
        alt = self.lateral.tanh()
        shape = (1.0 - (n * H).sum(1, keepdim=True)).clamp(0.0, 0.6)[s]
        side = shape * (0.8 * alt[:, :1] + 0.13 * alt[:, 1:])
        reflected = c[ix] + gain + chroma + side
        if hasattr(self, "intrinsic"):
            reflected, correction = self.intrinsic(reflected)
        if hasattr(self, "limit"):
            reflected = self.limit(x, V, reflected)
        color = (reflected + spec * 1.08).clamp(0.0, 1.5)
        if getattr(self, "probe", False):
            self.diagnostic = (reflected.clamp(0.0, 1.5), color - reflected.clamp(0.0, 1.5), active, positive, rel, normal, H, C, n, change, cam)
        reg = 0.0018 * tone.square().mean() + 0.00042 * alt.square().mean() + 0.00021 * change.square().mean()
        reg = reg + 0.00010 * (
            (field[:, :, 1:, :] - field[:, :, :-1, :]).square().mean()
            + (field[:, :, :, 1:] - field[:, :, :, :-1]).square().mean()
        )
        if hasattr(self, "intrinsic"):
            reg = reg + correction
        return c.index_copy(0, ix, color), reg

    def groups(self):
        return [([self.lobes], 0.065), ([self.ambient, self.lateral], 0.008), ([*self.align.parameters(), self.spread], 0.0022)]


class Window(Reflection):
    def __init__(self, A):
        super().__init__(A)
        device = A.x.device
        self.angular = nn.Sequential(
            nn.Linear(15, 56, device=device),
            nn.SiLU(),
            nn.Linear(56, 48, device=device),
            nn.SiLU(),
            nn.Linear(48, 10, device=device),
        )
        nn.init.zeros_(self.angular[-1].weight)
        nn.init.zeros_(self.angular[-1].bias)
        self.register_buffer("trust", A.x.new_zeros((len(self.idx), 1)))
        self.register_buffer("guide", A.x.new_zeros((len(self.idx), 3)))
        self.register_buffer("spectrum", A.x.new_zeros((1, 3, 36, 36)))
        self.light = nn.Parameter(A.x.new_zeros((1, 3, 36, 36)))
        self.rho = nn.Parameter(A.x.new_zeros((len(self.idx), 4)))
        self.identity2 = torch.eye(2, device=device)
        self.amp = A.x.new_tensor([1.3, 1.45, 0.28, 0.20, 0.16, 0.32, 0.45, 0.12, 0.12, 0.12])

    def frame(self, V, W):
        p = self.cal
        first = unit(torch.cat([p[:2], self.front[2:]]))
        L = unit(p[2] * first + (1.0 - p[2]) * (first @ W[:3, :3]))
        n = unit(V[self.apex] - self.C)
        C = self.C + self.origin * n
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = unit(cam - C)
        H = unit(view + L)
        t = unit(torch.cross(H, self.up, dim=1))
        b = torch.cross(t, H, dim=1)
        features = torch.cat([n[:, :2], view[:, :2], self.lr], 1)
        offset = features @ p[3:].reshape(-1, 2)
        features = torch.cat(
            [features, 2.0 * n[:, :2] * self.lr, n * view, (n * H).sum(1, keepdim=True), n[:, :2].square(), view[:, :2].square()],
            1,
        )
        change = self.angular(features).tanh()
        response = change * self.amp
        z = offset + response[:, :2]
        if hasattr(self, "beam"):
            if hasattr(self, "attenuation"):
                f = self.beam.features(n, view, self.lr)
                trust = 1.0 / (1.0 + (f @ self.beam.factor).square().sum(1, keepdim=True))
                z = offset + self.beam.resolve(f) * trust
            else:
                z = offset + self.beam(n, view, self.lr)
        H = unit(H + (t * z[:, 0:1] + b * z[:, 1:]) / self.R)
        T0 = unit(torch.cross(H, self.up, dim=1))
        T1 = torch.cross(T0, H, dim=1)
        if hasattr(self, "attenuation"):
            response = self.attenuation(view, H, T0, T1, response, trust)
        return cam, n, C, H, T0, T1, response

    def forward(self, x, V, W, c):
        cam, n, C, H, t, b, change = self.frame(V, W)
        ix = self.idx
        s = self.ids
        integral = hasattr(self, "incident")
        if not integral:
            v = unit(cam - x[ix])
            u = x[ix] - C[s]
            a = (u * v).sum(1, keepdim=True)
            rem = self.R[s].square() - (u * u).sum(1, keepdim=True) + a.square()
            disp = rem.clamp_min(1.0e-4).sqrt() - a
            normal = unit(u + disp * v)
            facing = (normal * n[s]).sum(1, keepdim=True)
            active = smooth((facing - self.cap[s] + 0.054) / 0.112) * smooth(rem * 0.30)
            positive = smooth(((normal * H[s]).sum(1, keepdim=True) - 0.5) * 3.0)
        else:
            normal = active = positive = rel = None
        axes = torch.stack([t, b], 1)
        transform = self.identity2 + change[:, 2:6].reshape(2, 2, 2)
        dual = (transform @ axes) * self.R[:, :, None]
        if not integral:
            rel = (dual[s] * normal[:, None]).sum(2)
        field = self.pigment.illumination(self.spectrum) if hasattr(self, "pigment") else self.spectrum + self.light
        field = 1.03 * torch.sigmoid(field)
        if not integral:
            emit = F.grid_sample(field, (rel / 3.65)[None, None], mode="bilinear", align_corners=True)[0, :, 0, :].T
        intensity = (1.0 + change[:, 6:7]) * (1.0 + change[:, 7:10])
        if not integral:
            glint = emit * positive * active * intensity[s]
        tone = self.ambient.tanh()
        diffuse = c[ix] + tone[:, :1] * 0.79 + 0.10 * (tone[:, 1:] - tone[:, 1:].mean(1, keepdim=True))
        alt = self.lateral.tanh()
        shape = (1.0 - (n * H).sum(1, keepdim=True)).clamp(0.0, 0.6)[s]
        diffuse = diffuse + shape * (0.8 * alt[:, :1] + 0.13 * alt[:, 1:])
        diffuse, cost = self.intrinsic(diffuse)
        pigment = self.rho.tanh()
        tint = pigment[:, 1:]
        witness = self.guide + 0.143 * pigment[:, :1] + 0.057 * (tint - tint.mean(1, keepdim=True))
        diff = diffuse - witness
        refined = witness + 0.078 * torch.tanh(diff / 0.29)
        diffuse = diffuse + self.trust * (refined - diffuse)
        if hasattr(self, "pigment"):
            diffuse = self.pigment(diffuse, n, unit(cam - C))
            diffuse = self.scleral.blend(x[ix], V, W, diffuse)
        if hasattr(self, "scatter"):
            diffuse, delta = self.scatter(self, x[ix], V, W, diffuse)
            cost = cost + delta
        if hasattr(self, "limit"):
            diffuse = self.limit(x, V, diffuse)
        diffuse = diffuse.clamp(0.0, 1.5)
        if hasattr(self, "rest_light"):
            diffuse = self.rest_light.diffuse(diffuse, V, W)
        if hasattr(self, "stroma"):
            diffuse = self.stroma(self, x[ix], V, W, diffuse)
        if integral:
            self.packet = self.incident.pack(self, cam, n, C, H, dual, field, intensity, diffuse)
            if hasattr(self, "sky"):
                self.packet = self.sky(self, *self.packet)
            if hasattr(self, "prism"):
                self.packet = self.prism(self, *self.packet)
            if hasattr(self, "interface"):
                self.packet = self.interface(*self.packet)
            color = diffuse
        else:
            color = (diffuse + glint).clamp(0.0, 1.5)
        if getattr(self, "probe", False):
            self.diagnostic = (diffuse, color - diffuse, active, positive, rel, normal, H, C, n, change, cam)
        reg = x.new_zeros(())
        if torch.is_grad_enabled():
            reg = cost + 0.00096 * pigment.square().mean() + 0.00034 * change.square().mean()
            reg = reg + 0.00072 * (
                (field[:, :, 1:, :] - field[:, :, :-1, :]).square().mean()
                + (field[:, :, :, 1:] - field[:, :, :, :-1]).square().mean()
            )
            reg = reg + 0.00038 * (self.light * 0.3).square().mean()
            if hasattr(self, "pigment"):
                reg = reg + self.pigment.penalty()
                reg = reg + 0.0013 * self.beam.correction.square().mean()
        return c.index_copy(0, ix, color), reg

    def groups(self):
        return [
            ([self.light], 0.047),
            (list(self.angular.parameters()), 0.0031),
            ([self.rho], 0.011),
            ([self.ambient, self.lateral], 0.0013),
        ] + [(ps, lr * 0.45) for ps, lr in self.intrinsic.groups()]


def mount_window(net):
    prior = net.reflection
    module = Window(net.A)
    module.intrinsic = prior.intrinsic
    missing, extra = module.load_state_dict(prior.state_dict(), strict=False)
    assert all(k.startswith("angular.") or k in ("trust", "guide", "spectrum", "light", "rho") for k in missing)
    assert not extra
    net.reflection = module
    net.fmt["window"] = 1
    return net


def _beam_grid(x: torch.Tensor, amplitude: float, n: int) -> torch.Tensor:
    v = torch.linspace(-amplitude, amplitude, n, dtype=x.dtype, device=x.device)
    return torch.cartesian_prod(v, v)


class Beam(nn.Module):
    def __init__(self, x: torch.Tensor):
        super().__init__()
        self.N = _beam_grid(x, 0.75, 5) * x.new_tensor([[1.0, 0.76]])
        self.V = _beam_grid(x, 0.67, 3)
        self.G = _beam_grid(x, 0.83, 5)
        self.scale = x.new_tensor([0.298, 0.226])
        self.vscale = x.new_tensor([0.494, 0.439])
        self.gscale = x.new_tensor([0.335, 0.31])
        self.correction = nn.Parameter(x.new_zeros(400, 2))
        self.amplitude = 3.75

    @staticmethod
    def rbf(u: torch.Tensor, points: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        delta = (u[:, None, :] - points) / width
        return (-0.5 * delta.square().sum(2)).exp()

    def features(self, n: torch.Tensor, v: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
        u = n[:, :2]
        d = v[:, :2]
        p = self.rbf(u, self.N, self.scale)
        q = self.rbf(d, self.V, self.vscale)
        m = self.rbf(u - d, self.G, self.gscale)
        cross = (p[:, :, None] * q[:, None, :]).flatten(1)
        shared = torch.cat([cross, p, q, m], 1)
        side = torch.cat([p, q, m, m * d[:, :1], m * d[:, 1:2], u, d, torch.ones_like(lr), u * d], 1)
        return torch.cat([shared, 0.54 * lr * side], 1)

    def resolve(self, features: torch.Tensor) -> torch.Tensor:
        z = features @ self.correction
        return self.amplitude * torch.tanh(z / self.amplitude)

    def forward(self, n: torch.Tensor, v: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
        x = self.features(n, v, lr)
        z = self.resolve(x)
        if hasattr(self, "factor"):
            z = z / (1.0 + (x @ self.factor).square().sum(-1, keepdim=True))
        return z


class ScleraNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(22, 40), nn.Tanh(), nn.Linear(40, 28), nn.Tanh(), nn.Linear(28, 3))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.f(z))


def _sclera_unit(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


class Sclera(nn.Module):
    def __init__(self, A, lens=None, path=None, *, prepare: bool = False, learnable: bool = False):
        super().__init__()
        dev = A.x.device
        self.split = len(A.eye_r)

        def store(key, x):
            self.register_buffer(key, x.detach(), persistent=(key == "membership"))

        keys = ["right", "left"]
        side = torch.as_tensor([SCLERA_SIDE_INDICES[k] for k in keys], device=dev)
        apex = torch.as_tensor([CORNEAL_APEX_INDEX[k] for k in keys], device=dev)
        rim = torch.stack(
            [torch.cat([i[torch.linspace(0, len(i) - 1, 9, device=dev).round().long()] for i in pair]) for pair in A.r.eye_rim_tensors]
        )
        store("selectors", torch.cat([rim, side, apex[:, None]], 1))
        ix = A.globe
        s = (torch.arange(len(ix), device=dev) >= self.split).long()
        store("eye", s)
        v = A.r.V_rest
        center = v[side].mean(1)
        n = _sclera_unit(v[apex] - center)
        r = A.x[ix] - center[s]
        z = (r * n[s]).sum(1, keepdim=True)
        lateral = torch.linalg.vector_norm(r - z * n[s], dim=1, keepdim=True)
        store("membership", torch.sigmoid((lateral - 6.13) / 0.16) * torch.sigmoid((z + 1.0) / 0.92))
        store("radius", lateral)
        store("axis_x", A.x.new_tensor([1.0, 0.0, 0.0]))
        store("lr", A.x.new_tensor([[-1.0], [1.0]]))
        self.prior = ScleraNetwork().to(dev)
        if not prepare:
            irrad_path = Path(path) if path else A.ctx.resolve_calibration("ocular_irradiance", "ocular/dense/irradiance.npz")
            state = np.load(irrad_path, allow_pickle=False)
            if not np.array_equal(state["index"], ix.detach().cpu().numpy()):
                raise ValueError("The scleral witness order changed")
            trust = A.x.new_tensor(state["confidence"])
            clear = lateral - 6.15
            envelope = torch.where(clear > 0, 1.0 - torch.exp(-((clear / 0.51) ** 2)), torch.zeros_like(clear))
            if lens is not None:
                envelope = envelope.index_fill(0, lens.center, 0.0)
            self.membership = self.membership * envelope * trust
            self.prior.load_state_dict({k: torch.as_tensor(state[k]) for k in self.prior.state_dict()})
        self.prior.requires_grad_(False)
        if learnable:
            self.logit = nn.Parameter(A.x.new_tensor(1.38629436))

    def select(self, V: torch.Tensor) -> torch.Tensor:
        if V.ndim == 3 and V.shape[:2] == (2, 21):
            return V
        if V.shape[0] == 48:
            return V[6:].reshape(2, 21, 3)
        if V.shape[0] == 42:
            return V.reshape(2, 21, 3)
        return V[self.selectors]

    def features(self, x: torch.Tensor, V: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        p = self.select(V)
        center = p[:, 18:20].mean(1)
        n = _sclera_unit(p[:, 20] - center)
        cam = -(W[:3, :3].T @ W[:3, 3])
        view = _sclera_unit(cam - center)
        eye = self.eye
        pos = x - center[eye]
        tangent = _sclera_unit(self.axis_x - view * view[:, :1])
        vertical = torch.cross(tangent, view, dim=1)
        u = (tangent[eye] * pos).sum(1, keepdim=True)
        v = (vertical[eye] * pos).sum(1, keepdim=True)
        edge = p[:, :18] - center[:, None]
        ux = (edge * tangent[:, None]).sum(2).reshape(2, 2, 9)
        vy = (edge * vertical[:, None]).sum(2).reshape(2, 2, 9)

        def distance(y, xx, yy, q):
            w = torch.softmax(-0.5 * ((xx[eye] - q[:, None]) / 2.08).square(), 2)
            fit = (w * yy[eye]).sum(2)
            return torch.cat([y - fit[:, :1], fit[:, 1:2] - y], 1)

        seen = distance(v, ux, vy, u)
        direct = distance(pos[:, 1:2], edge[:, :, 0].reshape(2, 2, 9), edge[:, :, 1].reshape(2, 2, 9), pos[:, :1])
        gape = (p[:, 11:16, 1] - p[:, 2:7, 1]).mean(1, keepdim=True)
        env = torch.cat([n[:, :2] * 2.0, view[:, :2] * 2.0, (view - n)[:, :2] * 1.45, self.lr, gape / 5.0 - 1.0], 1)
        return torch.cat(
            [env[eye], pos / 10.0, (self.radius - 8.0) / 5.0, u / 10.0, v / 10.0, seen / 5.0, direct / 5.0, torch.tanh(seen / 1.8), torch.tanh(direct / 1.8)],
            1,
        )

    def forward(self, x, V, W):
        return self.prior(self.features(x, V, W)), self.membership

    def blend(self, x, V, W, diffuse, strength: float = 0.8, residual: float = 0.075):
        rgb, gate = self(x, V, W)
        if hasattr(self, "logit"):
            strength = self.logit.sigmoid()
        guided = rgb + residual * torch.tanh((diffuse - rgb) / 0.16)
        return diffuse + (strength * gate) * (guided - diffuse)


class Pigment(nn.Module):
    def __init__(self, A):
        super().__init__()
        dev = A.x.device
        self.register_buffer("measured", A.x.new_zeros(len(A.globe), 5))
        self.adjust = nn.Parameter(A.x.new_zeros(len(A.globe), 4))
        self.spectrum = nn.Parameter(A.x.new_zeros(1, 3, 12, 12))
        self.light = nn.Sequential(nn.Linear(10, 40, device=dev), nn.Tanh(), nn.Linear(40, 5, device=dev))
        nn.init.zeros_(self.light[-1].weight)
        nn.init.zeros_(self.light[-1].bias)
        self.register_buffer("side", (torch.arange(len(A.globe), device=dev) >= len(A.eye_r)).long(), persistent=False)
        self.register_buffer("lr", A.x.new_tensor([[-1.0], [1.0]]), persistent=False)

    def forward(self, c, n, view):
        f = torch.cat([n, view, n * view, self.lr], 1)
        a = self.light(f).tanh()[self.side]
        sampled = self.measured[:, :3]
        w, h = self.measured[:, 3:].split(1, 1)
        p = self.adjust.tanh()
        luma = (0.14 - 0.034 * h) * p[:, :1]
        hue = 0.052 * (p[:, 1:] - p[:, 1:].mean(1, keepdim=True))
        angular = 0.054 * a[:, :1] + 0.027 * a[:, 1:4]
        diffuse = sampled + luma + hue + angular
        mix = 0.057 + 0.021 * (1.0 - h) + 0.015 * a[:, 4:]
        return c + w * (diffuse + mix * torch.tanh((c - diffuse) / 0.23) - c)

    def illumination(self, base):
        s = 2.06 * self.spectrum.tanh()
        return base + F.interpolate(s, base.shape[-2:], mode="bilinear", align_corners=True)

    def penalty(self):
        return 0.00081 * self.adjust.square().mean() + 0.000018 * self.light[2].weight.square().mean()


def mount_pigment(net):
    r = net.reflection
    assert "pigment" not in net.fmt and net.fmt.get("window")
    r.pigment = Pigment(net.A)
    r.beam = Beam(net.A.x)
    r.beam.register_buffer("factor", net.A.x.new_zeros(400, 400))
    r.scleral = Sclera(net.A, net.lens, prepare=True, learnable=True)
    net.fmt["pigment"] = 1
    return net


# ---------------------------------------------------------------------------
# Factored angular reflection integral (incident.py)
# ---------------------------------------------------------------------------


def _inc_unit(v: torch.Tensor) -> torch.Tensor:
    return F.normalize(v, dim=-1, eps=1.0e-9)


def _inc_cubic(x: torch.Tensor) -> torch.Tensor:
    v = x.clamp(0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


class Incident(nn.Module):
    def __init__(self, A):
        super().__init__()
        self.param = nn.Parameter(A.x.new_zeros(2))
        index = torch.arange(len(A.globe), device=A.x.device)
        self.register_buffer("eye", F.one_hot((index >= len(A.eye_r)).long(), 2).to(A.x.dtype), persistent=False)

    def pack(self, r, cam, n, C, H, dual, field, intensity, diffuse):
        geometry = torch.cat([C - cam, n, H, dual.flatten(1), intensity, r.R, r.cap], 1)
        p = self.param.tanh()
        rho = (1.046 + 0.223 * p[0]) * (1.0 - (0.64 + 0.29 * p[1]) * diffuse.mean(1, keepdim=True).clamp(0.0, 1.0))
        return geometry, field, self.eye * rho


def view_rays(uv: torch.Tensor, K: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    xy = (uv - K[:2, 2]) / torch.stack([K[0, 0], K[1, 1]])
    return _inc_unit(-F.pad(xy, (0, 1), value=1.0) @ W[:3, :3])


def coordinates(direction: torch.Tensor, side: torch.Tensor, params: torch.Tensor):
    q = params[side]
    p, n, h, t, b, gain, R, limit = q.split([3, 3, 3, 3, 3, 3, 1, 1], 1)
    s = torch.cross(direction, torch.cross(-p, direction, dim=-1), dim=-1)
    disc = R.square() - s.square().sum(1, keepdim=True)
    N = _inc_unit(s + direction * disc.clamp_min(0.0001).sqrt())
    dot_fn = lambda a, b: (a * b).sum(1, keepdim=True)
    positive = _inc_cubic((dot_fn(N, h) - 0.5) * 3.0)
    active = _inc_cubic((dot_fn(N, n) - limit + 0.054) / 0.112) * _inc_cubic(disc * 0.30)
    rel = torch.cat([dot_fn(t, N), dot_fn(b, N)], 1)
    return rel, active * positive, gain


def angular_radiance(direction: torch.Tensor, side: torch.Tensor, params: torch.Tensor, field: torch.Tensor):
    rel, factor, gain = coordinates(direction, side, params)
    values = F.grid_sample(
        field.reshape(1, -1, *field.shape[-2:]),
        (rel / 3.65)[None, None],
        mode="bilinear",
        align_corners=True,
    )[0, :, 0].T
    if field.shape[0] == 2:
        emission = values.reshape(-1, 2, 3).gather(1, side[:, None, None].expand(-1, 1, 3))[:, 0]
    else:
        if field.shape[0] != 1:
            raise ValueError("Expected joint or paired illumination")
        emission = values
    return factor * emission * gain


def material_radiance(transport: torch.Tensor, W: torch.Tensor, K: torch.Tensor, geometry: torch.Tensor, field: torch.Tensor):
    h, w = transport.shape[:2]
    y, x, side = torch.nonzero(transport.detach() > 0.0, as_tuple=True)
    uv = torch.stack([x, y], 1).to(geometry.dtype) + 0.5
    d = view_rays(uv, K, W)
    value = angular_radiance(d, side, geometry, field)
    energy = value * transport[y, x, side, None]
    return energy.new_zeros((h * w, 3)).index_add(0, y * w + x, energy).view(h, w, 3)


def integrate(field, W, K, bg, size, eps, idx, packet, extra=None, witness: bool = False):
    x, cov, o, diffuse = field
    geometry, emission, weight = packet
    if witness:
        weight = F.pad(weight, (0, 1), value=1.0)
    labels = x.new_zeros(len(x), weight.shape[1]).index_copy(0, idx, weight)
    if extra is not None:
        labels = torch.cat([labels, extra], 1)
    image, a, channels, info = project(x, None, None, o, diffuse, W, K, bg, size, eps, labels, cov=cov)
    flux = material_radiance(channels[:, :, :2], W, K, geometry, emission)
    auxiliaries = channels[:, :, 2:]
    if witness:
        auxiliaries = torch.cat([flux, auxiliaries], 2)
    return image + flux, a, auxiliaries, info


def mount_incident(net):
    assert net.fmt.get("pigment")
    net.reflection.incident = Incident(net.A)
    net.fmt["angular_integral"] = 1
    return net


# ---------------------------------------------------------------------------
# Scatter, PupilLight, Sky, Prism, Chamber, Stroma, RestLight
# ---------------------------------------------------------------------------


class Scatter(nn.Module):
    def __init__(self, A):
        super().__init__()
        d = A.x.device
        self.lights = nn.Sequential(
            nn.Linear(27, 56, device=d),
            nn.SiLU(),
            nn.Linear(56, 32, device=d),
            nn.Tanh(),
            nn.Linear(32, 6, device=d),
        )
        nn.init.zeros_(self.lights[-1].weight)
        nn.init.zeros_(self.lights[-1].bias)
        self.tone = nn.Parameter(A.x.new_zeros(len(A.globe), 4))
        self.register_buffer("warm", A.x.new_tensor([0.48, 0.025, -0.53]), persistent=False)

    def forward(self, r, centers, V, W, base):
        m = r.pigment.measured
        h = m[:, 4:5]
        p = m[:, :3]
        feats = r.scleral.features(centers, V, W)
        envelope = (m[:, 3:4] / 0.44).clamp(0.0, 1.0)
        raw = self.lights(torch.cat([feats, m], 1))
        z = raw.tanh()
        tone = self.tone.tanh()
        hue = tone[:, 1:] - tone[:, 1:].mean(1, keepdim=True)
        gain = 1.0 + z[:, 0:1] * 0.28 + z[:, 1:2] * 0.11 * self.warm
        diffuse = p * gain + (0.20 - 0.105 * h) * tone[:, :1] + 0.072 * hue
        diffuse = diffuse + (0.168 - 0.110 * h) * z[:, 2:3] + 0.041 * z[:, 3:4] * self.warm
        retained = (0.086 - 0.043 * h) + 0.031 * z[:, 4:5]
        guided = diffuse + retained * torch.tanh((base - diffuse) / 0.112)
        mix = envelope * (0.56 + 0.286 * h + 0.137 * z[:, 5:6])
        v = base + mix * (guided - base)
        reg = 0.00064 * tone.square().mean() + 0.00032 * z.square().mean()
        return v, reg


def mount_scatter(net):
    assert net.fmt.get("angular_integral")
    net.reflection.scatter = Scatter(net.A)
    net.fmt["scatter"] = 1
    return net


def pupil_damp(u: torch.Tensor) -> torch.Tensor:
    a = ((u - 0.18) / 0.79).clamp(0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


def tangent_frame(v: torch.Tensor, h: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    z = (v * h).sum(-1, keepdim=True).clamp(0.01, 1.0)
    w = (v[:, None] * axes).sum(-1)
    eye = torch.eye(2, device=w.device, dtype=w.dtype)
    return (z - 1.0)[:, :, None] * eye + (w[:, :, None] * w[:, None, :]) / (1.0 + z[:, :, None])


def limited(v, h, t, b, response, trust):
    residual = tangent_frame(v, h, torch.stack([t, b], 1)).reshape(-1, 4)
    w = pupil_damp(trust)
    result = torch.lerp(residual, response[:, 2:6], w)
    return torch.cat([response[:, :2], result, response[:, 6:] * w], 1)


def mount_pupil_light(net):
    if not net.fmt.get("pigment") or not net.fmt.get("angular_integral"):
        raise ValueError("Requires the directional, calibrated field.")
    net.fmt["pupil_light"] = 1
    net.reflection.attenuation = limited
    return net


def _sky_support(x: torch.Tensor, span: int = 36) -> torch.Tensor:
    t = torch.linspace(-3.65, 3.65, span, device=x.device, dtype=x.dtype)
    d = (t[:, None] ** 2 + t[None, :] ** 2).sqrt()
    return smooth((3.41 - d) / 0.90)[None, None]


def _sky_angular_features(geo: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
    view = F.normalize(-geo[:, :3], dim=-1)
    n = geo[:, 3:6]
    h = geo[:, 6:9]
    dot_fn = lambda a, b: (a * b).sum(-1, keepdim=True)
    term = torch.cat(
        (
            (n - view)[:, :2],
            (n - h)[:, :2],
            n[:, :2],
            view[:, :2],
            (1.0 - dot_fn(n, h)),
            (1.0 - dot_fn(n, view)),
            (view * n)[:, :2],
            n[:, :2].square(),
        ),
        1,
    )
    return torch.cat([2.0 * term, side, side * n[:, :2], (geo[:, 15:18] - 1.0) * 3.0], 1)


class Sky(nn.Module):
    def __init__(self, base: torch.Tensor, k: int = 9):
        super().__init__()
        d = base.device
        self.register_buffer("area", _sky_support(base), persistent=False)
        self.global_radiance = nn.Parameter(torch.zeros(1, 3, 36, 36, device=d))
        self.logits = nn.Parameter(torch.zeros(k, 3, 24, 24, device=d))
        self.net = nn.Sequential(
            nn.Linear(20, 40, device=d),
            nn.Tanh(),
            nn.Linear(40, 32, device=d),
            nn.SiLU(),
            nn.Linear(32, k, device=d),
            nn.Tanh(),
        )
        self.scale = 1.0 / k**0.5
        self.register_buffer("reflection", base.detach().clone())
        self.register_buffer("anchor", torch.ones(1, 1, 1, 1, device=d))
        self.register_buffer("cal", base.detach().clone())
        self.register_buffer("sides", base.new_tensor([[-1.0], [1.0]]), persistent=False)

    def code(self, f):
        return self.net(f)

    def table(self, code):
        w = self.logits.tanh()
        w = F.interpolate(w, (36, 36), mode="bilinear", align_corners=True)
        v = (code @ w.flatten(1)).view(-1, 3, 36, 36) * self.scale
        z = self.global_radiance.tanh() + 1.4 * v
        ref = self.reflection
        seed = torch.logit((ref + 0.028) / 1.22)
        corrected = 1.22 * torch.sigmoid(seed + 1.50 * torch.tanh(z)) - 0.028
        return torch.lerp(ref, corrected.clamp_min(0.0), self.area)

    def evaluate(self, features, trust):
        y = self.table(self.code(features))
        k = smooth((trust - 0.40) / 0.49).reshape(-1, 1, 1, 1)
        return torch.lerp(self.cal * self.anchor, y, k)

    def forward(self, r, geo, environment, transport):
        n = geo[:, 3:6]
        v = F.normalize(-geo[:, :3], dim=1)
        f = r.beam.features(n, v, r.lr)
        trust = 1.0 / (1.0 + (f @ r.beam.factor).square().sum(1, keepdim=True))
        spectrum = self.evaluate(_sky_angular_features(geo, r.lr), trust)
        return geo, spectrum.contiguous(), transport


def _prism_features(geo: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
    gaze = geo[:, 3:6]
    view = F.normalize(-geo[:, :3], dim=1)
    light = geo[:, 6:9]
    a = gaze[:, :2]
    b = view[:, :2]
    d = a - b
    tilt = 1.0 - (gaze * light).sum(1, keepdim=True)
    u = a - light[:, :2]
    diag = torch.cat([a, d, u, b], 1)
    return torch.cat([1.7 * diag, 2.7 * diag.square(), 1.6 * tilt, 1.8 * a * b, 0.43 * lr, lr * d, lr * u], 1)


class Prism(nn.Module):
    def __init__(self, x: torch.Tensor):
        super().__init__()
        self.sensor = nn.Sequential(nn.Linear(24, 36), nn.Tanh(), nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 7))
        nn.init.zeros_(self.sensor[-1].weight)
        nn.init.zeros_(self.sensor[-1].bias)
        self.register_buffer("strength", torch.ones(1))
        self.register_buffer("limits", torch.tensor([1.07, 1.07, 0.255, 0.18, 0.18, 0.255, 0.19]))
        self.register_buffer("basis", torch.eye(2), persistent=False)
        self.to(x.device)

    def parameters_at(self, f):
        return self.strength * self.limits * torch.tanh(self.sensor(f))

    def transform(self, p, geo):
        b = p[:, :2]
        J = p[:, 2:6].reshape(-1, 2, 2) + self.basis
        t = geo[:, 9:15].reshape(-1, 2, 3)
        out = (J @ t) + b[:, :, None] * geo[:, None, 6:9]
        g = geo[:, 15:18] * (1.0 + p[:, 6:])
        return torch.cat((geo[:, :9], out.flatten(1), g, geo[:, 18:]), 1)

    def forward(self, r, geo, environment, transport):
        x = _prism_features(geo, r.lr)
        return self.transform(self.parameters_at(x), geo), environment, transport


def chamber_basis(p: torch.Tensor):
    c = p[:, 18:20].mean(1)
    n = F.normalize(p[:, 20] - c, dim=1)
    x, _, z = n.unbind(1)
    t = F.normalize(torch.stack([-z, x * 0.0, x], 1), dim=1)
    b = torch.cross(t, n, dim=1)
    return c, torch.stack([t, b, n], 2)


def chamber_chart(p, centers, side, W, radius, settings):
    c, R = chamber_basis(p)
    cam = -(W[:3, :3].T @ W[:3, 3])
    origin = ((cam - c)[:, None] @ R).squeeze(1)
    h = ((centers - c[side])[:, None] @ R[side]).squeeze(1)
    m = origin[side]
    param = settings[side]
    direction = h - m
    den = direction[:, 2:3]
    floor = 0.007 * direction.norm(dim=1, keepdim=True)
    du = (param[:, 4:5] - h[:, 2:]) * den / (den.square() + floor.square())
    hit = h[:, :2] + du * direction[:, :2]
    plane = (h[:, :2] - param[:, :2]) / param[:, 2:4]
    apparent = (hit - param[:, :2]) / param[:, 2:4]
    return torch.cat(
        [plane, apparent, plane.norm(dim=1, keepdim=True), apparent.norm(dim=1, keepdim=True), (h[:, 2:3] - 11.0) * 0.4, radius / 5.5],
        1,
    )


def observe_chamber(r, centers, V, W, settings):
    d = r.scleral
    p = d.select(V)
    s = d.eye
    f = d.features(centers, V, W)
    b = chamber_chart(p, centers, s, W, d.radius, settings)
    C, R = chamber_basis(p)
    n = R[:, :, 2]
    cam = -(W[:3, :3].T @ W[:3, 3])
    view = F.normalize(cam - C, dim=1)
    z = r.beam.features(n, view, r.lr)
    trust = 1.0 / (1.0 + (z @ r.beam.factor).square().sum(1, keepdim=True))
    return torch.cat([f, b, trust[s]], 1)


def _stroma_mlp(n: int, m: int, width: int = 40):
    return nn.Sequential(nn.Linear(n, width), nn.Tanh(), nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, m))


class Stroma(nn.Module):
    def __init__(self, pig: torch.Tensor, shape: torch.Tensor, mode: str = "full"):
        super().__init__()
        self.mode = mode
        self.register_buffer("guide", pig.detach().clone())
        self.register_buffer("chart", shape.detach().clone())
        self.illum = _stroma_mlp(17, 3)
        self.albedo = _stroma_mlp(15, 3)
        self.phase = _stroma_mlp(16, 3, 32)
        self.exposure = nn.Parameter(torch.zeros(len(pig), 5))
        self.register_buffer("amount", torch.ones(1, 1))
        self.register_buffer("preserve", torch.tensor([[0.12, 0.14, 0.14]]))

    def color(self, q, base, index=None):
        g = self.guide if index is None else self.guide[index]
        p = self.exposure if index is None else self.exposure[index]
        xy = q[:, 22:24]
        uv = q[:, 24:26].clamp(-2.0, 2.0)
        r = q[:, 26:27].clamp_max(2.0)
        rho = q[:, 27:28].clamp_max(2.0)
        hem = q[:, 6:7]
        m = q[:, 30:31]
        a = q[:, 8:11]
        disk = q[:, 12:14]
        side = a[:, :1] * hem
        projected = disk[:, :1] * hem
        apert = q[:, 14:22]
        raw = p.tanh()
        z = torch.cat([a, disk, apert, side, projected, q[:, 2:4]], 1)
        white = self.illum(z).sigmoid()
        d = torch.cat([a, disk, xy, r, side, hem, q[:, 18:20], q[:, 2:4], q[:, 7:8]], 1)
        colored = (self.albedo(d) - 2.0).sigmoid()
        h = torch.cat([q[:, :7], xy, uv, r, rho, q[:, 28:30], side], 1)
        x = self.phase(h).tanh()
        gradient = 0.56 + 0.37 * x[:, 1:2]
        u = torch.lerp(r, rho, gradient)
        evidence = 2.0 * g[:, 4:] - 1.0
        logits = (1.0 - u + 0.087 * x[:, 0:1]) * (18.0 + 7.0 * x[:, 2:3]) + 0.51 * evidence + 1.05 * raw[:, 4:]
        mel = logits.sigmoid()
        body = torch.lerp(white, colored, mel)
        agreement = (1.0 - (mel - g[:, 4:]).abs()).square()
        trust = smooth((m - 0.42) / 0.42)
        tint = raw[:, 1:4] - raw[:, 1:4].mean(1, keepdim=True)
        delta = raw[:, :1] * (0.129 - 0.071 * mel) + 0.035 * tint
        material = body + (0.28 + 0.72 * trust) * delta
        err = base - material
        detail = self.preserve * agreement * (0.33 + 0.67 * trust) * torch.tanh(err / 0.17)
        guided = material + detail
        col = torch.lerp(base, guided, self.amount)
        return col.clamp(0.0, 1.5), mel, white, colored, x, raw

    def forward(self, r, x, V, W, base):
        f = observe_chamber(r, x, V, W, self.chart)
        c = self.resolve(f, base)
        if hasattr(self, "opal"):
            c = self.opal.resolve(f, c, self.guide)
        if hasattr(r, "interface"):
            c = r.interface.color(f, c, self.guide)
        return c

    def resolve(self, f, base):
        color, _, _, _, _, _ = self.color(f, base)
        if self.mode == "full":
            return color
        if self.mode == "bounded":
            return (color + 0.082 * torch.tanh((base - color) / 0.09)).clamp(0.0, 1.5)
        support = 1.0 - smooth((f[:, 30:31] - 0.35) / 0.57)
        if self.mode == "wide":
            return torch.lerp(base, color, 0.08 + 0.92 * support)
        if self.mode != "adaptive":
            raise ValueError(self.mode)
        diff = base - color
        residual = 0.087 * (1.0 - 0.845 * support)
        keep = residual * torch.tanh(diff / residual)
        return torch.lerp(base, color + keep, 0.46 + 0.54 * support).clamp(0.0, 1.5)


class RestLight:
    """Rest material residual tied to the globe carriers at every gaze."""

    def __init__(self, net, path: Path, amount: float = 1.0):
        if not 0.0 <= amount <= 1.0:
            raise ValueError("expected amount in [0, 1]")
        self.amount = amount
        self.gl = net.A.globe
        self.side = (net.A.x[self.gl, 0] > 4.0).long()
        self.v = net.lid_field.vertices
        self.rest = net.lid_field.rest
        self.axis0 = self.axis(self.rest)
        with np.load(path, allow_pickle=False) as d:
            if not np.array_equal(self.gl.cpu().numpy(), d["gl"]):
                raise ValueError("Mismatched carrier ids")
            c = d["C"]
            if c.shape != (3, len(self.gl), 3) or not np.isfinite(c).all():
                raise ValueError("Invalid coefficients")
            self.coef = torch.as_tensor(c, device=self.gl.device, dtype=net.A.x.dtype)

    @staticmethod
    def axis(p: torch.Tensor) -> torch.Tensor:
        return F.normalize(p[:, 20] - p[:, 18:20].mean(1), dim=1)

    def confidence(self, V: torch.Tensor) -> torch.Tensor:
        p = V[self.v]
        dist = (p[:, :18] - self.rest[:, :18]).square().sum(2).mean(1)
        tilt = (self.axis(p) - self.axis0).square().sum(1)
        q = dist / 0.51**2 + tilt / 0.11**2
        return torch.exp(-q) * smooth((5.0 - q) / 2.0) * self.amount

    def diffuse(self, color: torch.Tensor, V: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        dc, x, y = self.coef.unbind(0)
        diff = dc - x * W[2, 0] - y * W[2, 1]
        active = self.confidence(V)[self.side, None]
        return (color + 0.42 * torch.tanh(diff / 0.42) * active).clamp(0.0, 2.0)

    def __call__(self, f, V, W):
        base = f[3]
        col = self.diffuse(base[self.gl], V, W)
        return (*f[:3], base.index_copy(0, self.gl, col))

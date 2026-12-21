"""Eyelid field, margin restraint, gaze/closure tissue sheets, lash pin, strand, and lamina."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree


def gate(x: torch.Tensor) -> torch.Tensor:
    u = x.clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------------------
# Palpebral LidField (palpebral.py)
# ---------------------------------------------------------------------------


def margin_trust(pose, rest, novelty):
    """Bound extrapolation when both margins descend past the trained blink.

    In an ordinary blink the upper lid travels toward the lower rim while
    the lower rim stays close to rest or rises. Some sparse tracks translate
    both down. Near the end of that stroke, a lid field trained on the first
    motion can carry dark lashes through cheek tissue. Fade its correction
    only where the eye is outside the measured 3D coverage as well.
    """
    def levels(vertices):
        return vertices[:, 2:7, 1].mean(1), vertices[:, 11:16, 1].mean(1)

    upper, lower = levels(pose)
    top, bottom = levels(rest)
    opening = (bottom - top).clamp_min(1.)
    closing = gate(((upper - top) / opening - .76) / .18)
    descent = gate(((lower - bottom) / opening - .02) / .12)
    # At contact both rims may already be beyond the rest lower edge,
    # even when the net lower-lid translation is small.
    past = gate((torch.minimum(upper, lower) - bottom) / (.05 * opening))
    excess = 1. - (1. - closing * descent) * (1. - past)
    return 1. - excess * gate((novelty - .55) / .35)


def lid_controls(r, lens):
    lids = []
    for pair in r.eye_rim_tensors:
        lids.append(torch.cat([v[torch.linspace(0, len(v) - 1, 9, device=v.device).round().long()] for v in pair]))
    return torch.cat([torch.stack(lids), lens.sclera, lens.apex[:, None]], 1)


def lid_support(A):
    r = A.r
    val = A.x.detach().cpu().numpy()
    p = A.part.cpu().numpy()
    rims = [[t.cpu().numpy() for t in pair] for pair in r.eye_rim_tensors]
    v = r.V_rest_np
    bands = np.concatenate([v[u] for pair in rims for u in pair])
    dist, _ = cKDTree(bands).query(val)
    mask = ((p == 0) | (p == 2) | (p == 3) | (p == 7)) & (dist < 7.5)
    ix = np.flatnonzero(mask)
    s = (val[ix, 0] > 4.0).astype(int)
    order = np.argsort(s, kind="stable")
    return ix[order], s[order], dist[ix[order]]


class LidField(nn.Module):
    def __init__(self, A, lens, rank: int = 10):
        super().__init__()
        r = A.r
        dev = A.x.device
        ix, side, d = lid_support(A)
        self.idx = torch.as_tensor(ix, dtype=torch.long, device=dev)
        self.split = int((side == 0).sum())
        self.vertices = lid_controls(r, lens)
        self.rest = r.V_rest[self.vertices]
        self.env = gate(A.x.new_tensor(((7.5 - d) / 3.95)[:, None]))
        self.rank = rank
        self.width = 11
        self.eye = torch.eye(3, device=dev)
        self.scale = A.x.new_tensor([0.66, 1.52, 1.1])
        self.mapper = nn.Sequential(
            nn.Linear(18 * 3 + 9 + 3, 64, device=dev),
            nn.SiLU(),
            nn.Linear(64, 48, device=dev),
            nn.SiLU(),
            nn.Linear(48, rank, device=dev),
        )
        self.common = nn.Parameter(A.x.new_zeros((len(ix), self.width)))
        self.response = nn.Parameter(A.x.new_zeros((rank, len(ix) * self.width)))
        pos = A.x[ix].detach().cpu().numpy()
        neighbor = np.zeros((len(pos), 4), np.int64)
        direction = []
        for s, pair in enumerate(r.eye_rim_tensors):
            k = np.flatnonzero(side == s)
            v = A.r.V_rest_np
            rows = [v[t.cpu().numpy()] for t in pair]
            tangents = [np.gradient(u, axis=0) for u in rows]
            near = cKDTree(np.vstack(rows)).query(pos[k])[1]
            direction.append(np.vstack(tangents)[near])
            feature = np.c_[pos[k], 0.75 * A.c[ix[k]].detach().cpu().numpy()]
            neighbor[k] = k[cKDTree(feature).query(feature, k=5)[1][:, 1:]]
        self.adj = torch.as_tensor(neighbor, dtype=torch.long, device=dev)
        tangent = F.normalize(A.x.new_tensor(np.vstack(direction)), dim=-1)
        t0 = torch.where(tangent[:, :1] < 0, -tangent, tangent)
        t1 = F.normalize(torch.cross(A.x.new_tensor([0.0, 0.0, 1.0]).expand_as(t0), t0, dim=1), dim=1)
        t2 = torch.cross(t0, t1, dim=1)
        self.basis = torch.stack([t0, t1, t2], -1)
        self.axis = A.x.new_tensor([[1.0], [-1.0]])
        self.warm = A.x.new_tensor([0.095, 0.012, -0.069])

    def code(self, V: torch.Tensor) -> torch.Tensor:
        pose = V[self.vertices]
        if hasattr(self, "blink_response"):
            return self.blink_response(self._encode, pose)
        return self._encode(pose)

    def _encode(self, pose: torch.Tensor) -> torch.Tensor:
        d = pose - self.rest
        n = F.normalize(pose[:, 20] - pose[:, 18:20].mean(1), dim=1)
        gap = (pose[:, 9:18, 1] - pose[:, :9, 1]).mean(1, keepdim=True)
        h = (pose[:, :9, 1] - self.rest[:, :9, 1]).mean(1, keepdim=True)
        z = torch.cat([d[:, :18].flatten(1) / 3.8, n * 1.8, (pose[:, 20] - self.rest[:, 20]) / 4.0, gap / 8.0, h / 4.0, self.axis, n * self.axis], 1)
        return torch.tanh(self.mapper(z))

    def forward(self, x, cov, o, c, V):
        code = self.code(V)
        k = self.idx
        j = self.split * self.width
        residual = torch.cat((code[0] @ self.response[:, :j], code[1] @ self.response[:, j:])).view(-1, self.width)
        u = torch.tanh(self.common + residual) * self.env
        if hasattr(self, "support_domain"):
            pose = V[self.vertices]
            novelty, _ = self.support_domain.assess(pose)
            trust = margin_trust(pose, self.rest, novelty)
            u = u * torch.cat((trust[0].expand(self.split), trust[1].expand(len(k) - self.split)))[:, None]
        delta = u[:, :3] * self.scale
        displacement = (self.basis @ delta.unsqueeze(-1)).squeeze(-1)
        weight = torch.stack([0.59 * u[:, 3], 0.85 * u[:, 4], 0.66 * u[:, 5]], -1).exp() - 1.0
        Q = self.basis
        K = Q * weight[:, None, :]
        twist = 0.235 * (Q[:, :, 1] * u[:, 6:7] + Q[:, :, 2] * u[:, 7:8])
        J = self.eye + K @ Q.transpose(1, 2) + twist[:, :, None] * Q[:, None, :, 0]
        S = J @ cov[k] @ J.transpose(1, 2)
        odds = (u[:, 8] * 6.7).exp()
        alpha = o[k] * odds / (1.0 + o[k] * (odds - 1.0))
        color = (c[k] + 0.39 * u[:, 9:10] + u[:, 10:11] * self.warm).clamp(0.0, 2.0)
        reg = x.new_zeros(())
        if torch.is_grad_enabled():
            motion = displacement - displacement[self.adj].mean(1)
            reg = 0.0031 * motion.square().mean() + 0.0035 * delta.square().mean() + 0.0029 * u[:, 3:].square().mean()
            reg = reg + 0.0006 * self.response.square().mean() + 0.00023 * code.square().mean()
        return (x.index_copy(0, k, x[k] + displacement), cov.index_copy(0, k, S), o.index_copy(0, k, alpha), c.index_copy(0, k, color)), reg


def mount_palpebral(net, rank: int = 10):
    net.lid_field = LidField(net.A, net.lens, rank)
    net.fmt["palpebral"] = rank
    return net


# ---------------------------------------------------------------------------
# Margin Rim restraint (ocular/wet/bridge.py)
# ---------------------------------------------------------------------------


class Rim:
    def __init__(self, net, amount: float = 1.0, calibrated: bool = True):
        if not 0 <= amount <= 1:
            raise ValueError("amount outside [0, 1]")
        lid = net.lid_field
        ix = self.idx = lid.idx
        self.ids = lid.vertices
        A = net.A
        self.prepare(A.x[ix], A.part[ix], lid.rest, amount, calibrated)

    def prepare(self, X, part, rest, amount, calibrated):
        pts = rest[:, :18].reshape(36, 3)
        d, j = torch.cdist(X.double(), pts.double()).min(1)
        self.side = j // 18
        self.which = j // 9 % 2
        self.sign = 1.0 - 2.0 * self.which
        self.row = torch.arange(len(j), device=j.device) * 2 + self.which
        self.near = gate((5.7 - d.float()) / 2.8) * ((part == 0) | (part == 2) | (part == 3)).float()
        self.group = self.side * 2 + self.which
        self.sum = F.one_hot(self.group, 4).to(X.dtype).T.contiguous()
        self.amount = amount
        self.I = torch.eye(3, device=X.device)
        self.floor = X.new_tensor([0.98, 1.30, 0.39, 0.50] if calibrated else [0.50] * 4)
        self.rise = X.new_tensor([1.45, 1.35, 1.65, 1.65] if calibrated else [1.65] * 4)

    @staticmethod
    def local_fit(p, points):
        x = (points[:, :, :, 0] - p[:, None, :1]).reshape(-1, 9)
        y = points[:, :, :, 1:].reshape(-1, 9, 2)
        w = (-0.5 * x.square() / 2.12**2).softmax(1)
        mx = (w * x).sum(1)
        my = (w[:, :, None] * y).sum(1)
        t = x - mx[:, None]
        k = w * t
        slope = (k[:, :, None] * (y - my[:, None])).sum(1) / ((k * t).sum(1) + 0.09)[:, None]
        return my - mx[:, None] * slope, slope[:, 0]

    def state(self, f, v):
        k = self.idx
        p = f[0][k]
        C = f[1][k]
        o = f[2][k]
        points = v[:, :18].reshape(2, 2, 9, 3)[self.side]
        curve, B = self.local_fit(p, points)
        gap = curve[1::2, 0] - curve[::2, 0]
        pivot = curve[self.row]
        b = B[self.row]
        inv = (1.0 + b.square()).rsqrt()
        y = (p[:, 1] - pivot[:, 0]) * self.sign * inv
        z = p[:, 2] - pivot[:, 1]
        sigma = (C[:, 1, 1] + b.square() * C[:, 0, 0] - 2.0 * b * C[:, 0, 1]).clamp_min(1.0e-6).sqrt() * inv
        low = points[:, 0, :, 0].amin(1)
        high = points[:, 0, :, 0].amax(1)
        u = (p[:, 0] - low) / (high - low).clamp_min(1.0)
        near = self.near * gate((torch.minimum(u, 1.0 - u) - 0.1) / 0.13)
        center = v[:, 18:20].mean(1)
        radius = (p - center[self.side]).norm(dim=1)
        front = gate((radius - 11.15) / 1.8) * gate((2.7 - z) / 2.3) * gate((z + 6.5) / 3.5)
        footprint = (C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1].square()).clamp_min(0.0001).sqrt()
        incidence = torch.sigmoid((y - 2.3) / (sigma + 0.1) * 1.7)
        pressure = self.sum @ (near * front * o * footprint * incidence)
        stress = gate((pressure - self.floor) / self.rise)
        center_gap = (v[:, 11:16, 1] - v[:, 2:7, 1]).mean(1)
        open_gate = gate((center_gap[self.side] - 3.0) / 3.25) * gate((gap - 2.6) / 2.6)
        active = stress[self.group] * open_gate * near * self.amount
        excess = y + sigma * 1.10 - 1.30
        reach = 0.22 * F.softplus(excess / 0.22)
        soft = torch.tanh(reach / 1.55)
        derivative = torch.sigmoid(excess / 0.22) * (1.0 - soft.square())
        return p, C, o, b, inv, active, reach, soft, derivative, pressure

    def apply(self, f, state, spring: float = 0.24, attenuate: float = 0.71, narrow: float = 0.32):
        p, C, o, b, inv, active, reach, soft, derivative, _ = state
        shift = -self.sign * active * (1.55 * spring) * soft / inv
        j = active * derivative * narrow
        zero = shift * 0.0
        delta = torch.stack([zero, shift, zero], 1)
        J = self.I + self.I[:, 1][None, :, None] * torch.stack([b * j, -j, zero], 1)[:, None, :]
        S = J @ C @ J.transpose(1, 2)
        opacity = o * torch.exp(-attenuate * active * reach)
        return tuple(base.index_copy(0, self.idx, value) for base, value in zip(f, (p + delta, S, opacity))) + f[3:]

    def __call__(self, f, V, W=None):
        return self.apply(f, self.state(f, V[self.ids]))


# ---------------------------------------------------------------------------
# Tissue sheets hierarchy: Sheets -> Envelope -> Fold -> Independent -> Span -> Flow -> Local -> Tension
# ---------------------------------------------------------------------------


class Sheets:
    def __init__(self, net, sheets_path: Path, novelty_path: Path):
        a = net.A
        self.vtx = net.lid_field.vertices
        rest = self.rest = net.lid_field.rest

        def get(z):
            return torch.as_tensor(z, device=a.x.device)

        with np.load(sheets_path, allow_pickle=False) as src:
            ix = self.ids = get(src["ids"])
            self.x = get(src["rest"])
            self.shape = get(src["codes"]).float()
            self.material = get(src["material"]).flatten(1)
            self.chart = get(src["V"])[:, :, :18].flatten(1)
        if not torch.isin(ix, net.lid_field.idx).all() or (a.x[ix] - self.x).abs().max().item() > 0.001:
            raise ValueError("Incompatible ocular geometry")
        with np.load(novelty_path, allow_pickle=False) as pack:
            self.parent = get(pack["pose"])
            self.P = get(pack["P"])
        i = np.arange(18)
        w = np.stack([np.where(i // 9 == j % 2, 1.0, 0.31) * (0.65 + 0.35 * np.sin(np.pi * (i % 9) / 8.0)) for j in range(4)])
        self.norm = get((w / np.linalg.norm(w, axis=1, keepdims=True)).astype("f"))
        self.group = torch.arange(4, device=ix.device) // 2
        distances = (self.x[:, None] - rest[:, :18].reshape(36, 3)).norm(dim=2)
        d, j = distances.min(1)
        sid = self.side = j // 18
        self.part = a.part[ix]
        self.top = j % 18 < 9
        D = (self.x[:, None] - rest[sid, :18]).norm(dim=2)
        self.env = gate((7.4 - d) / 2.45)
        self.weights = (-0.5 * D.square() / 2.2**2).softmax(1)
        self.index = [torch.where(self.top & (sid == s))[0] for s in (0, 1)]
        self.axis = F.normalize(rest[:, 20] - rest[:, 18:20].mean(1), dim=1)

    def state(self, f, V):
        v = V[self.vtx]
        pose = v[:, :18]
        n = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1)
        feat = ((pose - self.rest[:, :18])[self.group] * self.norm[:, :, None]).flatten(1)
        query = torch.cat([feat / 1.75, n[self.group] * 4.7], 1)
        k = (-0.5 * (query[:, None] - self.parent).square().sum(2)).exp()
        novel = 1.0 - ((k[:, None, :] @ self.P).squeeze(1) * k).sum(1)
        middle = pose[:, 2:7, 1].mean(1)
        low = pose[:, 11:16, 1].mean(1)
        feature = torch.cat([middle * 2.0, low * 1.6, pose[:, ::2].flatten() * 0.3])
        d = (self.shape - feature).square().sum(1)
        wt = (-0.5 * d / 1.2**2).softmax(0)
        reference = (wt @ self.chart).reshape(2, 18, 3)
        delta = pose - reference
        gap = low - middle
        lateral = gate(((n[:, 0] - self.axis[:, 0]).abs() - 0.14) / 0.20)
        vertical = gate(((n[:, 1] - self.axis[:, 1]).abs() - 0.09) / 0.20)
        opened = gate((gap - 5.9) / 2.45)
        together = gate((0.21 - (n[0] - n[1]).norm()) / 0.13) * opened.prod()
        anomaly = novel.reshape(2, 2).amax(1)
        support = torch.lerp(anomaly, anomaly.amax().expand_as(anomaly), together)
        force = gate((support - 0.14) / 0.33) * lateral * opened
        material = (wt @ self.material).reshape(-1, 16)
        p = self.x + material[:, :3]
        shift = (delta[self.side] * self.weights[:, :, None]).sum(1)
        residual = f[0][self.ids] - p
        a, b = (residual[i] for i in self.index)
        length = torch.stack([t.square().sum(1).mean() for t in (a, b)]).clamp_min(1.0e-7).sqrt()
        travel = torch.stack([a.mean(0), b.mean(0)])
        return (force, material, p, shift, travel, length, vertical, delta, support)

    def apply(self, f, st, upper: float = 1.0, lower: float = 1.0, interior: float = 1.0, depth: float = 0.0, rgb: float = 0.0, motion: float = 0.0):
        force, material, p, shift, travel, length, vertical, _, _ = st
        s = self.side
        high = gate((length - 1.18) / 0.87)
        motion_gate = gate((length - 0.87) / 0.91)
        trust = (1.0 - 0.62 * high) * (1.0 - 0.72 * vertical)
        carrier = (self.part == 3).float()
        t = self.top.float() * (1.0 - carrier)
        l = (1.0 - t) * (1.0 - carrier)
        lift = (motion_gate * motion)[:, None] * travel
        pos = p + t[:, None] * lift[s] + (1.0 - t)[:, None] * shift
        adjust = depth * (carrier + l * 0.70)
        pos = pos + torch.stack([adjust * 0.0, adjust, adjust * 0.0], 1)
        env = self.env * force[s] * ((trust[s] * t * upper) + (l * lower + carrier * interior) * (1.0 - 0.56 * vertical[s]))
        z = (pos, material[:, 3:12].reshape(-1, 3, 3), material[:, 12], material[:, 13:])
        output = []
        for j, (a, b) in enumerate(zip(f, z)):
            u = env * (rgb if j == 3 else 1.0)
            output.append(a.index_copy(0, self.ids, torch.lerp(a[self.ids], b, u.reshape(-1, *([1] * (a.ndim - 1))))))
        return tuple(output)

    def __call__(self, f, V, W=None):
        return self.apply(f, self.state(f, V), lower=0.50, depth=0.40, motion=0.75)


class Envelope(Sheets):
    def __init__(self, net, sheets_path: Path, novelty_path: Path, contact_path: Path):
        super().__init__(net, sheets_path, novelty_path)
        dev = self.ids.device
        with np.load(contact_path, allow_pickle=False) as d:
            assert np.array_equal(d["ids"], self.ids.cpu().numpy())
            self.tp = torch.as_tensor(d["V"], device=dev)
            self.bank = torch.as_tensor(d["material"], device=dev).flatten(1)
        self.ref = self.encode(self.tp)
        k = torch.arange(18, device=dev)
        kernel = self.weights * torch.where((k[None, :] < 9) == self.top[:, None], 1.0, 0.05)
        self.sheet_weight = kernel / kernel.sum(1, keepdim=True).clamp_min(1.0e-6)
        self.decay = self.x.new_tensor([0.60, 1.0, 0.76])

    @staticmethod
    def encode(v: torch.Tensor) -> torch.Tensor:
        n = F.normalize(v[:, :, 20] - v[:, :, 18:20].mean(2), dim=2)
        hi = v[:, :, 2:7, 1].mean(2)
        lo = v[:, :, 11:16, 1].mean(2)
        return torch.stack([(lo - hi) / 0.47, hi / 0.84, lo / 0.94, n[:, :, 1] / 0.087], 2)

    def prepare(self, f, V):
        pose = V[self.vtx]
        st = self.state(f, V)
        n = F.normalize(pose[:, 20] - pose[:, 18:20].mean(1), dim=1)
        d = (self.ref - self.encode(pose[None])).square().sum(2)
        w = (-0.5 * d).softmax(0)
        ref = (self.tp * w[:, :, None, None]).sum(0)
        delta = pose[:, :18] - ref[:, :18]
        shift = (delta[self.side] * self.sheet_weight[:, :, None]).sum(1)
        code = (w.T @ self.bank).reshape(2, -1, 16)
        material = torch.where(self.side[:, None] == 0, code[0], code[1])
        gap = (pose[:, 11:16, 1] - pose[:, 2:7, 1]).mean(1)
        near = gate((gap - 0.18) / 1.6) * gate((8.7 - gap) / 2.9)
        lateral = gate(((n[:, 0] - self.axis[:, 0]).abs() - 0.10) / 0.23)
        confidence = gate((21.0 - d.amin(0)) / 13.0)
        novelty = st[-1]
        active = gate((novelty - 0.14) / 0.35) * near * lateral * confidence
        return st, material, shift, gap, novelty, confidence, active

    def roll(self, f, data, alpha=None, dx: float = 0.64, lum: float = 0.26, color_only: bool = False, support_only: bool = False, weight: float = 1.0):
        _, b, shift, _, _, _, active = data
        if alpha is not None:
            active = alpha
        pos = self.x + b[:, :3] + shift * self.decay * dx
        env = self.env * active[self.side] * weight
        vals = pos, b[:, 3:12].reshape(-1, 3, 3), b[:, 12], b[:, 13:]
        output = []
        for j, (x, u) in enumerate(zip(f, vals)):
            factor = lum if j == 3 else 1.0
            if color_only and j != 3 or support_only and j == 0:
                factor = 0.0
            scale = (env * factor).reshape(-1, *([1] * (x.ndim - 1)))
            output.append(x.index_copy(0, self.ids, torch.lerp(x[self.ids], u, scale)))
        return tuple(output)

    def __call__(self, f, V, W=None):
        return self.roll(f, self.prepare(f, V))


class Fold(Envelope):
    def __init__(self, net, sheets_path: Path, novelty_path: Path, contact_path: Path, domain_path: Path):
        super().__init__(net, sheets_path, novelty_path, contact_path)
        with np.load(domain_path, allow_pickle=False) as data:
            def tensor(k):
                return torch.as_tensor(data[k], device=self.x.device, dtype=self.x.dtype)

            self.centers = (tensor("anchors"), tensor("anchors1"))
            self.precision = (tensor("inv"), tensor("inv1"))

    def assess(self, p: torch.Tensor):
        center = p[:, 18:20].mean(1)
        n = F.normalize(p[:, 20] - center, dim=1)
        q = p[:, :18] - self.rest[:, :18]
        aperture = (q[:, 2:7, 1] - q[:, 11:16, 1]).mean(1)[:, None]
        h = torch.cat([aperture / 0.95, q.flatten(1) / 4.25, n * 5.2], 1)

        def score(j):
            a = (-0.5 * (self.centers[j] - h[j]).square().sum(1)).exp()
            return 1.0 - a @ (self.precision[j] @ a)

        raw = torch.stack([score(0), score(1)])
        link = gate((0.18 - (n[0] - n[1]).norm()) / 0.10)
        blend = torch.lerp(raw, raw.max().expand_as(raw), 0.52 * link)
        return raw, gate((blend - 0.27) / 0.53)

    def plan(self, f, V):
        v = V[self.vtx]
        st, mat, shift, gap, _, score, _ = self.prepare(f, V)
        raw, confidence = self.assess(v)
        d = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1) - self.axis
        horizontal = gate((abs(d[:, 0]) - 0.10) / 0.23)
        pitch = abs(d[:, 1])
        guarded = gate((gap - 0.30) / 1.55)
        hold = gate((gap - 5.8) / 2.6)
        b = confidence * guarded
        fully = b * horizontal * hold * gate((0.29 - pitch) / 0.14)
        mid = b * score * gate((8.4 - gap) / 2.6)
        return (fully, *st[1:]), mat, shift, mid, raw

    def join(self, f, state, magnitude: float = 0.55, rgb: float = 0.6, follow: float = 0.75, upper: float = 1.0, depth: float = 0.4):
        st, t, shift, mid, _ = state
        x, cov, o, color = self.apply(f, st, upper=upper, lower=0.50, depth=depth, motion=0.75)
        weight = self.env * mid[self.side] * magnitude
        pos = self.x + t[:, :3] + shift * self.decay * follow
        fields = (pos, t[:, 3:12].reshape(-1, 3, 3), t[:, 12], t[:, 13:])
        result = []
        for j, (u, v) in enumerate(zip((x, cov, o, color), fields)):
            amt = weight * (rgb if j == 3 else 1.0)
            w = amt.reshape(-1, *([1] * (u.ndim - 1)))
            result.append(u.index_copy(0, self.ids, torch.lerp(u[self.ids], v, w)))
        return tuple(result)

    def __call__(self, f, V, W=None):
        return self.join(f, self.plan(f, V))


class Independent(Fold):
    def __init__(self, net, sheets_path: Path, novelty_path: Path, contact_path: Path, domain_path: Path):
        super().__init__(net, sheets_path, novelty_path, contact_path, domain_path)
        self.diag = self.features(self.chart.reshape(-1, 2, 18, 3))
        assert bool((self.side[1:] >= self.side[:-1]).all())
        self.split = int((self.side == 0).sum())
        self.local_upper = (self.material[:, : self.split * 16].contiguous(), self.material[:, self.split * 16 :].contiguous())
        self.local_contact = (self.bank[:, : self.split * 16].contiguous(), self.bank[:, self.split * 16 :].contiguous())

    @staticmethod
    def features(face: torch.Tensor) -> torch.Tensor:
        a = face[:, :, 2:7, 1].mean(2)
        b = face[:, :, 11:16, 1].mean(2)
        return torch.cat([a[:, :, None] * 2.0, b[:, :, None] * 1.65, face[:, :, ::2].flatten(2) * 0.26], 2)

    @staticmethod
    def interpolate(w, x):
        return torch.cat([w[:, 0] @ x[0], w[:, 1] @ x[1]]).reshape(-1, 16)

    def plan(self, f, V):
        v = V[self.vtx]
        raw, conf = self.assess(v)
        pose = v[:, :18]
        n = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1)
        diff = n - self.axis
        gap = (pose[:, 11:16, 1] - pose[:, 2:7, 1]).mean(1)
        shift0 = (pose[:, 11:16, 1] - self.rest[:, 11:16, 1]).mean(1)
        lateral = gate((abs(diff[:, 0]) - 0.10) / 0.23)
        vertical = gate((abs(diff[:, 1]) - 0.09) / 0.20)
        high = gate((gap - 5.8) / 2.6)
        opening = gate((gap - 0.4) / 1.8)
        active = conf * lateral * high * gate((0.29 - abs(diff[:, 1])) / 0.14)
        active = active * gate((shift0 + 1.60) / 1.30)
        d = (self.diag - self.features(pose[None])).square().sum(2)
        wt = (-0.5 * d / 1.18**2).softmax(0)
        mat = self.interpolate(wt, self.local_upper)
        reference = (wt[:, :, None, None] * self.chart.reshape(-1, 2, 18, 3)).sum(0)
        delta = pose - reference
        pos = self.x + mat[:, :3]
        shift = (delta[self.side] * self.weights[:, :, None]).sum(1)
        residual = f[0][self.ids] - pos
        a, b = (residual[i] for i in self.index)
        length = torch.stack([t.square().sum(1).mean() for t in (a, b)]).clamp_min(1.0e-7).sqrt()
        travel = torch.stack([a.mean(0), b.mean(0)])
        st = active, mat, pos, shift, travel, length, vertical, delta, raw
        e = (self.ref - self.encode(v[None])).square().sum(2)
        w = (-0.5 * e).softmax(0)
        target = (self.tp * w[:, :, None, None]).sum(0)
        advance = ((pose - target[:, :18])[self.side] * self.sheet_weight[:, :, None]).sum(1)
        transfer = self.interpolate(w, self.local_contact)
        weight = conf * opening * gate((8.4 - gap) / 2.6) * gate((21.0 - e.amin(0)) / 13.0)
        return st, transfer, advance, weight, raw

    def __call__(self, f, V, W=None):
        return self.join(f, self.plan(f, V), magnitude=0.34, rgb=1.30)


class Span(Independent):
    def plan(self, f, V):
        previous, closure, roll, mid, raw = super().plan(f, V)
        active, mat, pos, shift, travel, length, vert, delta, _ = previous
        v = V[self.vtx]
        pose = v[:, :18]
        d = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1) - self.axis
        hi = pose[:, 2:7, 1].mean(1)
        lo = pose[:, 11:16, 1].mean(1)
        gap = lo - hi
        link = gate((0.21 - (d[0] - d[1]).norm()) / 0.13) * gate((gap.min() - 5.9) / 2.6)
        features = torch.cat([hi * 2.0, lo * 1.6, pose[:, ::2].flatten() * 0.3])
        err = (self.shape - features).square().sum(1)
        wt = (-0.5 * err / 1.2**2).softmax(0)
        pair = (wt @ self.material).reshape(-1, 16)
        use = link * (self.top & (self.part != 3)).float()
        mat = torch.lerp(mat, pair, use[:, None])
        pos = self.x + mat[:, :3]
        residual = f[0][self.ids] - pos
        u, h = (residual[j] for j in self.index)
        travel = torch.stack([u.mean(0), h.mean(0)])
        length = torch.stack([t.square().sum(1).mean() for t in (u, h)]).clamp_min(1.0e-7).sqrt()
        st = active, mat, pos, shift, travel, length, vert, delta, raw
        return st, closure, roll, mid, raw

    def rollup(self, f, data, magnitude: float = 0.30, color: float = 0.48, sag: float = 0.30):
        st, t, shift, mid, _ = data
        x, C, o, c = self.apply(f, st, upper=1.0, lower=0.50, depth=0.40, motion=0.75)
        pos = self.x + t[:, :3] + shift * self.decay * 0.75
        proposal = (pos, t[:, 3:12].reshape(-1, 3, 3), t[:, 12], t[:, 13:])
        weight = self.env * mid[self.side]
        outs = []
        for j, (a, b) in enumerate(zip((x, C, o, c), proposal)):
            blend = weight * (color if j == 3 else magnitude)
            scale = blend.reshape(-1, *([1] * (a.ndim - 1)))
            if j == 0:
                c0 = a[self.ids]
                delta = b - c0
                b = c0 + torch.stack([delta[:, 0], delta[:, 1] * sag, delta[:, 2]], 1)
            outs.append(a.index_copy(0, self.ids, torch.lerp(a[self.ids], b, scale)))
        return tuple(outs)

    def __call__(self, f, V, W=None):
        return self.rollup(f, self.plan(f, V))


class Flow(Span):
    def __init__(self, net, sheets_path: Path, novelty_path: Path, contact_path: Path, domain_path: Path, pitch_path: Path):
        super().__init__(net, sheets_path, novelty_path, contact_path, domain_path)
        self.local_upper = (self.material[:, : self.split * 16], self.material[:, self.split * 16 :])
        self.local_contact = (self.bank[:, : self.split * 16], self.bank[:, self.split * 16 :])
        dev = self.ids.device
        with np.load(pitch_path, allow_pickle=False) as d:
            if not np.array_equal(d["ids"], self.ids.cpu().numpy()):
                raise ValueError("Different ocular carrier order")
            t = self.aperture = torch.as_tensor(d["V"], device=dev)
            basis = torch.as_tensor(d["material"], device=dev).flatten(1)
        self.direction = F.normalize(t[:, :, 20] - t[:, :, 18:20].mean(2), dim=2)[:, :, 1]
        self.vertical = (basis[:, : self.split * 16], basis[:, self.split * 16 :])

    @staticmethod
    def pitch_support(raw, phi, delta):
        error = (delta[:, 11:16, 1] - delta[:, 2:7, 1]).mean(1)
        support = gate((raw - 0.27) / 0.53) * gate((abs(phi) - 0.104) / 0.132)
        return support * gate((2.1 - abs(error)) / 1.45)

    def forecast(self, f, V):
        data = self.plan(f, V)
        _, _, _, _, raw = data
        v = V[self.vtx]
        axis = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1)
        altitude = axis[:, 1]
        q = (-0.5 * ((self.direction - altitude) / 0.047).square()).softmax(0)
        obs = (self.aperture * q[:, :, None, None]).sum(0)
        phi = altitude - self.axis[:, 1]
        delta = v[:, :18] - obs[:, :18]
        support = self.pitch_support(raw, phi, delta)
        if hasattr(self, "blink_response"):
            # A closing rim can pass in and out of the measured pitch samples,
            # uncovering the globe mid-blink. Score the open pose and withdraw
            # its appearance smoothly. Keep the live displacement throughout.
            b, k, start, _ = self.blink_response.opening(v)
            opening, _ = self.assess(start)
            confidence = self.pitch_support(opening, phi, start[:, :18] - obs[:, :18])
            bound = confidence * (1.0 - gate(k / 0.5))
            active = gate((-phi - 0.08) / 0.14) * gate((0.67 - b) / 0.12)
            support = torch.where(b > 0.0, torch.lerp(support, bound, active), support)
        displacement = (delta[self.side] * self.sheet_weight[:, :, None]).sum(1)
        response = self.interpolate(q, self.vertical)
        return data, response, displacement, support

    def solve(self, f, cache, upper: float = 0.78, lower: float = 0.61, carry: float = 0.83, rgb: float = 0.48):
        data, b, delta, support = cache
        st, t, shift, mid, raw = data
        contact = mid * (1.0 - support)
        st = (st[0] * (1.0 - support), *st[1:])
        prev = self.rollup(f, (st, t, shift, contact, raw))
        top = (self.top & (self.part != 3)).to(self.x.dtype)
        amount = self.env * support[self.side] * (top * upper + (1.0 - top) * lower)
        target = self.x + b[:, :3] + delta * self.decay * carry
        values = (target, b[:, 3:12].reshape(-1, 3, 3), b[:, 12], b[:, 13:])
        ans = []
        for j, (x, y) in enumerate(zip(prev, values)):
            t_amt = amount * (rgb if j == 3 else 1.0)
            scale = t_amt.reshape(-1, *([1] * (x.ndim - 1)))
            ans.append(x.index_copy(0, self.ids, torch.lerp(x[self.ids], y, scale)))
        return tuple(ans)

    def __call__(self, f, V, W=None):
        return self.solve(f, self.forecast(f, V))


class Local(Flow):
    def assess(self, p: torch.Tensor):
        raw, _ = super().assess(p)
        return raw, gate((raw - 0.27) / 0.53)

    def plan(self, f, V):
        st, t, shift, mid, raw = Independent.plan(self, f, V)
        pose = V[self.vtx][:, :18]
        error = (self.diag - self.features(pose[None])).square().sum(2)
        wt = (-0.5 * error / 0.68**2).softmax(0)
        upper = self.interpolate(wt, self.local_upper)
        return self.transfer(f, st, upper), t, shift, mid, raw

    def transfer(self, f, st, upper):
        active, mat, pos, advance, travel, length, vert, delta, raw = st
        mat = torch.where((self.top & (self.part != 3))[:, None], upper, mat)
        pos = self.x + mat[:, :3]
        residual = f[0][self.ids] - pos
        u, h = (residual[j] for j in self.index)
        travel = torch.stack([u.mean(0), h.mean(0)])
        length = torch.stack([t.square().sum(1).mean() for t in (u, h)]).clamp_min(1.0e-7).sqrt()
        return active, mat, pos, advance, travel, length, vert, delta, raw


class Tension(Local):
    def __init__(self, net, sheets_path: Path, novelty_path: Path, contact_path: Path, domain_path: Path, pitch_path: Path):
        super().__init__(net, sheets_path, novelty_path, contact_path, domain_path, pitch_path)
        self.upper_ix = torch.stack([ids[:: max(1, len(ids) // 192)][:192] for ids in self.index])
        self.outer = self.material.reshape(len(self.material), -1, 16)[:, self.upper_ix, :3].contiguous()

    def distance(self, f, V):
        lid = (self.diag - self.features(V[self.vtx][None, :, :18])).square().sum(2)
        x = f[0][self.ids[self.upper_ix]] - self.x[self.upper_ix]
        err = (self.outer - x).square().sum(3).mean(2)
        return lid, err

    def plan(self, f, V):
        st, t, shift, mid, raw = Independent.plan(self, f, V)
        lid, outer = self.distance(f, V)
        wt = (-0.5 * (lid / 1.18**2 + outer / 0.50**2)).softmax(0)
        upper = self.interpolate(wt, self.local_upper)
        return self.transfer(f, st, upper), t, shift, mid, raw


# ---------------------------------------------------------------------------
# Lash Fringe -> Pin, Upper-crease Arch -> Strand, and half-space Lamina
# ---------------------------------------------------------------------------


class Fringe:
    def __init__(self, net):
        self.vtx = net.lid_field.vertices
        ids = net.lid_field.idx
        a = net.A
        r = net.lid_field.rest
        d, k = torch.cdist(a.x[ids].double(), r[:, :18].flatten(0, 1).double()).min(1)
        take = ((a.part[ids] == 0) | (a.part[ids] == 2)) & (k % 18 < 9) & (d < 7.35)
        self.ids = ids[take]
        self.side = k[take] // 18
        self.index = a.o[self.ids]
        self.I = torch.eye(3, device=ids.device)

    def terms(self, f, V):
        v = V[self.vtx]
        x, C, o, c = (t[self.ids] for t in f)
        eye = v[self.side, :9]
        curve, slope = Rim.local_fit(x, eye[:, None])
        n = torch.stack([-slope, torch.ones_like(slope), torch.zeros_like(slope)], 1)
        n = n / (1.0 + slope.square()).sqrt()[:, None]
        width = ((C @ n[:, :, None]).squeeze(2) * n).sum(1).clamp_min(0.0001).sqrt()
        offset = (x[:, 1] - curve[:, 0]) * n[:, 1]
        advance = curve[:, 1] - x[:, 2]
        gap = (v[:, 11:16, 1] - v[:, 2:7, 1]).mean(1)[self.side]
        reach = offset + 1.25 * width
        dark = gate((0.091 - c.mean(1)) / 0.062)
        spike = gate((reach - 1.35) / 1.35) * gate((width - 0.38) / 0.43)
        swollen = gate((o - self.index - 0.06) / 0.32)
        free = gate((advance - 0.15) / 1.10) * gate((6.3 - advance) / 2.8)
        partial = gate((gap - 0.36) / 0.51) * gate((7.7 - gap) / 1.6)
        upper = gate((offset + 0.15) / 1.2)
        danger = dark * spike * swollen * free * partial * upper
        return x, C, o, c, n, width, offset, danger

    def apply(self, f, terms, alpha: float = 0.70, shift: float = 0.32, squeeze: float = 0.22):
        x, C, o, _, n, width, _, weight = terms
        J = self.I - (squeeze * weight)[:, None, None] * n[:, :, None] * n[:, None, :]
        pos = x - (weight * shift * width)[:, None] * n
        cov = J @ C @ J.transpose(1, 2)
        opacity = o * (1.0 - alpha * weight)
        return tuple(a.index_copy(0, self.ids, b) for a, b in zip(f[:3], (pos, cov, opacity))) + f[3:]

    def __call__(self, f, V, W=None):
        return self.apply(f, self.terms(f, V))


class Pin(Fringe):
    def terms(self, f, V):
        base = super().terms(f, V)
        _, C, _, _, n, width, _, w = base
        t = torch.stack([n[:, 1], -n[:, 0], n[:, 2]], 1)
        l = (C @ t[:, :, None]).squeeze(2)
        lateral = ((l * t).sum(1) - ((l * n).sum(1) / width).square()).clamp_min(0.0001).sqrt()
        depth = C[:, 2, 2].clamp_min(0.0001).sqrt()
        shaft = gate((width / (lateral.square() + depth.square() + 0.03).sqrt() - 0.87) / 0.59)
        thin = gate((1.12 - lateral) / 0.43) * gate((1.20 - depth) / 0.50)
        active = thin * gate((0.39 - self.index) / 0.19) * (0.18 + 0.82 * shaft)
        return (*base[:-1], w * active)


class Arch:
    def __init__(self, net, width: float = 0.83):
        v = net.lid_field
        self.vtx = v.vertices
        self.assess = net.planes.assess
        a = net.A
        i = v.idx
        d, j = torch.cdist(a.x[i].double(), v.rest[:, :18].flatten(0, 1).double()).min(1)
        take = ((a.part[i] == 0) | (a.part[i] == 2)) & (j % 18 < 9) & (d < 8.0)
        self.ids = i[take]
        self.side = j[take] // 18
        self.strength = gate((8.0 - d[take].float()) / 2.35)
        self.width = width

    def terms(self, f, V):
        v = V[self.vtx]
        p = f[0][self.ids]
        upper = v[self.side, :9]
        dx = upper[:, :, 0] - p[:, None, 0]
        w = (-0.5 * dx.square() / 2.6**2).softmax(1)
        center = (upper * w[:, :, None]).sum(1)
        delta = upper - center[:, None, :]
        t = F.normalize((delta * (delta[:, :, 0] * w)[:, :, None]).sum(1), dim=1, eps=1.0e-6)
        dy = (p[:, 1] - center[:, 1]) - (p[:, 0] - center[:, 0]) * t[:, 1] / t[:, 0].clamp_min(0.16)
        gap = (v[:, 11:16, 1] - v[:, 2:7, 1]).mean(1)
        confidence = self.assess(v)[1] * gate((gap - 5.8) / 2.2)
        envelope = self.strength * gate((2.2 - dy) / 1.2) * gate((dy + 7.0) / 2.0)
        return t, envelope, confidence

    def apply(self, f, state):
        x, C, o, c = f
        t, envelope, confidence = state
        amp = self.width * confidence[self.side]
        B = C[self.ids]
        E = B + (amp.square() * envelope)[:, None, None] * t[:, :, None] * t[:, None, :]

        def area(M):
            return (M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1].square() + 0.001).clamp_min(0.0001).sqrt()

        alpha = o[self.ids] * (area(B) / area(E)).clamp(0.08, 1.0)
        return x, C.index_copy(0, self.ids, E), o.index_copy(0, self.ids, alpha), c

    def __call__(self, f, V, W=None):
        return self.apply(f, self.terms(f, V))


class Strand(Arch):
    def __init__(self, net, width: float = 0.83):
        super().__init__(net, width)
        self.pitch = self.height(net.lid_field.rest)

    @staticmethod
    def height(v):
        return F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1)[:, 1]

    def terms(self, f, V):
        t, e, confidence = super().terms(f, V)
        v = V[self.vtx]
        gap = (v[:, 11:16, 1] - v[:, 2:7, 1]).mean(1)
        raised = gate((self.pitch - self.height(v) - 0.125) / 0.25) * gate((gap - 7.6) / 1.55)
        return t, e, confidence * (1.0 - 0.88 * raised)


class Lamina:
    @torch.no_grad()
    def __init__(self, net, mode: str = "fine"):
        a = net.A
        lid = net.lid_field
        self.vtx = lid.vertices
        i = lid.idx
        X = a.x[i]
        n, j = torch.cdist(X.double(), lid.rest[:, :18].reshape(-1, 3).double()).min(1)
        take = ((a.part[i] == 0) | (a.part[i] == 2)) & (n < 6.3) & (j % 18 < 9)
        self.ids = i[take]
        self.side = j[take] // 18
        self.lock = gate((6.3 - n[take].float()) / 2.2)
        self.mode = mode
        self.fiber = gate((0.56 - a.c[self.ids].mean(1)) / 0.245)

    def variables(self, f, V):
        v = V[self.vtx]
        p, C, o = (a[self.ids] for a in f[:3])
        lids = v[self.side, :18].reshape(-1, 2, 9, 3)
        corners = v[:, :9, 0]
        curve, b = Rim.local_fit(p, lids)
        top, bottom = curve[::2], curve[1::2]
        b = b[::2]
        normal = torch.stack([-b, torch.ones_like(b), torch.zeros_like(b)], 1)
        normal = normal * torch.rsqrt(1.0 + b.square())[:, None]
        sigma = (C @ normal[:, :, None]).squeeze(2)
        var = (normal * sigma).sum(1)
        clearance = (p[:, 1] - top[:, 0]) * normal[:, 1]
        separation = bottom[:, 0] - top[:, 0]
        front = top[:, 1] - p[:, 2]
        a = v[:, 11:16, 1].mean(1) - v[:, 2:7, 1].mean(1)
        opened = gate((a[self.side] - 4.7) / 2.15) * gate((separation - 4.25) / 2.7)
        x = p[:, 0]
        ab = torch.minimum(x - corners.amin(1)[self.side], corners.amax(1)[self.side] - x)
        exposure = gate((ab - 1.7) / 2.9) * gate((front + 1.55) / 1.7) * gate((7.2 - front) / 2.2)
        return p, C, o, normal, sigma, var, clearance, front, opened * exposure * self.lock

    def fit(self, f, obs, limit, width, softness, force, dark=None):
        p, C, o, _, r, var, x, _, rate = obs
        std = (var.clamp_min(0.0001) + softness**2).sqrt()
        a = ((limit - x) / std).clamp(-5.0, 5.0)
        p0 = 0.5 * torch.erfc(-0.7071067812 * a)
        hazard = 0.3989422804 * torch.exp(-0.5 * a.square()) / p0.clamp_min(1.0e-8)
        process = rate * gate((x + 0.43 * std - width) / 0.90) * force
        if dark is not None:
            process = rate * gate((x - width) / 0.86) * force * torch.lerp(self.fiber, torch.ones_like(x), dark)
        k = (hazard * (a + hazard)).clamp(0.0, 0.93)
        u = r / std[:, None]
        shift = (process * hazard)[:, None] * u
        S = C - (k * process)[:, None, None] * (u[:, :, None] * u[:, None, :])
        alpha = o * (1.0 - process * (1.0 - p0))
        return tuple(t.index_copy(0, self.ids, q) for t, q in zip(f[:3], (p - shift, S, alpha))) + f[3:]

    def detach(self, f, obs, mode: str):
        _, _, _, _, _, _, _, z, _ = obs
        body = f[3][self.ids].mean(1)
        dark = gate((0.24 - body) / 0.17)
        if mode == "carbon":
            return self.fit(f, obs, 1.12, 1.18, 0.23, dark, 0.61)
        if mode == "root":
            return self.fit(f, obs, 1.14, 1.34, 0.245, dark * gate((z - 0.44) / 1.05), 0.82)
        if mode == "hang":
            return self.fit(f, obs, 1.38, 1.48, 0.265, dark * gate((z - 0.37) / 0.86), 1.0)
        raise ValueError(mode)

    def __call__(self, f, V, W=None):
        if self.mode == "lift":
            v = V[self.vtx]
            n = F.normalize(v[:, 20] - v[:, 18:20].mean(1), dim=1)
            lift = gate((0.025 - n[:, 1]) / 0.152)
            gap = (v[:, 11:16, 1] - v[:, 2:7, 1]).mean(1)
            amount = (lift * gate((gap - 7.1) / 1.55))[self.side]
            obs = self.variables(f, V)
            return self.fit(f, obs, 1.02, 0.86, 0.24, amount, 0.08)
        if self.mode in ("carbon", "root", "hang"):
            return self.detach(f, self.variables(f, V), self.mode)
        jobs = {
            "fine": (1.05, 0.44, 0.27, 1.0),
            "strict": (0.62, 0.15, 0.23, 1.0),
            "soft": (1.38, 0.74, 0.32, 1.0),
            "fiber": (1.08, 0.74, 0.24, 1.0, 0.0),
            "deep": (1.26, 1.13, 0.27, 1.0, 0.0),
            "reach": (1.52, 1.43, 0.31, 1.0, 0.17),
        }
        return self.fit(f, self.variables(f, V), *jobs[self.mode])

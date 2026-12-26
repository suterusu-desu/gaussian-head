"""Learnable volumetric expression response hierarchy (Response -> Refined -> Articulate -> Dental)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_rig import polar_decompose_3x3, rodrigues
from .base_rig import cage_weight as weight
from .material import Material, blend, portrait
from .raster import T, mv, project, save_torch, smooth, stage_fade


def neighborhood(r):
    v = r.V_rest_np
    n = len(v)
    lists = [set() for _ in range(n)]
    for a, b, c in r.F_np:
        lists[a].update([b, c])
        lists[b].update([a, c])
        lists[c].update([a, b])
    l = max(map(len, lists))
    ids = np.zeros((n, l), dtype="int64")
    w = np.zeros((n, l), "f")
    for i, adj in enumerate(lists):
        j = np.array(sorted(adj), dtype=int)
        if len(j) == 0:
            j = np.array([i])
        ids[i, : len(j)] = j
        w[i, : len(j)] = 1.0 / len(j)
    return torch.as_tensor(ids, device=r.device), T(w, device=r.device)[:, :, None]


def upper_gate(X: torch.Tensor, extended: bool = False) -> torch.Tensor:
    x, y, z = X.unbind(1)
    base = weight(X) * smooth((99.0 - y) / 19.0) * smooth((68.0 - (x - 4.0).abs()) / 18.0)
    if not extended:
        return base
    chin = smooth((y - 68.0) / 12.0) * smooth((152.0 - y) / 35.0) * smooth((-z - 7.0) / 25.0) * smooth((65.0 - (x - 4.0).abs()) / 22.0)
    front = smooth((y + 36.0) / 11.0) * smooth((105.0 - y) / 19.0) * smooth((-z - 12.0) / 26.0) * smooth((68.0 - (x - 4.0).abs()) / 18.0)
    return torch.maximum(base, torch.maximum(front, chin))


def masks(X: torch.Tensor) -> torch.Tensor:
    x, y, _ = X.unbind(1)
    top = 1.0 - smooth((y - 12.0) / 22.0)
    bottom = smooth((y - 28.0) / 25.0)
    edge = smooth(((x - 4.0).abs() - 6.0) / 13.0)
    l = smooth((x - 2.0) / 4.0)
    return torch.stack([l * edge * top, (1.0 - l) * edge * top, (1.0 - edge * top) * (1.0 - bottom), bottom], dim=1)


class Map(nn.Module):
    def __init__(self, n: int, k: int, device):
        super().__init__()
        self.k = k
        self.direct = nn.Linear(n, k, bias=False, device=device)
        self.hidden = nn.Sequential(
            nn.Linear(n, 96, device=device),
            nn.SiLU(),
            nn.Linear(96, 96, device=device),
            nn.SiLU(),
            nn.Linear(96, k, bias=False, device=device),
        )
        self.register_buffer("neutral", torch.zeros(n, device=device), persistent=False)

    def forward(self, e: torch.Tensor):
        a, b = self.hidden(torch.stack([e, self.neutral])).unbind(0)
        raw = self.direct(e) + a - b
        return 1.4 * torch.tanh(raw), raw.square().mean()


class Part(nn.Module):
    def __init__(self, A: Material, mask: torch.Tensor, vmask: torch.Tensor, size: int, k: int):
        super().__init__()
        idx = torch.nonzero(mask > 0.002).flatten()
        vb = torch.nonzero(vmask > 0.0001).flatten()
        self.register_buffer("index", idx, persistent=False)
        self.register_buffer("vertices", vb, persistent=False)
        self.register_buffer("w", mask[idx, None], persistent=False)
        self.register_buffer("wv", vmask[vb, None], persistent=False)
        self.mapper = Map(size, k, A.r.device)
        self.offset = nn.Parameter(torch.randn((k, len(vb) * 3), device=A.r.device) * 0.001)
        self.detail = nn.Parameter(torch.randn((k, len(idx) * 11), device=A.r.device) * 0.001)

    def forward(self, signal: torch.Tensor):
        z, reg = self.mapper(signal)
        return ((z @ self.offset).view(-1, 3) * self.wv, (z @ self.detail).view(-1, 11) * self.w, reg, z)


class Response(nn.Module):
    def __init__(self, A: Material, compact: bool = False, extended: bool = False):
        super().__init__()
        self.A = A
        self.compact = compact
        r = A.r
        dev = r.device
        self.adj, self.wt = neighborhood(r)
        X = A.cf
        V = r.V_rest
        p = A.part[A.face]
        self.ix = p
        self.opaque = (p == 6) | (p == 7) | (p == 9) | (p == 10)

        def gt(name: str):
            return torch.tensor(r.G[name], device=dev)

        self.arch = torch.nonzero(gt("lower_teeth_and_gums")).flatten()
        self.arch_c = V[self.arch].mean(0)
        self.arch_ref = V[self.arch] - self.arch_c
        self.localfit = torch.linalg.solve(self.arch_ref.T @ self.arch_ref, self.arch_ref.T)
        oral = (p == 8) | (p == 11)
        organ = gt("mouth_sock") | gt("tongue")
        rest_w = masks(X) * upper_gate(X, extended)[:, None] * (~self.opaque)[:, None]
        rest_v = masks(V) * upper_gate(V, extended)[:, None] * (~(gt("eyes") | gt("teeth") | gt("ears")))[:, None]
        rest_w[oral, :3] = 0.0
        rest_w[oral, 3] = 1.0
        rest_v[organ, :3] = 0.0
        rest_v[organ, 3] = 1.0
        self.disp_scale = torch.where(organ[:, None], 2.3, 3.5)
        self.detail_scale = torch.where(
            (A.eye_lids[A.face] | (p == 4) | (p == 5) | oral)[:, None],
            T([[0.42, 0.42, 0.32, 0.3, 0.3, 0.25, 0.31, 0.31, 0.32, 0.22, 0.22]], device=dev),
            T([[0.085, 0.085, 0.12, 0.24, 0.24, 0.12, 0.10, 0.10, 0.18, 0.12, 0.12]], device=dev),
        )
        self.gain = smooth((X[:, 1] + 36.0) / (9.0 if extended else 16.0))[:, None]
        lm = np.load(A.ctx.resolve_landmarks())["landmark_indices"]
        skin = r.G["skin_exterior"][lm]

        def region(pos, i):
            a, b, _ = pos.T
            return [(a >= 4) & (b < 28), (a <= 4) & (b < 28), (abs(a - 4) < 41) & (b < 59), (b > 33) & (b < 100)][i]

        self.parts = nn.ModuleList()
        self.control_pts = []
        self.control_slices = [slice(0, 100), slice(100, 200), slice(0, 350), slice(200, 382)]
        for i, rank in enumerate([14, 14, 18, 24] if not compact else [8, 8, 12, 14]):
            ok = skin & region(r.V_rest_np[lm], i)
            cur = lm[ok][::3]
            self.control_pts.append(torch.as_tensor(cur, device=dev))
            feat = self.control_slices[i]
            self.parts.append(Part(A, rest_w[:, i], rest_v[:, i], feat.stop - feat.start + 3 * len(cur), rank))
        self.norm = T([1.45] * 350 + [7.5] * 32 + [1.45], device=dev)
        self.inside = ((p == 6) | (p == 8) | (p == 9) | (p == 10) | (p == 11)).nonzero().flatten()
        self.iw = A.face[self.inside]
        self.inner = nn.Parameter(torch.zeros((len(self.inside), 10), device=dev))
        self.inner_m = torch.where((p[self.inside] == 6)[:, None], 0.28, 0.72)
        self.warmth = T([[0.54, -0.15, -0.49]], device=dev)
        self.color0 = A.c
        self.appearance = nn.Sequential(
            nn.Linear(5, 40, device=dev),
            nn.SiLU(),
            nn.Linear(40, 8, bias=False, device=dev),
        )
        self.eyeshine = nn.Parameter(torch.zeros((8, len(A.globe)), device=dev))
        self.appearance0 = T([0, 0, 0, 0, 0], device=dev)
        self.front = T([0.0, 0.0, -1.0], device=dev)
        self.fmt = {"source": A.source, "compact": compact}

    def rigidify(self, V: torch.Tensor) -> torch.Tensor:
        X = V[self.arch]
        ctr = X.mean(0)
        F_mat = (self.localfit @ (X - ctr)).T
        R, _ = polar_decompose_3x3(F_mat[None])
        return V.index_copy(0, self.arch, self.arch_ref @ R[0].T + ctr)

    def codes(self, V0: torch.Tensor, e: torch.Tensor):
        e = e / self.norm
        d = V0 - self.A.r.V_rest
        z = []
        for i, (sel, sl) in enumerate(zip(self.control_pts, self.control_slices)):
            geom = d[sel].flatten()
            if i == 3 and hasattr(self, "oral_probes"):
                geom = self.oral_probes.apply(geom)
            geom = geom / (3.8 if i < 3 else 6.0)
            z.append(torch.cat([e[sl], geom]))
        return z

    def correct(self, V0: torch.Tensor, e: torch.Tensor):
        features = self.codes(V0, e)
        dv = torch.zeros_like(V0)
        delta = self.A.x.new_zeros((len(self.A.face), 11))
        reg = e.new_zeros(())
        codes = []
        for branch, feature in zip(self.parts, features):
            dv0, dx, pen, z = branch(feature)
            dv = dv.index_add(0, branch.vertices, dv0)
            delta = delta.index_add(0, branch.index, dx)
            reg = reg + 0.00005 * pen
            codes.append(z)
        dv = self.disp_scale * torch.tanh(dv)
        for _ in range(2):
            mean = (dv[self.adj] * self.wt).sum(1)
            dv = torch.lerp(dv, mean, 0.43)
        V = self.rigidify(V0 + dv)
        delta = torch.tanh(delta) * self.gain
        if hasattr(self, "skin_map"):
            # Dynamic size, opacity and color stay local only off the shared skin.
            delta = torch.cat((delta[:, :6], delta[:, 6:].masked_fill(self.skin_map.mask[:, None], 0.)), 1)
        disp = mv(self.A.r.R_c[self.A.bf], delta[:, :3] * self.detail_scale[:, :3])
        dr = delta[:, 3:6] * self.detail_scale[:, 3:6]
        ds = F.pad(delta[:, 6:8] * self.detail_scale[:, 6:8], (0, 1))
        oo = delta[:, 8] * 1.8
        dc = delta[:, 9:10] * torch.where(self.detail_scale[:, 9:10] > 0.2, 0.32, 0.235)
        dc = dc + delta[:, 10:11] * self.detail_scale[:, 10:11] * self.warmth
        inner = self.inner.tanh()
        dp = inner[:, :3] * self.inner_m
        disp = disp.index_add(0, self.inside, dp)
        ds = ds.index_add(0, self.inside, 0.52 * inner[:, 3:6])
        oo = oo.index_add(0, self.inside, 3.5 * inner[:, 6])
        dc = dc.index_add(0, self.inside, self.chroma(inner[:, 7:10], 0.4, 0.18))
        bend = ((mean - dv).square().sum(-1)).mean()
        reg = reg + 0.0016 * dv.square().mean() + 0.041 * bend + 0.0030 * delta.square().mean() + 0.003 * inner.square().mean()
        return V, (disp, dr, ds, oo, dc), reg, torch.cat(codes)

    def chroma(self, value: torch.Tensor, scale: float, ratio: float) -> torch.Tensor:
        t = value.mean(1, keepdim=True)
        return scale * (t + ratio * (value - t))

    def eye_response(self, g: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        cam = -(W[:3, :3].T @ W[:3, 3])
        angular = F.normalize(cam, dim=0) - self.front
        if g.ndim == 2:
            right = self.eye_response(g[1], W)[: len(self.A.eye_r)]
            left = self.eye_response(g[0], W)[len(self.A.eye_r) :]
            return torch.cat([right, left])
        h = torch.cat([g / 30.0, angular])
        a, b = self.appearance(torch.stack([h, self.appearance0])).unbind(0)
        residual = 0.38 * torch.tanh((a - b) @ self.eyeshine)
        return residual[:, None]

    def field(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = False):
        A = self.A
        V0 = A.geometry(e, g, w)
        V, extra, reg, code = self.correct(V0, e)
        if getattr(A.r, "contact", None) is not None:
            # A learned displacement may cross the lining again. Recheck
            # the final surface in head coordinates before splat transport.
            V = A.r.contact.tuck(V, iterations=4)
            V = A.r.contact.globe(V, A.I[:, 2])
        J, U, Tc, lo, hi = blend(A.r, V, A.kernel)
        rig = (V, J, U, Tc, lo, hi)
        inherit = A.inherit(e)
        state = A.transport(rig, inherit, extra)
        x, cov, o, c = A.radiance(state, V, W, fade, eye_dc=extra[-1][A.globe_f] + self.eye_response(g, W))
        return (x, cov, o, c), reg, code, V, lo

    def forward(self, e, g, W, K, size: int = 720, w=None, fade: bool = False, tags: bool = False):
        A = self.A
        (x, cov, o, c), reg, code, V, lo = self.field(e, g, W, w, fade)
        rgb, alpha, weights, info = self.raster((x, cov, o, c), W, K, size, A.tags if tags else None)
        return rgb, alpha, weights, reg, code, V, lo

    def raster(self, field, W, K, size, extras=None, packet=None):
        A = self.A
        if self.fmt.get("angular_integral"):
            from .optics import integrate

            emission = self.reflection.packet if packet is None else packet
            ocular = getattr(self, "ocular", None)
            if getattr(ocular, "pose", None) is not None:
                from .ocular.wet import integrate_wet

                return integrate_wet(ocular, field, W, K, A.bg, size, A.eps, A.globe, emission, extras)
            return integrate(field, W, K, A.bg, size, A.eps, A.globe, emission, extras)
        x, cov, o, c = field
        return project(x, None, None, o, c, W, K, A.bg, size, A.eps, extras, cov=cov)

    def groups(self):
        return [
            ([getattr(a, "offset") for a in self.parts], 0.00195),
            ([getattr(a, "detail") for a in self.parts], 0.0031),
            ([p for a in self.parts for p in a.mapper.parameters()], 0.00098),
            ([self.inner], 0.0075),
            ([self.eyeshine, *self.appearance.parameters()], 0.003),
        ]

    def write(self, path, step: int) -> None:
        save_torch(path, weights=self.state_dict(), model=self.fmt, step=step)


class Refined(Response):
    def __init__(self, A: Material, compact: bool = False):
        super().__init__(A, compact, extended=True)
        self.fmt["refined"] = True
        r = A.r
        dev = r.device

        def index(q):
            return torch.as_tensor(np.flatnonzero(q), device=dev, dtype=torch.long)

        self.upper = index(r.G["upper_teeth_and_gums"])
        self.orbs = index(r.G["eyes"])
        self.usteel = index(r.G["upper_teeth_and_gums"][r.F_np].all(1))
        self.lsteel = index(r.G["lower_teeth_and_gums"][r.F_np].all(1))
        X = A.cf
        support = upper_gate(X, True) * ((self.ix <= 5) & (self.ix != 1))
        self.live = (support > 0.002).nonzero().flatten()
        self.gate = support[self.live, None]
        self.basis = A.r.R_c[A.bf[self.live]]
        self.paint = nn.Parameter(torch.zeros((len(self.live), 10), device=dev))
        self.limit = A.uv[self.live].clamp(0.1, 0.62) * T([[0.27, 0.27, 0.30]], device=dev)
        self.enamel = ((A.part == 9) | (A.part == 10)).nonzero().flatten()
        self.lip = index(r.G["upper_lip"] | r.G["lower_lip"])[::7]
        self.oral_rest = r.V_rest[self.lip]
        self.dentfeat = nn.Sequential(
            nn.Linear(len(self.lip) * 3 + 3, 48, device=dev),
            nn.SiLU(),
            nn.Linear(48, 80, bias=True, device=dev),
        )
        nn.init.zeros_(self.dentfeat[-1].bias)
        nn.init.zeros_(self.dentfeat[-1].weight)
        x, y, z = A.x[self.enamel].unbind(1)
        arclength = torch.atan2(x - 5.0, -z - 51.0)
        angle = torch.linspace(-1.66, 1.66, 10, device=dev)
        height = torch.linspace(-9.0, 8.0, 4, device=dev)
        inf = A.part[self.enamel] == 10
        rel_y = y - torch.where(inf, 77.0, 69.0)
        phi = F.softmax(-0.5 * ((arclength[:, None] - angle[None]) / 0.25) ** 2, dim=1)
        eta = F.softmax(-0.5 * ((rel_y[:, None] - height[None]) / 3.2) ** 2, dim=1)
        sec = F.one_hot(inf.long(), 2).float()
        self.lighting = (sec[:, :, None, None] * eta[:, None, :, None] * phi[:, None, None, :]).flatten(1)
        self.rim_top = []
        self.rim_bottom = []
        for u, v in r.eye_rim_tensors:
            self.rim_top.append(u)
            self.rim_bottom.append(v)

    def correct(self, V0: torch.Tensor, e: torch.Tensor):
        V, (dp, dr, ds, do, dc), reg, code = super().correct(V0, e)
        A = self.A
        V = V.index_copy(0, self.upper, A.r.V_rest[self.upper])
        V = V.index_copy(0, self.orbs, V0[self.orbs])
        tex = torch.tanh(self.paint) * self.gate
        d = mv(self.basis, tex[:, :3] * self.limit)
        dp = dp.index_add(0, self.live, d)
        ds = ds.index_add(0, self.live, 0.42 * tex[:, 3:6])
        do = do.index_add(0, self.live, 1.75 * tex[:, 6])
        dc = dc.index_add(0, self.live, self.chroma(tex[:, 7:10], 0.265, 0.25))
        reg = reg + 0.00165 * tex.square().mean()
        return V, (dp, dr, ds, do, dc), reg, code

    def illuminate(self, V: torch.Tensor, c: torch.Tensor, ctr: torch.Tensor):
        geo = torch.cat([(V[self.lip] - self.oral_rest).flatten(), ctr - self.arch_c]) / 10.0
        coeff = self.dentfeat(geo)
        gain = 1.0 + 0.53 * torch.tanh(self.lighting @ coeff)
        return c.index_copy(0, self.enamel, c[self.enamel] * gain[:, None]), 0.00011 * coeff.square().mean()

    def components(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = False):
        A = self.A
        V0 = A.geometry(e, g, w)
        V, extra, reg, code = self.correct(V0, e)
        if getattr(A.r, "contact", None) is not None:
            # A learned displacement may cross the lining again. Recheck
            # the final surface in head coordinates before splat transport.
            V = A.r.contact.tuck(V, iterations=4)
            V = A.r.contact.globe(V, A.I[:, 2])
        if hasattr(self, "mentalis"):
            extra = (*extra[:-1], self.mentalis(e, extra[-1]))
        if hasattr(self, "canthus"):
            V, extra = self.canthus.apply(V, extra)
        if hasattr(self, "brow_transport"):
            V = self.brow_transport.apply(V)
        if hasattr(self, "arc"):
            V = self.arc.apply(V)
        J, U, Tc, lo, hi = blend(A.r, V, A.kernel)
        X = V[self.arch]
        ctr = X.mean(0)
        R = (self.localfit @ (X - ctr)).T

        def impose(t):
            t = t.index_copy(0, self.usteel, A.I.expand(len(self.usteel), 3, 3))
            return t.index_copy(0, self.lsteel, R.expand(len(self.lsteel), 3, 3))

        J = impose(J)
        U = impose(U)
        top = A.r.T_c[self.usteel]
        if hasattr(self, "maxilla"):
            top = top + self.maxilla
        Tc = Tc.index_copy(0, self.usteel, top)
        Tc = Tc.index_copy(0, self.lsteel, (A.r.T_c[self.lsteel] - self.arch_c) @ R.T + ctr)
        rig = (V, J, U, Tc, lo, hi)
        inherit = A.inherit(e)
        if hasattr(self, "skin_map"):
            extra, inherit = self.skin_map.transport(extra, inherit, e, W)
        state = A.transport(rig, inherit, extra)
        if hasattr(self, "skin_map") and hasattr(self.skin_map, "contact"):
            state = self.skin_map.contact.apply(V, state)
        return state, V, extra, reg, code, lo, ctr

    def field(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = False):
        A = self.A
        state, V, extra, reg, code, lo, ctr = self.components(e, g, W, w, fade)
        light = extra[-1][A.globe_f] + self.eye_response(g, W)
        modern = self.fmt.get("jaw_material", {}).get("anchor", False)
        x, cov, o, c = A.radiance(state, V, W, fade and not modern, eye_dc=light)
        if modern:
            from .skin_neck import jowl_active

            gate = jowl_active(e)
            x, cov = self.rim_limit(V, x, cov, gate=gate)
            x, cov, o, c = self.jowl(V, x, cov, o, c, gate=gate)
        else:
            if hasattr(self, "rim_limit"):
                x, cov = self.rim_limit(V, x, cov)
            if hasattr(self, "jowl"):
                x, cov, o, c = self.jowl(V, x, cov, o, c)
        c, delta = self.illuminate(V, c, ctr)
        if hasattr(self, "cervical"):
            x, cov, o, c = self.cervical(V, e, self.torso, x, cov, o, c)
        if hasattr(self, "silhouette"):
            o = self.silhouette.apply(x, o, W, self.silhouette_body)
        if hasattr(self, "collar"):
            x, cov = self.collar(x, cov, self.torso)
        if modern and fade:
            c, o = self.display(x, W, c, o)
        return (x, cov, o, c), reg + delta, code, V, lo

    def display(self, x, W, c, o):
        A = self.A
        if getattr(A, "presentation", 0):
            return portrait(x, W, A.bg, c, o, A.presentation)
        return stage_fade(x, W, A.bg, c), o

    def groups(self):
        groups = super().groups()
        return [(p, lr * k) for (p, lr), k in zip(groups, [0.35, 0.62, 0.28, 0.69, 0.6])] + [
            ([self.paint], 0.0048),
            (list(self.dentfeat.parameters()), 0.0014),
        ]

    def rim_gap(self, V: torch.Tensor) -> torch.Tensor:
        def resample(u):
            return F.interpolate(V[u].T.unsqueeze(0), size=21, mode="linear", align_corners=True)[0].T

        return torch.stack([(resample(bottom) - resample(top))[2:-2] for top, bottom in zip(self.rim_top, self.rim_bottom)])


class Frontalis(nn.Module):
    """Forehead compression in 3D material space, decoupled from lid closure."""

    def __init__(self, A: Material):
        super().__init__()
        from scipy.interpolate import LinearNDInterpolator
        from scipy.spatial import cKDTree

        r = A.r
        dev = r.device
        X = A.cf
        x, y, z = X.unbind(1)
        v = r.V_rest_np
        pts = v[r.G["skin_exterior"] & (v[:, 2] < -32) & (abs(v[:, 0] - 4) < 65) & (v[:, 1] < 12)]
        surf = LinearNDInterpolator(pts[:, :2], pts[:, 2], fill_value=100.0)
        eligible = (y > -62.0) & (y < -11.0) & (z < -42) & ((x - 4).abs() < 53)
        detected = eligible.nonzero().flatten()
        group = X[detected].detach().cpu().numpy()
        dz = T(group[:, 2] - surf(group[:, :2]), device=dev)
        shape = smooth((y + 62.0) / 11.0) * smooth((-y - 11.0) / 13.0) * smooth((53.0 - (x - 4.0).abs()) / 17.0)
        shape = shape[detected] * smooth((6.8 - dz.abs()) / 5.0)
        self.ix = detected[shape > 0.003]
        self.support = shape[shape > 0.003, None]
        self.local = r.R_c[A.bf[self.ix]]
        self.width = A.uv[self.ix].clamp(0.14, 0.68)
        B = r.B_exp.reshape(383, -1, 3)
        probes = []
        for key in ("right_brow_region", "middle_brow_region", "left_brow_region"):
            zone = torch.as_tensor(r.G[key] & (v[:, 2] < -46.0), device=dev)
            probes.append(B[:, zone, 1].mean(1))
        self.readout = torch.stack(probes, 1)
        self.side = F.softmax(-0.5 * ((x[self.ix, None] - T([-24.0, 4.0, 32.0], device=dev)) / 16.0).square(), 1)
        self.aux = nn.Sequential(
            nn.Linear(200, 40, bias=False, device=dev),
            nn.SiLU(),
            nn.Linear(40, 7, bias=False, device=dev),
        )
        nn.init.normal_(self.aux[-1].weight, std=0.016)
        self.response = nn.Parameter(torch.zeros((11, len(self.ix) * 9), device=dev))
        self.unit = T([[0.24, 0.38, 0.42]], device=dev)
        pos = X[self.ix].cpu().detach().numpy()
        _, adj = cKDTree(pos).query(pos, k=5)
        self.near = torch.as_tensor(adj[:, 1:], dtype=torch.long, device=dev)

    def signal(self, e: torch.Tensor):
        if hasattr(self, "effort"):
            e = torch.cat([self.effort, e[200:]])
        d = -(e @ self.readout)
        f = smooth((d - 0.37) / 3.25)
        center = f.mean()
        t = torch.cat([f, center[None], 0.65 * self.aux(e[:200]).tanh()])
        active = smooth(((self.side @ d)[:, None] - 0.20) / 1.4)
        return t, active * self.support

    def forward(self, e: torch.Tensor, extra):
        dp, dr, ds, opacity, color = extra
        t, w = self.signal(e)
        response = (t @ self.response).reshape(-1, 9).tanh() * w
        local = response[:, :3] * self.unit
        dp = dp.index_add(0, self.ix, mv(self.local, local))
        dr = dr.index_add(0, self.ix, 0.32 * response[:, 3:6])
        ds = ds.index_add(0, self.ix, F.pad(0.21 * response[:, 6:8], (0, 1)))
        color = color.index_add(0, self.ix, (0.25 * response[:, 8:9]).expand(-1, 3))
        smoothness = (local - local[self.near].mean(1)).square().mean()
        reg = 0.009 * smoothness + 0.002 * response.square().mean() + 0.00008 * self.response.square().mean()
        return (dp, dr, ds, opacity, color), reg

    def groups(self):
        return [([self.response], 0.0135), (list(self.aux.parameters()), 0.003)]


class Articulate(Refined):
    def __init__(self, A: Material, compact: bool = False):
        super().__init__(A, compact)
        from .optics import Reflection

        self.fmt["articulate"] = True
        self.reflection = Reflection(A)
        self.tissue = Frontalis(A)

    def correct(self, V0: torch.Tensor, e: torch.Tensor):
        V, extra, reg, code = super().correct(V0, e)
        extra, penalty = self.tissue(e, extra)
        return V, extra, reg + penalty, code

    def field(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = False):
        (x, cov, o, c), reg, code, V, lo = super().field(e, g, W, w, fade)
        if getattr(self, "raw_eye", False):
            return (x, cov, o, c), reg, code, V, lo
        if hasattr(self, "lens"):
            (x, cov, o, c), cost = self.lens(x, cov, o, c, V, W)
            reg = reg + cost
        if hasattr(self, "lid_field"):
            (x, cov, o, c), correction = self.lid_field(x, cov, o, c, V)
            reg = reg + correction
        if hasattr(self, "rim_support"):
            x, cov = self.rim_support(x, cov, V)
        if hasattr(self, "opening"):
            x, cov, o, c = self.opening((x, cov, o, c), V, W)
        c, light_cost = self.reflection(x, V, W, c)
        if hasattr(self, "strain"):
            effort = getattr(self.tissue, "effort", e[:200])
            (x, cov, o, c), pressure, _ = self.strain(x, cov, o, c, effort)
            reg = reg + pressure
        if hasattr(self, "fibers"):
            x, cov, o, c = self.fibers.apply((x, cov, o, c), V, e, W, brow=self.arc.command)
        if hasattr(self, "quiet_brow"):
            x, cov, o, c = self.quiet_brow.apply((x, cov, o, c), W)
        if hasattr(self, "loose_lock"):
            x, cov, o, c = self.loose_lock.bind((x, cov, o, c), W)
        if hasattr(self, "fringe"):
            c = self.fringe.apply(c, self.tissue.signal(e)[0])
        if hasattr(self, "brow_glint"):
            c = self.brow_glint.apply(c)
        if hasattr(self, "restraint"):
            x, cov, o, c = self.restraint((x, cov, o, c), V, W)
        if hasattr(self, "planes"):
            x, cov, o, c = self.planes((x, cov, o, c), V, W)
        if hasattr(self, "wet_rim"):
            x, cov, o, c = self.wet_rim((x, cov, o, c), V, W)
        if hasattr(self, "lash_guard"):
            x, cov, o, c = self.lash_guard((x, cov, o, c), V, W)
        if hasattr(self, "lamina"):
            x, cov, o, c = self.lamina((x, cov, o, c), V, W)
        if hasattr(self, "strands"):
            x, cov, o, c = self.strands((x, cov, o, c), V, W)
        if hasattr(self, "ocular"):
            x, cov, o, c = self.ocular((x, cov, o, c), V, W)
        return (x, cov, o, c), reg + light_cost, code, V, lo

    def groups(self):
        return super().groups() + self.extra_groups()

    def extra_groups(self):
        return self.reflection.groups() + self.tissue.groups()


def _aperture_step(t: torch.Tensor):
    u = t.clamp(0.0, 1.0)
    return u.square() * (3.0 - 2.0 * u), 6.0 * u * (1.0 - u)


class Aperture(nn.Module):
    """Differentiable, pose-local epithelial rim transport with analytical Jacobian."""

    def __init__(self, A: Material):
        super().__init__()
        x, y, z = A.x.unbind(-1)
        tag = A.part
        front = (z < -77.0) & ((x - 5.0).abs() < 28.0) & ((y - 73.0).abs() < 18.0)
        sel = (front & ((tag == 4) | (tag == 5) | (tag == 8))).nonzero().flatten()

        def register(name, t):
            self.register_buffer(name, t.detach().clone(), persistent=False)

        register("id", sel)
        f = lambda t: _aperture_step(t)[0]
        material = f((26.0 - (x - 5.0).abs()) / 13.0) * f((-z - 78.0) / 10.0) * f((16.0 - (y - 73.0).abs()) / 8.0)
        register("gate", material[sel, None])
        top = A.r.sticky_up.reshape(5, 19)[2]
        bottom = A.r.sticky_lo.reshape(5, 19)[2].flip(0)
        register("samples", torch.stack([top, bottom]))
        register("direction", x.new_tensor([[-1.0, 1.0]]))
        register("ey", x.new_tensor([0.0, 1.0, 0.0]))
        register("I", torch.eye(3, device=x.device, dtype=x.dtype))
        a = x.new_tensor([[0.50, 3.5], [0.48, 3.1], [2.85, 3.95], [3.45, 4.1]])
        self.coeff = nn.Parameter(torch.logit(a[:, None, :].expand(4, 7, 2).clone() / 5.2))

    def transport(self, V: torch.Tensor, P: torch.Tensor):
        rims = V[self.samples]
        rel = rims[1] - rims[0]
        gap = rel[6:13, 1].mean()
        active = _aperture_step((gap - 6.0) / 9.0)[0]
        wide = _aperture_step((gap - 19.0) / 14.0)[0]
        bite = _aperture_step((gap - 15.0) / 7.0)[0]
        roll = _aperture_step((rel[6:13, 2].mean() - 8.0) / 6.0)[0]
        mix = torch.stack([(1.0 - wide) * (1.0 - bite), (1.0 - wide) * bite, wide * (1.0 - roll), wide * roll])
        strength = (mix[:, None, None] * (5.2 * self.coeff.sigmoid())).sum(0)
        X, Y, Z = P.split(1, dim=1)
        nodes = rims[:, ::3]
        inv = 1.0 / (5.1**2)
        delta = nodes[None, :, :, 0] - X[:, :, None]
        w = torch.softmax(-0.5 * inv * delta.square(), dim=2)
        dw = w * inv * (delta - (w * delta).sum(2, keepdim=True))
        bank = torch.cat([nodes[:, :, 1:], strength.T[:, :, None]], -1)
        val = w.transpose(0, 1).bmm(bank).transpose(0, 1)
        dval = dw.transpose(0, 1).bmm(bank).transpose(0, 1)
        ry, rz, a = val.unbind(2)
        dy, dz, da = dval.unbind(2)
        s = self.direction
        center = ry.mean(1, keepdim=True)
        dc = dy.mean(1, keepdim=True)
        local = ry[:, 1:] - ry[:, :1]
        dl = dy[:, 1:] - dy[:, :1]
        open_, do = _aperture_step((local - 3.0) / 10.0)
        k = self.gate * active
        width = 4.0 + 3.0 * wide
        start, ds = _aperture_step(s * (Y - center) / width)
        edge, de = _aperture_step((7.3 - s * (Y - ry)) / 10.2)
        near, dn = _aperture_step((Z - rz + 5.0) / 5.0)
        far, df = _aperture_step((14.0 - Z + rz) / 10.0)
        velo = a * open_ * k
        slope = (da * open_ + a * do * dl / 10.0) * k
        D = near * far
        Dz = dn * far / 5.0 - near * df / 10.0
        G = s * start * edge
        Gx = -ds * dc * edge / width + start * de * dy / 10.2
        Gy = ds * edge / width - start * de / 10.2
        v = velo * G * D
        Jx = (slope * G + velo * Gx) * D - velo * G * Dz * dz
        Jy = velo * Gy * D
        Jz = velo * G * Dz
        disp = v.sum(1)
        grad = torch.stack([Jx.sum(1), Jy.sum(1), Jz.sum(1)], dim=1)
        return disp, grad

    def forward(self, V: torch.Tensor, x: torch.Tensor, cov: torch.Tensor):
        P = x[self.id]
        d, h = self.transport(V, P)
        J = self.I + self.ey[None, :, None] * h[:, None, :]
        C = J @ cov[self.id] @ J.transpose(-1, -2)
        result = x.index_copy(0, self.id, P + d[:, None] * self.ey)
        result_cov = cov.index_copy(0, self.id, C)
        a = self.coeff.sigmoid()
        cost = 0.00055 * d.square().mean() + 0.001 * h.square().mean()
        cost = cost + 0.0015 * (a[:, 1:] - a[:, :-1]).square().mean()
        return result, result_cov, cost


class Dental(Articulate):
    def __init__(self, A: Material, compact: bool = False):
        super().__init__(A, compact)
        self.fmt["dental"] = True
        r = A.r
        dev = r.device
        self.maxilla = T([0.0, -1.13, 0.0], device=dev)
        self.inc0 = T([5.0, 72.0, -89.0], device=dev)
        self.axis = T([1.0, 0.0, 0.0], device=dev)
        self.drift = nn.Sequential(
            nn.Linear(3 * len(self.lip) + 4, 64, device=dev),
            nn.SiLU(),
            nn.Linear(64, 5, device=dev),
        )
        nn.init.zeros_(self.drift[-1].weight)
        nn.init.zeros_(self.drift[-1].bias)
        self.archdelta = nn.Parameter(T([0.0, 0.0, 0.0, 0.0], device=dev))
        soft = (self.ix == 5) | (self.ix == 4) | (self.ix == 8) | (self.ix == 11)
        self.mouth = soft.nonzero().flatten()
        self.mm = A.face[self.mouth]
        self.ref = r.R_c[A.bf[self.mouth]]
        self.mouth_mapper = nn.Sequential(
            nn.Linear(182, 48, device=dev),
            nn.SiLU(),
            nn.Linear(48, 10, device=dev),
        )
        self.soft = nn.Parameter(torch.zeros((11, len(self.mouth) * 5), device=dev))
        self.rigid_tone = nn.Parameter(torch.zeros((len(self.enamel), 9), device=dev))
        self.surf = (self.ix[self.mouth] != 8) & (self.ix[self.mouth] != 11)
        self.flex = torch.where(self.surf, 0.49, 0.85)[:, None]
        self.span = T([[0.85, 0.85, 0.9]], device=dev)
        self.oral_i = (r.sticky_lo.reshape(5, 19)[2, 5:14], r.sticky_up.reshape(5, 19)[2, 5:14])
        self.gum = A.x[self.enamel]
        self.molar_scale = torch.where((A.part[self.enamel] == 10)[:, None], 1.0, 0.7)
        self.tooth_face = torch.searchsorted(A.face, self.enamel)

    def articulate(self, V: torch.Tensor):
        P = V[self.arch]
        c = P.mean(0)
        R = (self.localfit @ (P - c)).T
        inc = R @ (self.inc0 - self.arch_c) + c
        drop = inc - self.inc0
        feat = torch.cat([(V[self.lip] - self.oral_rest).flatten() / 10.0, drop / 15.0, R[2, 1:2] * 3.0])
        fine = self.drift(feat).tanh()
        dx, dy, dz = drop.unbind(0)
        a, b, y, z = torch.tanh(self.archdelta).unbind(0)
        cy = 0.61 + 0.31 * a + (1.16 + 0.08 * b) * F.softplus(dy + 1.49 + 0.54 * y, beta=1.35)
        distance = cy - dy
        yawfix = distance * 0.011 + fine[3] * 0.036
        R = rodrigues(yawfix * self.axis) @ R
        forward = 0.66 * dz + 0.24 * F.softplus(dy, beta=0.7) - 0.78 + 0.86 * z
        off = torch.stack([dx + fine[0] * 1.65, cy + fine[1] * 1.32, forward + fine[2] * 1.8])
        protect = F.softplus(off[1] + 0.10, beta=2.0) - 0.10
        off = torch.stack([off[0], protect, off[2]])
        if hasattr(self, "stop"):
            R = self.stop(R, self.inc0 + off)
        jaw = (self.arch_ref + self.arch_c - self.inc0) @ R.T + self.inc0 + off
        V = V.index_copy(0, self.arch, jaw)
        V = V.index_copy(0, self.upper, self.A.r.V_rest[self.upper] + self.maxilla)
        cost = 0.00095 * fine.square().mean() + 0.00038 * self.archdelta.square().mean()
        return V, cost

    def correct(self, V0: torch.Tensor, e: torch.Tensor):
        V, (dp, dr, ds, do, dc), reg, code = super().correct(V0, e)
        V, penalty = self.articulate(V)
        v = self.mouth_mapper(e[200:382] / self.norm[200:382])
        signal = torch.cat([v[:1] * 0.0 + 1.0, v.tanh()])
        soft = (signal @ self.soft).view(-1, 5).tanh()
        dp = dp.index_add(0, self.mouth, mv(self.ref, soft[:, :3] * self.flex))
        do = do.index_add(0, self.mouth, soft[:, 3] * 5.2)
        dc = dc.index_add(0, self.mouth, 0.20 * soft[:, 4:5].expand(-1, 3))
        tooth = torch.tanh(self.rigid_tone)
        dp = dp.index_add(0, self.tooth_face, tooth[:, :3] * self.span * self.molar_scale)
        ds = ds.index_add(0, self.tooth_face, 0.39 * tooth[:, 3:6])
        do = do.index_add(0, self.tooth_face, tooth[:, 6] * 4.1)
        dc = dc.index_add(0, self.tooth_face, 0.57 * tooth[:, 7:8] + 0.095 * tooth[:, 8:9] * self.warmth)
        cost = 0.00095 * soft.square().mean() + 0.0019 * tooth.square().mean()
        if hasattr(self, "membrane"):
            stretch, flip = self.membrane(V0, V)
            cost = cost + 0.048 * stretch.sum() + 0.032 * flip.sum()
        return V, (dp, dr, ds, do, dc), reg + penalty + cost, torch.cat([code, v])

    def field(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = False, final_skin: bool = True):
        recover = hasattr(self, "recovery") and final_skin
        state, reg, code, V, lo = super().field(e, g, W, w, fade and not recover)
        if hasattr(self, "aperture") and not getattr(self, "defer_aperture", False):
            x, cov, o, c = state
            x, cov, penalty = self.aperture(V, x, cov)
            state = (x, cov, o, c)
            reg = reg + 0.47 * penalty
        if hasattr(self, "cavity"):
            state = self.cavity(V, *state)
        if hasattr(self, "lingual"):
            state = self.lingual(V, *state)
        if hasattr(self, "enamel_finish"):
            state = self.enamel_finish(self, V, *state)
        if hasattr(self, "buccal"):
            state = self.buccal(*state)
        if recover:
            x, cov, o, c = state
            c = self.recovery.apply(x, c)
            if hasattr(self, "cast"):
                pose = self.torso if hasattr(self, "torso") else x.new_zeros(6)
                c = self.cast.apply(V, pose, c)
            if hasattr(self, "relief"):
                c = self.relief.apply(x, W, c)
            if hasattr(self, "skin_support"):
                c = self.skin_support.apply(x, W, c, e)
            if hasattr(self, "mandible"):
                x, cov, o, c = self.mandible.apply((x, cov, o, c), V, W)
            if hasattr(self, "anterior"):
                x, cov, o, c = self.anterior.apply((x, cov, o, c), W)
            if hasattr(self, "throat"):
                x, cov, o, c = self.throat.apply((x, cov, o, c), W)
            if hasattr(self, "sagittal"):
                x, cov, o, c = self.sagittal.apply((x, cov, o, c), V)
            if fade:
                c, o = self.display(x, W, c, o)
            state = (x, cov, o, c)
        if hasattr(self, "joint_effort"):
            state = self.joint_effort(state)
        if hasattr(self, "upper_motion"):
            state, V = self.upper_motion(state, V)
        return state, reg, code, V, lo

    def edge_control(self, init=None):
        self.aperture = Aperture(self.A)
        self.fmt["aperture"] = True
        if init is not None:
            with torch.no_grad():
                u = self.aperture.coeff
                u.copy_(torch.logit((u.sigmoid() * init).clamp(0.005, 0.994)))
        return self

    def dental_groups(self):
        branch = self.parts[3]
        return [
            ([self.archdelta], 0.0035),
            (list(self.drift.parameters()), 0.001),
            ([self.soft], 0.0075),
            (list(self.mouth_mapper.parameters()), 0.0016),
            ([self.rigid_tone], 0.015),
            ([branch.offset], 0.0027),
            ([branch.detail], 0.0022),
            (list(branch.mapper.parameters()), 0.00068),
            ([self.inner], 0.0055),
            (list(self.dentfeat.parameters()), 0.0021),
        ]

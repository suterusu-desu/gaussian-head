"""Head-local volumetric 3D Gaussian material field, footprint integration, pedestal, and hair SH."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as fn
from scipy.spatial import cKDTree

from .base_rig import bind_cage, load_base_state, quat_to_rotmat, rodrigues
from .context import AssetContext, file_sha256
from .raster import dot, ensure_gsplat, mv, project, read_rest, shade, smooth, stage_fade


def bounded(s: torch.Tensor) -> torch.Tensor:
    """C-infinity soft clamp [0.48, 2.05] with exponentially small deviation at rest."""
    return s + fn.softplus(0.48 - s, beta=24.0) - fn.softplus(s - 2.05, beta=16.0)


def polar(r, V: torch.Tensor):
    """Closed-form 2D surface polar decomposition on unit material tangents."""
    E, Tc, _, n = r.triangle_frames(V)
    T0 = r.R_c[:, :, :2]
    L = (E @ r.E_c_inv) @ T0
    u, v = L.unbind(-1)
    a, b, c = dot(u, u), dot(u, v), dot(v, v)
    det = torch.cross(u, v, dim=1).norm(dim=1).clamp_min(1.0e-7)
    tr = (a + c + 2.0 * det).sqrt()
    A, B, C = (a + det) / tr, b / tr, (c + det) / tr
    uh = (C[:, None] * u - B[:, None] * v) / det[:, None]
    uh = fn.normalize(uh, dim=1)
    vh = torch.cross(n, uh, dim=1)
    RC = torch.stack([uh, vh, n], 2)
    U = RC @ r.R_c.transpose(1, 2)
    mid = 0.5 * tr
    gap = (0.25 * (A - C).square() + B.square() + 1.0e-10).sqrt()
    minor = mid - gap
    major = mid + gap
    l, h = bounded(minor), bounded(major)
    factor = (h - l) / (2.0 * gap)
    df = torch.sigmoid(24.0 * (mid - 0.48)) - torch.sigmoid(16.0 * (mid - 2.05))
    factor = torch.where(gap < 0.001, df, factor)
    g = (h + l) * 0.5
    P11 = g + factor * (A - mid)
    P22 = g + factor * (C - mid)
    P12 = factor * B
    s1 = P11[:, None] * uh + P12[:, None] * vh
    s2 = P22[:, None] * vh + P12[:, None] * uh
    J = torch.stack((s1, s2, n), -1) @ r.R_c.transpose(1, 2)
    return J, U, Tc, minor, major


def blend(r, V: torch.Tensor, kernel: torch.Tensor | None):
    J, U, Tc, lo, hi = polar(r, V)
    if kernel is not None:
        packed = torch.cat((J.reshape(-1, 9), U.reshape(-1, 9)), dim=1)
        average = (packed[r.nbr_idx] * kernel[..., None]).sum(1)
        J, rot = average.reshape(-1, 2, 3, 3).unbind(1)
        x = fn.normalize(rot[:, :, 0], dim=1)
        z = fn.normalize(torch.cross(x, rot[:, :, 1], dim=1), dim=1)
        U = torch.stack([x, torch.cross(z, x, dim=1), z], 2)
    return J, U, Tc, lo, hi


def _pedestal_ramp(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def portrait_base(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    x, y, z = X.unbind(1)
    tilt = _pedestal_ramp((-W[2, 1] - 0.03) / 0.48)
    height = 134.0 - tilt * 5.0
    ori = (x - 4.0) * W[1, 0] + (y - height) * W[1, 1] + (z + 29.0) * W[1, 2]
    world = y - height
    axial = torch.lerp(world, ori, tilt)
    chin = _pedestal_ramp((-z - 39.0) / 25.0) * _pedestal_ramp((57.0 - (x - 4.0).abs()) / 17.0)
    plane = axial - chin * 17.0 * (1.0 - tilt)
    return 1.0 - _pedestal_ramp((plane + 23.0) / 40.0)


def portrait(x: torch.Tensor, W: torch.Tensor, bg: torch.Tensor, c: torch.Tensor, o: torch.Tensor, mode: int = 1):
    f = portrait_base(x, W)
    if mode == 1:
        return torch.lerp(bg, c, f[:, None].square()), o
    if mode == 2:
        return c, o * f.pow(6.0)
    if mode == 3:
        return torch.lerp(bg, c, f[:, None]), o * f.pow(2.2)
    raise ValueError(mode)


def _cstep(a: np.ndarray) -> np.ndarray:
    b = np.clip(a, 0.0, 1.0)
    return b * b * (3.0 - 2.0 * b)


class Footprint:
    """Integrate broad cheek supports over the skin underneath their full footprint."""

    def __init__(self, A: "Material", k: int = 24, leverage: bool = False):
        dev = A.x.device

        def t(v):
            return torch.as_tensor(v, dtype=torch.float32, device=dev)

        def index(v):
            return torch.as_tensor(v, dtype=torch.long, device=dev)

        r = A.r
        p = A.part[A.face].detach().cpu().numpy()
        X = A.cf.detach().cpu().numpy()
        scale = A.uv.max(1).values.detach().cpu().numpy()
        x, y, z = X.T
        domain = _cstep((np.abs(x - 4.0) - 30.0) / 14.0) * _cstep((y - 16.0) / 17.0) * _cstep((-z - 3.0) / 15.0) * _cstep((111.0 - y) / 18.0)
        region = domain * _cstep((z + 76.0) / 23.0) * (p == 0)
        width = _cstep((scale - 0.36) / 1.12)
        if leverage:
            arm = A.offset.detach().norm(dim=-1).cpu().numpy()
            width = 1.0 - (1.0 - width) * (1.0 - _cstep((arm - 3.0) / 3.0))
        w = region * (0.35 + 0.65 * width)
        local = np.flatnonzero(w > 0.002)
        G = r.G
        skin = G["skin_exterior"] & ~(G["ears"] | G["upper_lip"] | G["lower_lip"] | G["mouth_sock"])
        near = np.flatnonzero(skin)
        target = X[local]
        dist, ids = cKDTree(r.V_rest_np[near]).query(target, k=k, workers=4)
        nn = near[ids]
        points = r.V_rest_np[nn].astype(np.float64)
        span = np.sqrt((1.60 * scale[local]) ** 2 + 2.65**2) + 0.32 * dist[:, 2]
        a = np.exp(-0.5 * (dist / span[:, None]) ** 2)
        a /= np.maximum(1.0e-14, a.sum(1, keepdims=True))
        mean = (a[:, :, None] * points).sum(1)
        centered = points - mean[:, None, :]
        S = centered.swapaxes(1, 2) @ (a[:, :, None] * centered)
        reg = (0.21 * span) ** 2 + 0.15
        B = (a[:, :, None] * centered) @ np.linalg.inv(S + np.eye(3)[None] * reg[:, None, None])
        h = a + np.einsum("nkd,nd->nk", B, target - mean)
        self.M = t(np.concatenate([h[:, :, None], B], 2).swapaxes(1, 2).copy())
        self.ix = index(local)
        self.X0 = A.cf[self.ix]
        self.verts = index(nn)
        self.rest = r.V_rest
        self.mix = t((w[local] * _cstep((14.0 - dist[:, 0]) / 8.0))[:, None])
        self.I = torch.eye(3, device=dev)
        self.uv = A.uv[self.ix]

    def transport(self, V: torch.Tensor, T_pos: torch.Tensor, J: torch.Tensor, offset: torch.Tensor):
        d = V - self.rest
        mat = self.M @ d[self.verts]
        x = self.X0 + mat[:, 0]
        fit = self.I + mat[:, 1:].transpose(1, 2)
        ia = self.ix
        anchor = x - (fit @ offset[ia, :, None]).squeeze(-1)
        jr = J.index_copy(0, ia, torch.lerp(J[ia], fit, self.mix[:, :, None]))
        tr = T_pos.index_copy(0, ia, torch.lerp(T_pos[ia], anchor, self.mix))
        return tr, jr


def verify_hair_sh(ids, c, H, part, c0, H0) -> None:
    n = len(ids)
    assert ids.dtype == torch.long and ids.shape == (n,) and n > 0
    assert torch.all(ids[1:] > ids[:-1]) and int(ids[0]) >= 0 and int(ids[-1]) < len(part)
    assert torch.all(part[ids] == 1), "static hair restriction"
    assert c.shape == (n, 3) and H.shape == (n, 15, 3)
    assert c.dtype == H.dtype == torch.float32
    luma = c.new_tensor([0.299, 0.587, 0.114])
    for v, source in ((c, c0), (H, H0)):
        assert torch.isfinite(v).all()
        delta = torch.sum((v - source[ids]) * luma, dim=-1)
        assert delta.abs().max() < 2.0e-6, "unintended luminance change"


def install_hair_sh(net, fmt: dict, weights: dict) -> None:
    A = net.A
    if A.ctx.verify_data_hashes and fmt.get("source_hash"):
        actual = file_sha256(A.rest_path)
        if fmt["source_hash"] != actual:
            raise ValueError(f"Rest field SHA-256 mismatch: expected {fmt['source_hash']}, got {actual}")
    ids, c, H = [weights[name] for name in ("sh_ids", "sh_dc", "sh_lobes")]
    verify_hair_sh(ids, c, H, A.part, A.c, A.H)
    assert len(ids) == fmt["count"]
    for k, v in zip(("sh_ids", "sh_dc", "sh_lobes"), (ids, c, H)):
        net.register_buffer(k, v)
    net.fmt["hair_sh"] = fmt
    A.c[ids] = c
    A.H[ids] = H
    A.low_order_H[ids] = H


class Material:
    """Moving 3D volumetric Gaussian field in head-local material coordinates."""

    def __init__(
        self,
        ctx: AssetContext,
        source: str = "dense1",
        prior_delta: bool = True,
        enable_slide: bool = True,
        device: torch.device | str = "cuda",
    ):
        if torch.device(device).type == "cuda":
            ensure_gsplat(ctx.gsplat_cuda_dir)
        self.ctx = ctx
        r, m, D, P = load_base_state(ctx, device=device)
        self.r, self.m, self.P = r, m, P
        self.bg = m.bg
        self.legacy = D
        self.D = bind_cage(r, m, D, ctx.resolve_subject())
        self.prior_delta = prior_delta
        self.slide = enable_slide
        self.eye0 = torch.zeros(2, device=r.device)
        self.e0 = torch.zeros(383, device=r.device)
        self.I = torch.eye(3, device=r.device)
        self.source = source
        self.rest_path: Path = ctx.resolve_rest_field(source)
        field, self.parent, self.eps = read_rest(self.rest_path, device=r.device)
        self.x, self.q, self.s, self.o, self.c, self.H = field
        self.part = m.part_id[self.parent]
        self.R = quat_to_rotmat(self.q)
        self.eye = m.part_id == 6
        self.lidtri = torch.as_tensor(r.G["eyelid_keepabove"][r.F_np].any(1), device=r.device)
        self.b = m.binding[self.parent]
        self.lid = self.lidtri[self.b] & (self.part == 0)
        self.eye_lids = self.lid | (self.part == 2) | (self.part == 3)
        self.fixed = self.part == 1
        self.face = (~self.fixed).nonzero().flatten()
        self.hair = self.fixed.nonzero().flatten()
        idx = self.face
        self.rid = self.parent[idx]
        self.bf = self.b[idx]
        self.cf = self.x[idx]
        self.offset = self.cf - r.T_c[self.bf]
        self.qmat = self.R[idx]
        self.uv = self.s[idx]
        self.cov0 = (self.R * self.s[:, None, :]) @ (self.R * self.s[:, None, :]).transpose(1, 2)
        self.foot = smooth((self.cf[:, 1] + 36.0) / 12.0)[:, None]
        self.T0 = r.R_c[self.bf] * r.k_c[self.bf, None, None]
        self.eye_r = m.eye_right_idx
        self.eye_l = m.eye_left_idx
        if (self.part == 6).sum() != len(self.eye_r) + len(self.eye_l):
            sides = torch.zeros(len(m.part_id), device=r.device, dtype=torch.int8)
            sides[self.eye_r] = 1
            sides[self.eye_l] = 2
            self.eye_r = (sides[self.parent] == 1).nonzero().flatten()
            self.eye_l = (sides[self.parent] == 2).nonzero().flatten()
        self.globe = torch.cat([self.eye_r, self.eye_l])
        assert (self.part == 6).sum() == len(self.globe)
        self.globe_f = torch.searchsorted(idx, self.globe)
        assert torch.equal(idx[self.globe_f], self.globe)
        self.cor = m.cornea_idx
        self.opa = self.o.index_fill(0, self.cor, 0.0)
        self.zeroV = r.forward(self.e0, self.eye0, slide_lids=self.slide)[0]
        self.zeroadj = self.zeroV - r.V_rest
        logits = torch.zeros_like(r.nbr_mask)
        logits[:, 0] = m.jbs_self_logit
        self.kernel = torch.softmax(logits.masked_fill(r.nbr_mask < 0.5, -1.0e9), -1)
        self.low_order_H = self.H.clone()
        self.low_order_H[self.globe, 3:] = 0.0
        self.tags = self.labels()

    def labels(self) -> torch.Tensor:
        p = self.part
        return torch.stack(
            [
                (p == 6) | (p == 7),
                self.lid,
                (p == 2) | (p == 3),
                p == 1,
                (p == 0) & ~self.lid,
                (p == 4) | (p == 5),
                p == 8,
                p == 9,
                p == 10,
                p == 11,
            ],
            dim=1,
        ).float()

    def geometry(self, e: torch.Tensor, g: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        if g.ndim == 2:
            angle = torch.stack([g[:, 1], -g[:, 0], g[:, 0] * 0.0], dim=1) * (torch.pi / 180.0)
            rot = fn.pad(angle, (0, 0, 2, 0))
            V = self.r.forward(e, None, joint_rot=rot, slide_lids=self.slide, openxr_68=w)[0] - self.zeroadj
        else:
            V = self.r.forward(e, g, slide_lids=self.slide, openxr_68=w)[0] - self.zeroadj
        return V

    def deformation(self, e: torch.Tensor, g: torch.Tensor, w=None, override=None):
        V = self.geometry(e, g, w) if override is None else override
        J, U, Tc, lo, hi = blend(self.r, V, self.kernel)
        return V, J, U, Tc, lo, hi

    def inherit(self, e: torch.Tensor):
        if self.prior_delta:
            a, b, c, d, _ = self.D.evaluate(e, len(self.m.binding))
            ix = self.rid
            return mv(self.T0, a[ix]), b[ix], fn.pad(c[ix], (0, 1)), d[ix]
        return None

    def transport(self, rigid, learned=None, extra=None):
        V, J, U, Tc, lo, hi = rigid
        b = self.bf
        prev = self.offset
        R = self.qmat
        s = self.uv
        op = self.opa
        rgb = 0.0
        if learned is not None:
            dp, dtheta, dls, rgb = learned
            prev = prev + dp
            R = R @ rodrigues(dtheta)
            s = s * dls.exp()
        if extra is not None:
            dp, dtheta, dls, dlogit, drgb = extra
            prev = prev + dp
            R = R @ rodrigues(dtheta)
            s = s * dls.exp()
            rgb = rgb + drgb
            op = op.index_copy(0, self.face, (torch.logit(op[self.face].clamp(1.0e-6, 1.0 - 1.0e-6)) + dlogit).sigmoid())
        j = J[b]
        jr = torch.lerp(self.I, j, self.foot[:, :, None])
        T_pos = torch.lerp(self.r.T_c[b], Tc[b], self.foot)
        if hasattr(self, "footprint"):
            T_pos, jr = self.footprint.transport(V, T_pos, jr, self.offset)
        x = T_pos + mv(jr, prev)
        L = (jr @ R) * s[:, None, :]
        cov = L @ L.transpose(1, 2)
        uf = torch.lerp(self.I, U[b], self.foot[:, :, None])
        Q = uf @ R @ self.qmat.transpose(1, 2)
        if getattr(self, "record_surface", False):
            self.deformed_support = L
            self.tangent_frame = Q
        comp = (1.0 - lo).clamp(0.0, 0.75)
        damp = 1.0
        if learned is not None:
            damp = self.D.compression_ao(comp[self.m.binding], len(self.m.binding))[self.rid]
        x = self.x.index_copy(0, self.face, x)
        cov = self.cov0.index_copy(0, self.face, cov)
        if hasattr(self, "throat"):
            rgb = self.throat.transform(x, cov, op, rgb)
        return x, cov, op, Q, rgb, damp

    def radiance(self, state, V: torch.Tensor, W: torch.Tensor, fade: bool = True, eye_dc=0.0):
        x, cov, o, Q, rgb, damp = state
        cam = -(W[:3, :3].T @ W[:3, 3])
        aolist = []
        for side, (name, idx) in enumerate([("right", self.eye_r), ("left", self.eye_l)]):
            xi = x[idx]
            if not getattr(self, "physical_eye", False):
                xi = xi + self.m._corneal_refraction_shift(xi, V, cam, name)
            x = x.index_copy(0, idx, xi)
            aolist.append(self.m._lid_ao_side(xi, V, side))
        d = fn.normalize(x - cam, dim=1)
        local = d.index_copy(0, self.face, fn.normalize(mv(Q.transpose(1, 2), d[self.face]), dim=1))
        c = shade(self.c, self.low_order_H, local)
        material = c.index_copy(0, self.face, ((c[self.face] + rgb) * damp).clamp(0.0, 2.0))
        c = material.index_copy(0, self.globe, (c[self.globe] + eye_dc).clamp(0.0, 1.6) * torch.cat(aolist, 0))
        if hasattr(self, "finish"):
            x, cov, o, c, _ = self.finish(x, cov, o, c, W, self.deformed_support, self.tangent_frame)
        if fade:
            if getattr(self, "presentation", 0):
                c, o = portrait(x, W, self.bg, c, o, self.presentation)
            else:
                c = stage_fade(x, W, self.bg, c)
        return x, cov, o, c

    def field(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, w=None, fade: bool = True, override=None):
        h = self.deformation(e, g, w, override)
        prior = self.inherit(e)
        state = self.transport(h, prior)
        return self.radiance(state, h[0], W, fade=fade)

    def draw(self, e: torch.Tensor, g: torch.Tensor, W: torch.Tensor, K: torch.Tensor, size: int = 720, w=None, fade: bool = True, tag: bool = False, override=None):
        x, cov, o, c = self.field(e, g, W, w, fade, override)
        return project(x, None, None, o, c, W, K, self.bg, size, self.eps, self.tags if tag else None, cov)

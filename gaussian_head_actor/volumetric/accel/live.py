"""Single-frame accelerated inference with exact learned weights, all splats, and SH3.

Center transport (including footprint integration) stays in PyTorch to preserve exact
float rounding for depth ordering; covariance orientation, skin micro-response, and
regional chart unpacking run through in-process NVRTC kernels.
"""

from __future__ import annotations

import torch
from torch.nn.functional import normalize

from ..raster import C0, ensure_gsplat, mv
from .charts import Charts
from .device import Program


class Deploy:
    @torch.no_grad()
    def __init__(self, A):
        self.A = A
        if not A.record_surface or not A.physical_eye or not A.prior_delta:
            raise ValueError("Requires the trained volumetric eye and skin model")
        if hasattr(A, "throat"):
            raise ValueError("Unknown prior")
        self.device = A.x.device
        self.lib = Program(self.device)
        R = torch.float32
        I = torch.int32
        self.orient = self.lib.bind("orient_field", I, I, *([R] * 15))
        self.skin = self.lib.bind("skin", I, I, *([R] * 15))
        self.count = n = len(A.face)
        self.size = N = len(A.x)

        def fixed(x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
            if x.shape != shape or x.dtype != R:
                raise ValueError(f"Expected {shape}, found {x.shape}")
            return x.detach().contiguous()

        def ids(x: torch.Tensor, sz: int, limit: int, unique: bool = True) -> torch.Tensor:
            if (
                x.shape != (sz,)
                or x.dtype != torch.long
                or int(x.min()) < 0
                or int(x.max()) >= limit
                or (unique and len(torch.unique(x)) != sz)
            ):
                raise ValueError("Unexpected material layout")
            return x.int().contiguous()

        self.triangles = h = len(A.r.T_c)
        self.primitive = (
            ids(A.face, n, N),
            ids(A.bf, n, h, False),
            fixed(A.foot, (n, 1)),
            fixed(A.qmat, (n, 3, 3)),
            fixed(A.uv, (n, 3)),
            fixed(torch.logit(A.opa[A.face].clamp(1.0e-6, 1.0 - 1.0e-6)), (n,)),
        )
        a = A.finish
        self.run = a.dim
        m = self.run
        if not torch.equal(a.sel, A.face[a.ix]):
            raise ValueError("Noncorresponding materials")
        diff = a.shading.tanh()
        gray = diff.mean(dim=1, keepdim=True)
        self.material = (
            ids(a.ix, m, n),
            ids(a.sel, m, N),
            fixed(a.x0, (m, 3)),
            fixed(a.s0, (m, 3)),
            fixed(a.m, (m, 1)),
            fixed(a.g, (m, 1)),
            fixed(a.adjust.tanh(), (m, 7)),
            fixed(a.state.tanh(), (m, 4)),
            fixed(a.lobes.tanh(), (m, 5)),
            fixed(0.30 * gray + 0.124 * (diff - gray), (m, 3)),
        )
        self.sh = torch.cat([(A.c / C0)[:, None], A.low_order_H], 1).contiguous()
        self.saved = (A.transport, A.radiance)
        self.debug = False
        _, self._spherical_harmonics = ensure_gsplat(getattr(A, "ctx", None).gsplat_cuda_dir if hasattr(A, "ctx") else None)

    def bind(self) -> None:
        self.A.transport = self.transport
        self.A.radiance = self.radiance
        if hasattr(self, "charts"):
            self.charts.bind()

    def release(self) -> None:
        self.A.transport, self.A.radiance = self.saved
        if hasattr(self, "charts"):
            self.charts.release()

    def transport(self, rigid, learned, extra):
        if torch.is_grad_enabled():
            raise RuntimeError("Playback only")
        A = self.A
        n = self.count
        V, J, U, Tc, lo, hi = rigid
        dp, dtheta, dls, rgb = learned
        dp1, dtheta1, dls1, dlogit, drgb = extra
        if (
            dtheta.shape != dls.shape
            or dtheta1.shape != dls1.shape
            or dtheta.shape != (n, 3)
            or dtheta1.shape != (n, 3)
            or dlogit.shape != (n,)
            or U.shape != (self.triangles, 3, 3)
        ):
            raise ValueError("Unexpected deformation tensor layout")
        prev = A.offset + dp + dp1
        b = A.bf
        jr = torch.lerp(A.I, J[b], A.foot[:, :, None])
        T_pos = torch.lerp(A.r.T_c[b], Tc[b], A.foot)
        if hasattr(A, "footprint"):
            T_pos, jr = A.footprint.transport(V, T_pos, jr, A.offset)
        x = A.x.index_copy(0, A.face, T_pos + mv(jr, prev))
        cov = A.cov0.clone()
        op = A.opa.clone()
        q = torch.empty_like(jr, memory_format=torch.contiguous_format)
        L = torch.empty_like(q)
        self.orient(
            n,
            *self.primitive,
            jr.contiguous(),
            U.contiguous(),
            dtheta.contiguous(),
            dls.contiguous(),
            dtheta1.contiguous(),
            dls1.contiguous(),
            dlogit.contiguous(),
            cov,
            L,
            q,
            op,
        )
        A.deformed_support = L
        A.tangent_frame = q
        comp = (1.0 - lo).clamp(0.0, 0.75)
        if hasattr(self, "charts"):
            damp = self.charts.ambient(lo)
        else:
            damp = A.D.compression_ao(comp[A.m.binding], len(A.m.binding))[A.rid]
        return x, cov, op, q, rgb + drgb, damp

    def radiance(self, state, V, W, fade: bool = False, eye_dc: float = 0.0):
        if torch.is_grad_enabled():
            raise RuntimeError("Playback only")
        if fade:
            raise ValueError("Expected presentation after jaw calibration")
        A = self.A
        x, cov, o, Q, rgb, damp = state
        cam = -(W[:3, :3].T @ W[:3, 3])
        eye = [A.m._lid_ao_side(x[idx], V, j) for j, idx in enumerate([A.eye_r, A.eye_l])]
        d = normalize(x - cam, dim=1)
        d.index_copy_(0, A.face, normalize(mv(Q.transpose(1, 2), d[A.face]), dim=1))
        c = self._spherical_harmonics(3, d, self.sh).clamp_(0.0, 2.0)
        globes = (c[A.globe] + eye_dc).clamp(0.0, 1.6) * torch.cat(eye, 0)
        c.index_copy_(0, A.face, ((c[A.face] + rgb) * damp).clamp(0.0, 2.0))
        c.index_copy_(0, A.globe, globes)
        if self.debug:
            self.intermediate = (x.clone(), cov.clone(), o.clone(), c.clone(), Q, A.deformed_support)
        self.skin(self.run, *self.material, A.deformed_support, Q, cam, x, cov, o, c)
        return x, cov, o, c


def install_live(net, charts: bool = True) -> Deploy:
    if not net.fmt.get("jaw_material", {}).get("anchor"):
        raise ValueError("Requires registered jaw response")
    if hasattr(net.A, "deploy"):
        raise ValueError("Already bound")
    plan = Deploy(net.A)
    if charts:
        plan.charts = Charts(net, plan.lib)
    plan.bind()
    net.A.deploy = plan
    return plan

# SPDX-License-Identifier: MIT
"""Bind a verified actor-specific, fixed upper shell before graph creation."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .common import content_id, identity, ids


def ease(x):
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def aperture(top, bottom, u):
    # One continuous interior lip boundary in each vertical section.
    def height(lip, sign):
        x = lip[:, 0, None]
        return (sign * lip[:, 1, None] - 6.5 * (x - u).square()).amax(0)

    a = height(top, 1.0)
    b = -height(bottom, -1.0)
    width = torch.stack((top[:, 0], bottom[:, 0]))
    left = width.amin(1).amax()
    right = width.amax(1).amin()
    band = ease((u - left) / 0.07) * ease((right - u) / 0.07)
    return a, b, band


def check(stage, d):
    A = stage.A
    axis = A.r
    i = d["index"]
    if (
        i.ndim != 1
        or i.dtype != np.int64
        or not 256 <= len(i) <= len(A.x)
        or i[0] < 0
        or i[-1] >= len(A.x)
        or (np.diff(i) <= 0).any()
    ):
        raise ValueError("Invalid upper crown addresses")
    n = len(i)
    for key, shape, lo, hi in [
        ("delta", (n, 3), -8.0, 8.0),
        ("cov", (n, 3, 3), -1.0, 1.0),
        ("alpha", (n,), 0.0, 1.0),
        ("active", (n,), 1.0, 1.0),
        ("target", (n, 3), 0.0, 1.0),
        ("strength", (n,), 1.0, 1.0),
        ("opening", (3,), 0.1, 1.8),
    ]:
        v = d[key]
        if (
            v.shape != shape
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or v.min() < lo
            or v.max() > hi
        ):
            raise ValueError("Invalid shell " + key)
    cov = d["cov"]
    if (
        not np.allclose(cov, cov.transpose(0, 2, 1), rtol=0.0, atol=1.0e-6)
        or np.linalg.eigvalsh(cov).min() <= 0.0001
    ):
        raise ValueError("Invalid hard shell covariance")
    oral = stage._fitted_oral[0]
    rigid = ids(oral.index[oral.rigid])
    F = np.asarray(axis.F_np, "i")
    v = axis.V_rest_np
    part = ids(A.part)
    protected = ids(stage.net.joint_effort.oral)
    if np.intersect1d(i, np.r_[rigid, protected]).size or not np.all(part[i] == 9):
        raise ValueError("Upper shell overlaps a protected donor")
    faces = F[ids(A.b)[i]]
    for tag in ("teeth", "upper_teeth_and_gums"):
        if (axis.G[tag][faces].sum(1) < 2).any():
            raise ValueError("Non-dental attachment")
    if str(d["signature"]) != identity(ids(A.x), F, v, part, rigid, i):
        raise ValueError("Different actor or dental attachment")
    if d["crown"].dtype != np.int32 or hashlib.sha256(d["crown"].tobytes()).hexdigest() != str(
        d["component"]
    ):
        raise ValueError("Mismatched crown assignment")


class Light(torch.nn.Module):
    def __init__(self, st, d):
        super().__init__()
        check(st, d)

        def put(name, x):
            self.register_buffer(name, x, persistent=False)

        for name in ("index", "delta", "cov", "alpha", "target"):
            put(name, torch.as_tensor(d[name], device=st.device))
        put("x0", st.A.x[self.index].detach())
        r = st.A.r
        G = r.G
        bone = G["upper_teeth_and_gums"] & G["teeth"]
        ref = r.V_rest_np[bone]
        span = np.diff(np.percentile(ref[:, 2], [2.0, 98.0]))[0]
        if not 24.0 < span < 74.0:
            raise ValueError("Invalid scale")
        for key, mask in [("upper", bone), ("upper_lip", G["upper_lip"]), ("lower_lip", G["lower_lip"])]:
            put(key, torch.as_tensor(np.flatnonzero(mask), device=st.device))
        put("ref", torch.as_tensor(ref, dtype=torch.float32, device=st.device))
        put("inv_span", torch.as_tensor(1.0 / span, dtype=torch.float32, device=st.device))
        c = d["crown"]
        if c.shape != (len(d["index"]),) or not np.array_equal(np.unique(c), np.r_[-8:0, 1:9]):
            raise ValueError("Expected a complete crown assignment")
        q = d["light_pose"]
        if (
            q.shape != (len(self.upper_lip) + len(self.lower_lip) + 1, 3)
            or q.dtype != np.float32
            or not np.isfinite(q).all()
        ):
            raise ValueError("Expected lit lip sections")
        ref = torch.as_tensor(q, dtype=self.x0.dtype, device=st.device)
        p = self.x0 + self.delta + ref[-1]
        teeth, bins = np.unique(c, return_inverse=True)
        center = torch.stack([p[np.flatnonzero(c == k)].mean(0) for k in teeth])
        put("bin", torch.as_tensor(bins, dtype=torch.long, device=st.device))
        mu = torch.mean(self.ref, 0)
        put("center", mu)
        top, bottom = (ref[:-1] - mu).split([len(self.upper_lip), len(self.lower_lip)])
        u = torch.linspace(-0.66, 0.66, 43, device=st.device)
        put("u", u)
        x, y, z = ((center - mu) * self.inv_span).unbind(1)
        d0 = (self.ref[:, 2].amin() - mu[2] + ref[-1, 2]) * self.inv_span
        depth = (z - d0 + 0.09).clamp_min(0.08)
        r2 = (x[:, None] - u[None]).square() + depth[:, None].square()
        put("height", y[:, None])
        put("r2", r2)
        put("weight", depth[:, None] / r2)
        ref_flux = self.flux(top * self.inv_span, bottom * self.inv_span)
        if not torch.isfinite(ref_flux).all() or ref_flux.amin() < 0.01:
            raise ValueError("Expected an open reference")
        put("reference", ref_flux)

    def flux(self, top, bottom):
        a, b, band = aperture(top, bottom, self.u)

        # Integral of solid angle through each vertical slice of the aperture.
        def primitive(edge):
            y = edge[None] - self.height
            return y * torch.rsqrt(self.r2 + y.square())

        return ((primitive(b) - primitive(a)).clamp_min(0.0) * self.weight * band).sum(1)

    def exposure(self, V):
        vtop = (V[self.upper_lip] - self.center) * self.inv_span
        vbot = (V[self.lower_lip] - self.center) * self.inv_span
        amount = (self.flux(vtop, vbot) / self.reference).clamp(0.0, 1.0)
        return (0.026 + 0.974 * amount).pow(1.0 / 2.2)

    def forward(self, finish, args, state):
        V = args[1]
        x, cov, o, c = state
        i = self.index
        p = self.x0 + self.delta + (V[self.upper] - self.ref).mean(0)
        gain = self.exposure(V)[self.bin, None]
        return (
            x.index_copy(0, i, p),
            cov.index_copy(0, i, self.cov),
            o.index_copy(0, i, self.alpha.view_as(o[i])),
            c.index_copy(0, i, self.target * gain),
        )


def read(archive, oral_hash, effort_hash):
    expected = {
        "format", "digest", "oral_sha256", "effort_sha256", "index", "delta", "cov",
        "alpha", "active", "target", "strength", "crown", "opening", "evidence",
        "seal", "signature", "component", "light_pose",
    }
    with np.load(Path(archive), allow_pickle=False) as z:
        if len(z.files) != len(expected) or set(z.files) != expected:
            raise ValueError("Invalid or repeated maxillary data")
        data = dict(z)
    if str(data.pop("digest")) != content_id(data):
        raise ValueError("Inconsistent maxillary payload")
    if str(data["format"]) != "maxilla-1":
        raise ValueError("Unsupported maxillary calibration")
    if str(data["oral_sha256"]) != oral_hash or str(data["effort_sha256"]) != effort_hash:
        raise ValueError("Recalibrate the maxilla after changing oral anatomy or jaw controls")
    return data


def install(stage, archive):
    from ..context import file_sha256

    if stage.graph is not None or hasattr(stage, "_native_arch"):
        raise ValueError("Install once before capture")
    if not hasattr(stage, "_fitted_oral") or not hasattr(stage.net, "joint_effort"):
        raise ValueError("Fit the oral field and joint effort before attaching the maxilla")
    data = read(archive, file_sha256(stage.ctx.resolve_calibration("oral_field")),
                file_sha256(stage.ctx.resolve_calibration("joint_effort")))
    module = Light(stage, data).eval()
    handle = stage.net.enamel_finish.register_forward_hook(module)
    stage._native_arch = (module, handle)
    return stage

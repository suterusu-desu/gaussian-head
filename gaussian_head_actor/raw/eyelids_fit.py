"""Fit lid travel in the calibrated subject's bounded GNM response.

Read only the upper-face vertex offsets and latent mappers. The full 3DGS
field, display transport and CUDA rasterizer are unnecessary for this solve.
"""

from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import minimize

from ..volumetric.base_rig import OfficialGNMRig, upper_basis
from ..volumetric.response import Response


def load_geometry(ctx):
    if ctx.checkpoint is None:
        raise ValueError("Need the fitted appearance checkpoint for joint lid calibration")
    ck = torch.load(ctx.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    rig = OfficialGNMRig(ctx, device="cpu")
    rig.B_exp = upper_basis(rig, ctx.resolve_subject())
    # Shape masks, scale, adjacency and landmark sampling are defined once
    # in Response. Construct just that branch with an empty splat table.
    empty = torch.zeros(0, dtype=torch.long)
    A = SimpleNamespace(
        r=rig,
        ctx=ctx,
        cf=torch.empty(0, 3),
        c=torch.empty(0, 3),
        part=empty,
        face=empty,
        eye_lids=empty.bool(),
        globe=empty,
        source=ck["model"]["source"],
    )
    with torch.random.fork_rng(devices=[]):
        net = Response(A, compact=ck["model"]["compact"], extended=bool(ck["model"].get("refined")))
    weights = ck["weights"]
    for i, part in enumerate(net.parts[:3]):
        prefix = f"parts.{i}."
        part.mapper.load_state_dict({k: weights[prefix + "mapper." + k] for k in part.mapper.state_dict()})
        with torch.no_grad():
            part.offset.copy_(weights[prefix + "offset"])
    return net.eval().requires_grad_(False)


def solved(trial):
    # The iteration budget is a normal termination condition for this
    # nonlinear response. Reject divergence and finite-but-invalid steps.
    if (
        not np.isfinite(trial.fun)
        or not np.isfinite(trial.x).all()
        or (not trial.success and trial.status != 1)
    ):
        raise ValueError(f"Unstable eyelid optimization: {trial.message}")
    return torch.tensor(trial.x, dtype=torch.float32)


class Shape:
    def __init__(self, net):
        r = self.r = net.A.r
        self.net = net
        V = self.V = r.V_rest
        self.b = r.B_exp[:200].view(200, -1, 3).contiguous()
        x, y, z = V.T
        head = torch.tensor(r.G["skin_exterior"]) & (z < -45.0)
        self.brow = torch.tensor(r.G["left_brow_region"] | r.G["right_brow_region"]) & head
        self.inner = head & (abs(x - 4.0) < 13.0) & (y > -23.0) & (y < 1.0)
        self.rim = torch.cat([q for pair in r.eye_rim_tensors for q in pair])
        self.lo = torch.cat([pair[1] for pair in r.eye_rim_tensors])
        self.hi = torch.cat([pair[0] for pair in r.eye_rim_tensors])
        self.cheek = head & (y > 14.0) & (y < 31.0) & (abs(x - 4.0) > 18.0) & (abs(x - 4.0) < 50.0)
        self.peri = head & ((abs(x - 4.0) - 30).abs() < 18.0) & (y > -5.0) & (y < 17.0)
        self.lids = torch.tensor(r.G["eyelid_keepabove"] | r.G["eye_sockets"])
        self.face = head & (y > -28.0) & (y < 45.0)
        self.keep = head & (y > 45.0)
        if not all(q.any() for q in (self.brow, self.inner, self.cheek, self.peri, self.lids, self.keep)):
            raise ValueError("Invalid facial masks in the neutral coordinate frame")

    def geometry(self, e):
        net = self.net
        v0 = self.V + (e @ self.b.view(200, -1)).view(-1, 3)
        codes = net.codes(v0, torch.nn.functional.pad(e, (0, 183)))
        dv = torch.zeros_like(v0)
        latent = []
        for m, z in zip(net.parts[:3], codes[:3], strict=True):
            code = m.mapper(z)[0]
            latent.append(code)
            dv = dv.index_add(0, m.vertices, (code @ m.offset).view(-1, 3) * m.wv)
        dv = net.disp_scale * dv.tanh()
        for k in range(2):
            dv = torch.lerp(dv, (dv[net.adj] * net.wt).sum(1), 0.43)
        return v0 + dv - self.V, torch.cat(latent[:2]), latent[2]

    def fit(self, start, goal=1.2, code=0.7, mid=0.16, wrim=10.0, reg=0.045, boost=0.0, upper=0.0):
        raw = self.geometry(start)
        target, latent, _middle = raw
        start = start.clone().detach()
        target = target.clone()
        want = target[self.brow] * 0.06
        want[:, 1] += goal - want[:, 1].mean()
        target[self.hi, 1] += upper
        target[self.cheek, 1] -= boost

        def evaluate(arr):
            with torch.enable_grad():
                e = torch.tensor(arr, dtype=torch.float32, requires_grad=True)
                dv, l0, l1 = self.geometry(e)
                err = dv - target
                total = reg * (e - start).square().mean() + 0.12 * err[self.face].square().mean()
                total += 5.0 * (dv[self.brow] - want).square().mean()
                total += 2.5 * (dv[self.inner] - 0.08 * target[self.inner]).square().mean()
                total += 3.3 * err[self.cheek].square().mean() + 1.6 * err[self.peri].square().mean()
                total += wrim * err[self.rim].square().mean() + 4.0 * err[self.lids].square().mean()
                total += 0.35 * err[self.keep].square().mean()
                total += code * (l0 - latent).square().mean() + mid * l1.square().mean()
                grad = torch.autograd.grad(total, e)[0].numpy().astype("d")
                return float(total.detach()), grad

        result = minimize(
            evaluate,
            start.numpy().astype("d"),
            jac=True,
            bounds=[(-3.46, 3.46)] * 200,
            method="L-BFGS-B",
            options={"maxiter": 76, "ftol": 1.0e-8, "maxcor": 7},
        )
        return solved(result)


def seal(m, sq, base, pressure=1.0, code=18.0, w=0.11):
    goal, eye, mid = m.geometry(base)
    target = goal.clone()
    # Mirror the actor's more tightly compressed side in rest topology.
    # Preserve the side-specific eyelid depth while raising the seam.
    full = m.V
    mirror = torch.tensor(m.r.mirror_np)
    opposite = goal[mirror] * torch.tensor([-1.0, 1.0, 1.0])
    side = (full[:, 0] < 4.0) & (full[:, 2] < -40.0)
    near = (m.lids | m.peri) & side
    target[near, 1] = torch.lerp(goal[near, 1], opposite[near, 1], pressure)
    target[near, 2] = torch.lerp(goal[near, 2], opposite[near, 2], pressure * 0.55)
    target[m.cheek] = m.geometry(sq)[0][m.cheek]
    target[m.brow, 1] = 1.02

    def evaluate(arr):
        with torch.enable_grad():
            e = torch.tensor(arr, dtype=torch.float32, requires_grad=True)
            v, l0, l1 = m.geometry(e)
            err = v - target
            loss = w * (e - base).square().mean() + 0.19 * err[m.face].square().mean()
            loss += 4.0 * err[m.brow].square().mean() + 1.3 * err[m.inner].square().mean()
            loss += 3.5 * err[m.cheek].square().mean() + 1.8 * err[m.peri].square().mean()
            loss += 17.0 * err[m.rim].square().mean() + 3.9 * err[m.lids].square().mean()
            loss += code * (l0 - eye).square().mean() + 2.0 * (l1 - mid).square().mean()
            gradient = torch.autograd.grad(loss, e)[0]
            return float(loss.detach()), gradient.detach().numpy().astype("d")

    opt = minimize(
        evaluate,
        base.numpy().astype("d"),
        jac=True,
        bounds=[(-3.49, 3.49)] * 200,
        method="L-BFGS-B",
        options={"maxiter": 90, "maxcor": 7},
    )
    return solved(opt)


def squint(m, actions):
    sq = torch.as_tensor(actions["squint"][:200], dtype=torch.float32)
    close = torch.as_tensor(actions["squeeze"][:200], dtype=torch.float32)
    lo = m.fit(sq, goal=1.04, code=18.0, mid=1.3, wrim=11.0, reg=0.095, boost=0.5, upper=0.0)
    high = m.fit(close, goal=0.87, code=18.0, mid=1.3, wrim=11.0, reg=0.095, boost=0.45, upper=0.07)
    return lo.numpy(), seal(m, lo, high).numpy()


def opening(m, z, x, weight):
    base, h0, k0 = m.geometry(z)
    wanted, h1, _k1 = m.geometry(x)
    # Goal in local eye space, preserving the actuated brow, nose and temples.
    target = torch.lerp(base, wanted, weight)
    latent = torch.lerp(h0, h1, weight)
    start = torch.lerp(z, x, weight)

    def evaluate(vals):
        with torch.enable_grad():
            p = torch.tensor(vals, dtype=torch.float32, requires_grad=True)
            v, h, k = m.geometry(p)
            diff = v - target
            orig = v - base
            parts = [
                0.11 * (p - start).square().mean(),
                0.19 * (p - z).square().mean(),
                0.31 * orig[m.face].square().mean(),
                6.0 * orig[m.brow].square().mean(),
                1.5 * orig[m.inner].square().mean(),
                2.7 * orig[m.cheek].square().mean(),
                1.6 * diff[m.peri].square().mean(),
                6.8 * diff[m.lids].square().mean(),
                32.0 * diff[m.rim].square().mean(),
                20.0 * (h - latent).square().mean(),
                1.4 * (k - k0).square().mean(),
            ]
            total = sum(parts)
            grad = torch.autograd.grad(total, p)[0]
            return float(total.detach()), grad.numpy().astype("d")

    trial = minimize(
        evaluate,
        start.numpy().astype("d"),
        jac=True,
        bounds=[(-3.48, 3.48)] * 200,
        method="L-BFGS-B",
        options={"maxiter": 54, "maxcor": 6, "ftol": 1.0e-8},
    )
    return solved(trial)

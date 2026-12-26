# SPDX-License-Identifier: MIT
"""Always anchored crown supports, measured irradiance and mucosal coverage.

This material-only calibration redistributes existing low-exposure hard sites in
the skull and mandible frames. Each lining site keeps its original mesh triangle.
The field responds only to the posed rig and learned pigments. All camera angles
and all actions use exactly the same sites, local frames, and material tables.
"""

import numpy as np
import torch
from torch import nn

from .runtime import OralField, query, ramp, signature


class Mucosa(nn.Module):
    def __init__(self, A, payload):
        super().__init__()

        def bind(name, x, dtype=torch.float32):
            self.register_buffer(
                name, torch.as_tensor(x, device=A.x.device, dtype=dtype), persistent=False
            )

        j = payload["index"]
        if (
            j.dtype.kind not in ("i", "u")
            or j.ndim != 1
            or len(j) == 0
            or len(j) != len(np.unique(j))
            or int(j.min()) < 0
            or int(j.max()) >= len(A.x)
        ):
            raise ValueError("Invalid lining sites")
        if not bool(torch.all(A.part[torch.as_tensor(j, device=A.x.device, dtype=torch.long)] == 8)):
            raise ValueError("Lining support requires mouth-sock carriers")
        if any(payload[k].shape != (len(j), 3) for k in ("bary", "color", "face")) or payload[
            "weight"
        ].shape != (len(j),):
            raise ValueError("Malformed wall")
        if any(
            not np.isfinite(payload[k]).all() or np.any(payload[k] < 0.0) or np.any(payload[k] > 1.0)
            for k in ("weight", "color", "bary")
        ):
            raise ValueError("Invalid wall coordinates or albedo")
        if not np.allclose(payload["bary"].sum(1), 1.0, atol=1.0e-6, rtol=0.0):
            raise ValueError("Invalid barycentric weights")
        original = (
            A.r.F[A.b[torch.as_tensor(j, device=A.x.device, dtype=torch.long)]].detach().cpu().numpy()
        )
        if payload["face"].dtype.kind not in ("i", "u") or not np.array_equal(payload["face"], original):
            raise ValueError("Mucosa belongs to a different mesh")
        bind("index", j, torch.long)
        bind("face", payload["face"], torch.long)
        bind("bary", payload["bary"])
        bind("weight", payload["weight"])
        bind("albedo", payload["color"])
        bind("regular", np.eye(3) * 0.14**2)

    def forward(self, finish, args, state):
        _net, V, *_ = args
        i = self.index
        x, C, o, c = state
        T = V[self.face]
        mu = (self.bary[:, :, None] * T).sum(1)
        e = T - T.mean(1, keepdim=True)
        # Push the same material area through its posed triangle differential.
        D = 0.101 * (e.transpose(1, 2) @ e) + self.regular
        v = self.weight
        # The mixture uses one point on this exact triangle. Its previous small
        # support was equally tied to the same face during training.
        m = torch.lerp(x[i], mu, v[:, None])
        S = torch.lerp(C[i], D, v[:, None, None])
        a = o[i] + v * (0.927 - o[i]).clamp_min(0.0)
        pigment = self.albedo + 0.035 * torch.tanh((c[i] - self.albedo) / 0.055)
        pigment = torch.lerp(c[i], pigment.clamp_min(0.003), v[:, None])
        return (
            x.index_copy(0, i, m),
            C.index_copy(0, i, S),
            o.index_copy(0, i, a),
            c.index_copy(0, i, pigment),
        )


class ArchIllumination(nn.Module):
    def __init__(self, oral, package):
        super().__init__()

        def buf(name, value):
            self.register_buffer(name, value, persistent=False)

        c = oral.origin
        gain = package["irradiance"]
        if (
            gain.shape != (2, 5)
            or not np.isfinite(gain).all()
            or gain.min() < 0
            or gain.sum(1).max() > 1.4
        ):
            raise ValueError("Invalid oral illuminance coefficients")
        buf("origin", c)
        buf("coef", c.new_tensor(gain))
        tint = package["tint"]
        if tint.shape != (2, 3, 5) or not np.isfinite(tint).all() or np.abs(tint).max() > 0.12:
            raise ValueError("Invalid chromatic transfer")
        buf("tint", c.new_tensor(tint))
        buf("arch", oral.index[oral.rigid])
        buf("color", oral.albedo)
        buf("lower", oral.moving[:, 0])
        buf("profile", oral.profile)
        buccal = package["wet_index"]
        if (
            buccal.dtype.kind not in ("i", "u")
            or buccal.ndim != 1
            or len(buccal) != len(np.unique(buccal))
            or int(buccal.min()) < 0
            or int(buccal.max()) >= len(oral.index)
        ):
            raise ValueError("Invalid mucosa IDs")
        dose = package["wet_weight"]
        if (
            dose.shape != buccal.shape
            or not np.isfinite(dose).all()
            or np.any(dose < 0.0)
            or np.any(dose > 1.0)
        ):
            raise ValueError("Invalid mucosa evidence")
        ids = torch.as_tensor(buccal, device=c.device, dtype=torch.long)
        if not bool((oral.tags[ids] == 11).all()):
            raise ValueError("Tongue samples only")
        wet = package["wet_rgb"]
        if wet.shape != (len(ids), 3) or not np.isfinite(wet).all() or np.any(wet < 0) or np.any(wet > 1):
            raise ValueError("Invalid wet support")
        buf("wet_index", oral.index[ids])
        buf("wet_rgb", c.new_tensor(wet))
        buf("wet_gain", c.new_tensor(package["wet_weight"]))

    def forward(self, finish, args, state):
        net, V, *_ = args
        x, C, o, c = state
        arch = V[net.arch]
        ctr = arch.mean(0)
        R = net.localfit @ (arch - ctr)
        inc = ((self.origin - net.arch_c) @ R + ctr - self.origin)[1]
        top = V[finish.contact.upper_rim].mean(0)
        lip = V[finish.contact.lower_rim].mean(0)
        gap = lip[1] - top[1]
        h = top[1] - self.origin[1]
        lower = ((lip - ctr) @ R.T + net.arch_c - self.origin)[1]
        basis = torch.stack(
            [
                gap * 0 + 1,
                ramp((gap - 10.5) / 7.5),
                ramp((inc - 0.5) / 5.5),
                ramp((-h - 1.3) / 8.3),
                ramp((lower - 2.3) / 4.2),
            ]
        )
        gains = (self.coef @ basis).clamp(0.47, 1.17)
        gain = torch.where(self.lower, gains[1], gains[0])
        pigment = self.color * gain[:, None]
        transfer = (1.0 + self.tint @ basis).clamp(0.88, 1.12)
        pigment = pigment * torch.where(self.lower[:, None], transfer[1], transfer[0])
        c = c.index_copy(0, self.arch, pigment)
        # A moved tongue support may have fitted bright enamel pigment in the
        # original photometric solve. Check proximity in both arch frames.
        i = self.wet_index
        p = x[i] - self.origin
        _, ys, zs, w = query(self.profile[0], p[:, 0])
        q = (x[i] - ctr) @ R.T + net.arch_c - self.origin
        yb, _, zb, v = query(self.profile[1], q[:, 0])
        upper = ramp((7.0 - (p[:, 1] - ys).abs()) / 3.8) * ramp((25.0 - p[:, 2] + zs) / 8.0) * w
        floor = ramp((8.0 - (q[:, 1] - yb).abs()) / 3.8) * ramp((24.0 - q[:, 2] + zb) / 8.0) * v
        measured = torch.maximum(upper, floor)
        ref = self.wet_rgb
        red, green, _blue = c[i].unbind(1)
        # Retain measured red pigment and limit near-white contamination.
        hue = ramp((0.26 - red + green) / 0.15)
        level = ramp((green - ref[:, 1] - 0.045) / 0.17)
        contamination = measured * self.wet_gain * hue * level
        diff = c[i] - ref
        corrected = ref + 0.055 * torch.tanh(diff / 0.085)
        c = c.index_copy(0, i, torch.lerp(c[i], corrected, contamination[:, None]))
        return x, C, o, c


class Aperture(nn.Module):
    def __init__(self, oral, support):
        super().__init__()

        def buf(name, x):
            self.register_buffer(name, x, persistent=False)

        tags = oral.tags
        natural = tags == 10
        natural[oral.rigid] = False
        buf("lower", oral.index[natural])
        buf("wet", oral.index[tags == 11])
        buf("profile", oral.profile)
        buf("origin", oral.origin)
        if support.shape != (5,) or not np.isfinite(support).all():
            raise ValueError("Malformed calibrated pressure bounds")
        low, high, lo, hi, g = support
        if not (-5.0 <= low < high <= 12.0 and 4.0 <= lo < hi <= 30.0 and 0.05 <= g <= 0.45):
            raise ValueError("Pressure outside the observed domain")
        buf("bounce", oral.origin.new_tensor(support))

    def forward(self, finish, args, state):
        net, V, *_ = args
        x, C, o, c = state
        arch = V[net.arch]
        ctr = arch.mean(0)
        R = net.localfit @ (arch - ctr)

        def rel(i):
            return (x[i] - ctr) @ R.T + net.arch_c - self.origin

        # Dental opening as seen from each wet site. Backlit rays reach the
        # wet surface through the gap between real crowns. Grazing rays are
        # attenuated continuously in the jaw and maxilla frames.
        i = self.wet
        p = x[i] - self.origin
        q = rel(i)
        _, yu, zu, up = query(self.profile[0], p[:, 0])
        yl, _, zl, lo = query(self.profile[1], q[:, 0])
        lower = torch.stack([q[:, 0], yl, zl], 1)
        bottom = (lower + self.origin - net.arch_c) @ R + ctr - self.origin
        du = p[:, 2] - zu
        dl = p[:, 2] - bottom[:, 2]

        def angle(y, d):
            return y * torch.rsqrt(y.square() + d.clamp_min(0.7).square())

        opening = (0.5 * (angle(p[:, 1] - yu, du) + angle(bottom[:, 1] - p[:, 1], dl))).clamp(0.0, 1.0)
        pupil = ramp((du - 1.0) / 3.5) * ramp((dl - 1.0) / 3.5) * up * lo
        # Use observed dark tissue where daylight cannot reach it, and retain
        # the neural residual when the path is open. A smooth upper bound
        # corrects displaced enamel highlights without blackening the blade.
        current = c[i]
        max_g = 0.041 + 0.375 * opening.sqrt()
        # At bite contact the tongue is reached by light scattered from
        # both adjacent arches. Keep its own measured wet ceiling instead
        # of assuming the direct gap is the only source.
        left, right, near, far, ceiling = self.bounce.unbind(0)
        inc = ((self.origin - net.arch_c) @ R + ctr - self.origin)[1]
        gap = V[finish.contact.lower_rim, 1].mean() - V[finish.contact.upper_rim, 1].mean()
        contact = ramp((right - inc) / (right - left)) * ramp((far - gap) / (far - near))
        max_g = torch.lerp(max_g, torch.maximum(max_g, ceiling), contact)
        v = (current[:, 1] - 0.73 * max_g).clamp_min(0.0)
        limit = 0.73 * max_g + 0.27 * max_g * torch.tanh(v / (0.27 * max_g))
        ratio = (limit / current[:, 1].clamp_min(0.01)).clamp(0.0, 1.0)
        scale = (1.0 - ratio) * pupil
        red = 1.0 - scale * 0.84
        rgb = current * torch.stack([red, 1.0 - scale, 1.0 - scale], 1)
        c = c.index_copy(0, i, rgb)
        # The posterior lower arch can carry learned enamel pigment from a
        # more exposed incisor. Its direct component falls with the angular
        # extent of the opening at the tooth, using jaw-local depth.
        i = self.lower
        q = rel(i)
        _, _, base, _ = query(self.profile[1], q[:, 0])
        depth = (q[:, 2] - base).clamp_min(0.0)
        outside = ramp((q[:, 0].abs() - 6.0) / 7.0)
        posterior = ramp((depth - 1.25) / 6.0) * outside
        # Finite wing of the diffuse emitter; no view-dependent gain.
        local = V[finish.contact.lower_rim, 1].mean() - V[finish.contact.upper_rim, 1].mean()
        width = 0.33 * local.clamp(5.0, 24.0)
        exposure = width * torch.rsqrt(width.square() + 2.7 * depth.square())
        bound = 0.072 + 0.46 * exposure
        rgb = c[i]
        v = (rgb[:, 1] - 0.74 * bound).clamp_min(0.0)
        limit = 0.74 * bound + 0.26 * bound * torch.tanh(v / (0.26 * bound))
        scale = (1.0 - (limit / rgb[:, 1].clamp_min(0.01)).clamp(0.0, 1.0)) * posterior
        c = c.index_copy(0, i, rgb * (1.0 - scale[:, None]))
        return x, C, o, c


class MeasuredField(OralField):
    """Use the native OralField invariants, replacing its aperture-switched supports."""

    def __init__(self, net, payload):
        required = {
            "version",
            "mask",
            "cloud",
            "crown",
            "profile",
            "origin",
            "occlusion",
            "irradiance",
            "tint",
            "wet_index",
            "wet_rgb",
            "wet_weight",
            "bounce",
            "lining_index",
            "lining_bary",
            "lining_layout",
            "lining_face",
            "lining_color",
            "lining_weight",
        }
        if set(payload) != required:
            raise ValueError("Unexpected measured oral field data")
        if payload["wet_index"].ndim != 1 or not payload["wet_index"].size:
            raise ValueError("Missing wet tissue measurements")
        use = payload["mask"]
        if use.shape != (len(net.A.x),) or use.dtype != np.bool_:
            raise ValueError("Invalid measured carriers")
        # Reuse the native carrier, origin and covariance safety checks. This
        # archive has no pose corrections, gates or learned residuals.
        n = int(use.sum())
        super().__init__(
            net,
            dict(
                payload,
                delta=np.zeros((n, 10), "f"),
                light=np.zeros((n, 15), "f"),
                gain=np.zeros(n, "f"),
                gate=np.zeros(9, "f"),
            ),
        )
        if not bool(self.moving.any()) or bool(self.moving.all()):
            raise ValueError("Both arches need calibrated supports")
        lining = {k.removeprefix("lining_"): payload[k] for k in payload if k.startswith("lining_")}
        layout = signature(net.A.x.detach().cpu().numpy(), net.A.part.detach().cpu().numpy())
        if str(lining["layout"]) != layout:
            raise ValueError("Lining belongs to a different carrier cloud")
        self.wall = Mucosa(net.A, lining)
        self.sun = ArchIllumination(self, payload)
        self.slot = Aperture(self, payload["bounce"])

    def rigid_transform(self, finish, args, state):
        n, V, *_ = args
        x, C, o, c = state
        arch = V[n.arch]
        ctr = arch.mean(0)
        R = n.localfit @ (arch - ctr)
        u = V[finish.contact.upper_rim].mean(0)
        lip = V[finish.contact.lower_rim].mean(0)
        top = (u - self.origin)[1]
        bottom = ((lip - ctr) @ R.T + n.arch_c - self.origin)[1]
        gap = (lip - u)[1]
        i = self.index
        p = x[i] - self.origin
        q = (x[i] - ctr) @ R.T + n.arch_c - self.origin
        upper, front, z, w = query(self.profile[0], p[:, 0])
        low, root, l, v = query(self.profile[1], q[:, 0])
        y = p[:, 1]
        h = q[:, 1]
        U = w * ramp((y - upper + 1.7) / 1.8) * ramp((front + 1.7 - y) / 1.5)
        L = v * ramp((h - low + 1.5) / 1.6) * ramp((root + 1.5 - h) / 1.6)
        rgb = c[i]
        bright = ramp((rgb[:, 1] - 0.25) / 0.29) * ramp((0.30 - rgb[:, 0] + rgb[:, 1]) / 0.17)
        donor = torch.maximum(self.donor, 0.98 * bright)
        skin = ramp((gap - 3.0) / 6.0)
        ub = ramp((y - top + 0.43) / 2.2) * ramp((p[:, 2] - z + 7.5) / 5.0)
        lb = ramp((bottom - h + 0.32) / 1.8) * ramp((q[:, 2] - l + 7.5) / 5.0)
        us = skin * U * torch.maximum(1.25 * donor, 0.85 * ub).clamp(0.0, 0.985)
        ls = skin * L * torch.maximum(1.25 * donor, 0.85 * lb).clamp(0.0, 0.985)
        hard_u = (
            w
            * ramp((y - front + 2.6) / 1.9)
            * ramp((front + 6.1 - y) / 2.0)
            * ramp((p[:, 2] - z + 5.0) / 3.0)
        )
        hard_l = (
            v
            * ramp((low + 1.7 - h) / 1.2)
            * ramp((h - low + 4.6) / 2.0)
            * ramp((q[:, 2] - l + 4.0) / 3.0)
        )
        t = self.tags
        # Retire the original support at the measured crowns. Attenuate
        # overlapping soft tissue optically, preserving its geometry.
        keep = torch.where(t == 11, 1.0 - skin * L * 0.57 * donor, 1.0)
        keep = torch.where(t == 8, 1.0 - torch.maximum(us, ls), keep)
        keep = torch.where(t == 5, 1.0 - ls, keep)
        keep = torch.where(t == 4, 1.0 - us, keep)
        keep = torch.where(t == 10, (1.0 - 0.96 * L) * (1.0 - 0.90 * hard_l), keep)
        keep = torch.where(t == 9, (1.0 - 0.96 * U) * (1.0 - 0.92 * hard_u), keep)
        z_sup = ramp((p[:, 2] - z - 5.0) / 9.0)
        z_inf = ramp((q[:, 2] - l - 5.0) / 9.0)
        shade = torch.where(t == 9, z_sup, torch.where(t == 10, z_inf, 0.0))
        base = rgb * (1.0 - 0.72 * shade[:, None])
        j = self.rigid
        moving = self.moving
        hard = i[j]
        xyz = torch.where(moving, (self.xyz - n.arch_c) @ R + ctr, self.xyz)
        cov = torch.where(moving[:, :, None], R.T @ self.shape @ R, self.shape)
        amount = (o[i] * keep).index_copy(0, j, self.alpha)
        color = base.index_copy(0, j, self.albedo)
        return (
            x.index_copy(0, hard, xyz),
            C.index_copy(0, hard, cov),
            o.index_copy(0, i, amount),
            c.index_copy(0, i, color),
        )

    def forward(self, finish, args, state):
        rigid = self.rigid_transform(finish, args, state)
        lit = self.sun(finish, args, rigid)
        covered = self.wall(finish, args, lit)
        return self.slot(finish, args, covered)

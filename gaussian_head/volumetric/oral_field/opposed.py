# SPDX-License-Identifier: MIT
"""Camera-independent occlusal response and bounded attachment on the wet rim."""

import numpy as np
import torch
from torch import nn

from .measured import MeasuredField
from .runtime import query, ramp

# Maximum correction, jaw stop and release, wet-lip support, protrusion,
# upper exposure, and a terminal falloff as the lower arch moves back.
PRIOR = (1.89, 2.11, 1.87, 8.0, 4.85, 2.84, 2.1, 0.052, 5.1, 4.85, 0.18, 0.52, 0.85)
LOWER = (1.12, 1.75, 1.56, 6.6, 3.5, 2.65, 1.7, 0.01, 4.5, 4.35, 0.04, 0.08, 0.43)
UPPER = (2.04, 2.31, 2.28, 9.2, 6.4, 2.93, 2.31, 0.10, 6.35, 6.7, 0.47, 0.79, 1.27)


def checked(net, data, hard, lining):
    integers = {"index", "rim", "face", "patch", "patch_face", "side", "count"}
    expected = integers | {"arc", "table", "area", "shade", "anchor", "weight"}
    if set(data) != expected:
        raise ValueError("Unexpected strain payload")
    for key, array in data.items():
        if key in integers:
            if array.dtype.kind not in "iu":
                raise ValueError("Expected integer strain indices")
        elif array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Nonfinite or invalid strain data")
    part = net.A.part.detach().cpu().numpy()
    vertices = net.A.r.V_rest_np
    binding = net.A.b.detach().cpu().numpy()
    faces = net.A.r.F.detach().cpu().numpy()
    tags = np.full(len(faces), -1, int)
    tags[binding] = part
    edge = np.intersect1d(faces[tags == 5], faces[tags == 8])
    rim = data["rim"]
    if rim.size < 3 or not np.array_equal(rim, edge[np.argsort(vertices[edge, 0])]):
        raise ValueError("Wet rim differs from registered topology")
    for name, face, parts in (("index", "face", (5, 8)), ("patch", "patch_face", (8, 10))):
        index = data[name]
        if (
            index.ndim != 1
            or not index.size
            or index.min() < 0
            or index.max() >= len(part)
            or len(np.unique(index)) != len(index)
            or np.isin(index, hard).any()
            or np.isin(index, lining).any()
            or not np.isin(part[index], parts).all()
            or not np.array_equal(data[face], faces[binding[index]])
        ):
            raise ValueError("Invalid strain sites or triangle binding")
    ids, patch = data["index"], data["patch"]
    n, m = len(ids), len(patch)
    interior = ids[part[ids] == 8]
    if (
        not 0 < len(interior) < m
        or not np.array_equal(patch[: len(interior)], interior)
        or np.any(part[patch[len(interior) :]] != 10)
    ):
        raise ValueError("Invalid partition of wall and posterior sites")
    for key, shape, minimum, maximum in (
        ("area", (n,), 1.0e-7, 1.0e4),
        ("arc", (n,), -32.0, 32.0),
        ("shade", (n,), 0.0, 1.0),
        ("side", (n,), 0, 1),
        ("table", (2, 33, 3), 0.0, 1.0),
        ("count", (len(interior),), 1, 512),
        ("weight", (m,), 0.0, 1.0),
        ("anchor", (m, 3), 0.0, 1.0),
    ):
        a = data[key]
        if a.shape != shape or np.any(a < minimum) or np.any(a > maximum):
            raise ValueError("Invalid strain " + key)
    if not np.allclose(data["anchor"].sum(1), 1.0, atol=1.0e-6, rtol=0.0):
        raise ValueError("Invalid strain barycentric coordinates")


class Strain(nn.Module):
    def __init__(self, net, payload, hard, lining):
        super().__init__()
        checked(net, payload, hard, lining)
        device = net.A.x.device
        for key, row in payload.items():
            dtype = torch.long if row.dtype.kind in "iu" else torch.float32
            self.register_buffer(key, torch.as_tensor(row, dtype=dtype, device=device), persistent=False)
        self.register_buffer("I", torch.eye(3, device=device), persistent=False)

    def forward(self, finish, args, state):
        _net, V, *_ = args
        x, C, o, c = state
        edge = V[self.rim]
        length = torch.linalg.vector_norm(edge[1:] - edge[:-1], dim=1).sum()
        width = edge[-1, 0] - edge[0, 0]
        gap = V[finish.contact.lower_rim, 1].mean() - V[finish.contact.upper_rim, 1].mean()
        pressure = ramp((gap - 17.5) / 6.5) * ramp((width - 43.0) / 10.0) * ramp((length - 72.0) / 9.0)

        # A signed material distance is measured in millimetres on the same
        # tissue. Upper teeth, jaw, gaze and camera do not affect its identity.
        T = V[self.face]
        normal = torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], dim=1)
        area = 0.5 * torch.linalg.vector_norm(normal, dim=1)
        stretch = (area / self.area.clamp_min(0.001)).sqrt().clamp(0.82, 1.73)
        distance = (16.0 + 2.0 * self.arc * stretch).clamp(0.0, 31.999)
        u = distance.long()
        a = self.table[self.side, u]
        z = self.table[self.side, u + 1]
        rgb = torch.lerp(a, z, (distance - u)[:, None])
        current = c[self.index]
        sigma = torch.where(self.arc < 0.0, 0.022, 0.051)[:, None]
        albedo = (rgb + sigma * torch.tanh((current - rgb) / sigma)).clamp(0.002, 1.0)
        c = c.index_copy(0, self.index, torch.lerp(current, albedo, (pressure * self.shade)[:, None]))

        # High-strain reattachment is bounded at every site. The original
        # binding, arch transform and rigid measured crown support stay fixed.
        i = self.patch
        m = len(self.count)
        T = V[self.patch_face]
        center = (self.anchor[:, :, None] * T).sum(1)
        n = torch.nn.functional.normalize(
            torch.linalg.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], dim=1), dim=1
        )
        off = x[i] - center
        h = (off * n).sum(1)
        tang = off - h[:, None] * n
        norm2 = tang.square().sum(1)
        retreat = torch.cat([0.1 * torch.tanh(h[:m] / 0.1), 0.21 * torch.tanh(h[m:] / 0.21)])
        along = torch.cat([0.06 * (1 + norm2[:m] / 0.98**2).rsqrt(), (1 + norm2[m:] / 0.32**2).rsqrt()])
        delta = (center + n * retreat[:, None] + tang * along[:, None] - x[i]) * self.weight[:, None]
        direction = delta * (1.0 + delta.square().sum(1, keepdim=True) / 1.9**2).rsqrt()
        x = x.index_copy(0, i, x[i] + pressure * direction)
        nn_ = n[:, :, None] * n[:, None, :]
        S = C[i]
        E = T[:m] - T[:m].mean(1, keepdim=True)
        wall = (E.transpose(1, 2) @ E) * (0.54 / self.count)[:, None, None] + 0.12**2 * self.I
        A = self.I - 0.87 * nn_[:m]
        wall = 0.97 * wall + 0.03 * (A @ S[:m] @ A + 0.145**2 * nn_[:m])
        A = self.I - 0.81 * nn_[m:]
        tooth = A @ S[m:] @ A + 0.105**2 * nn_[m:]
        energy = tooth.diagonal(dim1=1, dim2=2).sum(1)
        tooth = tooth * (0.60 / energy.clamp_min(0.00001)).clamp_max(1.0)[:, None, None]
        cov = torch.cat([wall, tooth])
        activation = self.weight * pressure
        C = C.index_copy(0, i, torch.lerp(S, cov, activation[:, None, None]))
        idx = i[:m]
        o = o.index_copy(0, idx, o[idx] + activation[:m] * (0.87 - o[idx]).clamp_min(0.0))
        return x, C, o, c


class OpposedField(MeasuredField):
    """Version 3. Pressure moves the full lower arch in its own frame."""

    def __init__(self, net, payload):
        strain = {k.removeprefix("strain_"): v for k, v in payload.items() if k.startswith("strain_")}
        measured = {k: v for k, v in payload.items() if not k.startswith("strain_") and k != "opposed"}
        super().__init__(net, measured)
        coef = payload.get("opposed")
        if (
            coef is None
            or coef.shape != (13,)
            or coef.dtype != np.float32
            or not np.isfinite(coef).all()
            or np.any(coef < np.asarray(LOWER, "f"))
            or np.any(coef > np.asarray(UPPER, "f"))
        ):
            raise ValueError("Invalid opposed pressure response")
        self.register_buffer("coef", self.origin.new_tensor(coef), persistent=False)
        self.register_buffer("lining", self.index[self.tags == 8], persistent=False)
        hard = self.index[self.rigid].detach().cpu().numpy()
        self.strain = Strain(net, strain, hard, payload["lining_index"])

    def pressure(self, finish, net, V, center, R):
        inc = (self.origin - net.arch_c) @ R + center - self.origin
        wet = V[finish.contact.lower_rim].mean(0)
        lower = ((wet - center) @ R.T + net.arch_c - self.origin)[1]
        upper = self.origin[1] - V[finish.contact.upper_rim, 1].mean()
        mag, stop, span, end, width, guard, depth, floor, high, size, share, drop, rear = (
            self.coef.unbind()
        )
        priority = ramp((stop - inc[1]) / span)
        safe = ramp((inc[2] + guard) / depth)
        lower_support = floor + (1.0 - floor) * ramp((end - lower) / width)
        release = share + (1.0 - share) * ramp((upper - high) / size)
        reach = 1.0 - drop * ramp((inc[2] + rear) / 1.78)
        return mag * priority * safe * lower_support * release * reach

    def line(self, x, c, shift):
        # A pale patch on the posterior lining can read as a second row
        # at near contact. Recover the local observed pigment by side.
        i = self.lining
        p = x[i] - self.origin
        _, tip, z, occupied = query(self.profile[0], p[:, 0])
        y, d = p[:, 1] - tip, p[:, 2] - z
        lateral = ramp((p[:, 0].abs() - 6.8) / 5.20)
        under = ramp((y + 1.35) / 1.20) * ramp((6.15 - y) / 2.30)
        rear = ramp((d + 3.0) / 2.70) * ramp((10.0 - d) / 4.30)
        weight = lateral * under * rear * occupied
        side = (p[:, 0] > 0.0).long()
        rgb = c[i]
        r, g, b = rgb.unbind(1)
        tint = self.strain.table
        pigment = torch.lerp(tint[side, 13], tint[side, 10], ramp((d + 0.55) / 3.4)[:, None])
        contamination = (
            ramp((g - 0.185) / 0.17) * ramp((0.263 - r + g) / 0.173) * ramp((0.19 - g + b) / 0.13)
        )
        response = pigment + 0.065 * torch.tanh((rgb - pigment) / 0.093)
        contact = ramp((shift - 0.14) / 1.18)
        confidence = weight * (0.80 * contact) * contamination
        return c.index_copy(0, i, torch.lerp(rgb, response, confidence[:, None]))

    def forward(self, finish, args, state):
        net, V, *other = args
        arch = V[net.arch]
        center = arch.mean(0)
        R = net.localfit @ (arch - center)
        shift = self.pressure(finish, net, V, center, R)
        # The original wet rim never follows this additional rigid shift.
        corrected = V.index_copy(0, net.arch, arch - shift * R[1])
        x, C, o, c = super().forward(finish, (net, corrected, *other), state)
        return self.strain(finish, args, (x, C, o, self.line(x, c, shift)))

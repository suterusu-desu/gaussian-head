# SPDX-License-Identifier: MIT
"""Standalone torch deployment of a fitted, actor-specific native oral correction.

Install after VolumetricStage(..., graph=False), before stage.capture().
No training observations, controls table, raster pass, or frame counter are retained.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn


def signature(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update((a.dtype.str + str(a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def ramp(x):
    t = x.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def features(inc, height, depth, lower_y, lower_z, gap, width):
    """Low-order physically continuous direct and cavity-occlusion coordinates."""
    contact = ramp((9.50 - inc) / 7.5)
    drop = ramp((inc - 13.0) / 17.0)
    lift = ramp((-3.5 - height) / 6.0)
    retract = ramp((depth + 7.0) / 5.0)
    reach = ramp((lower_z + 3.0) / 4.5)
    show = ramp((lower_y + 1.0) / 5.0)
    wide = ramp((width - 30.0) / 17.0)
    free = ramp((gap - 12.0) / 13.0)
    return torch.stack(
        [
            contact * 0.0 + 1.0,
            contact,
            drop,
            lift,
            retract,
            reach,
            show,
            wide,
            free,
            lift * reach,
            lift * contact,
            free * wide,
            drop * wide,
            drop * retract,
            show * contact,
        ],
        -1,
    )


def metric_features(m, origin):
    return features(
        m[..., 13] - origin[1],
        m[..., 19] - origin[1],
        m[..., 20] - origin[2],
        m[..., 10] - origin[1],
        m[..., 11] - origin[2],
        m[..., 21],
        m[..., 3],
    )


def query(section, q):
    u = (2.0 * q + 64.0).clamp(0.0, 127.999)
    i = u.long()
    a = (u - i)[:, None]
    return (section[i] * (1.0 - a) + section[i + 1] * a).unbind(1)


def optical_coordinates(inc, top, lip, gap, width):
    lift = ramp((-top - 0.95) / 5.35)
    wide = ramp((width - 31.0) / 9.5)
    low = ramp((lip - 1.0) / 3.4)
    raised = ramp((23.0 - inc) / 13.0)
    open_gap = ramp((gap - 23.0) / 10.0)
    return torch.stack(
        [
            top * 0.0 + 1.0,
            lift - 0.5,
            wide - 0.5,
            lift * wide - 0.3,
            low - 0.5,
            raised - 0.5,
            open_gap - 0.5,
            (1.0 - low) * lift - 0.3,
        ],
        -1,
    )


def junction_color(rim, gain, category, upper, lower, rgb, up, lo, top, lip, a, d, z, l, weight, amount):
    """Return local gingival illumination for the original carriers at an exposed root."""
    y, h = upper[:, 1], lower[:, 1]
    upper_depth = upper[:, 2] - z
    lower_depth = lower[:, 2] - l
    hu = y - a
    hl = h - d
    cu = up * (2.0 - up) * weight * ramp((hu + 4.7) / 2.5) * ramp((2.1 - hu) / 1.75)
    cl = lo * (2.0 - lo) * amount * ramp((4.35 - hl) / 2.4) * ramp((hl + 1.85) / 1.45)
    # The surface over the front of a lip is outside this region. Keep its texture
    # and preserve local energy differences on normal, well-exposed mucosa.
    wet_u = ramp((y - top + 1.9) / 2.4) * ramp((upper_depth + 9.8) / 3.1)
    wet_l = ramp((lip - h + 2.9) / 2.7) * ramp((lower_depth + 8.6) / 3.0)
    exterior_u = ramp((9.5 - upper_depth) / 4.1)
    exterior_l = ramp((8.7 - lower_depth) / 4.1)
    red, green, _blue = rgb.unbind(1)
    highlight = ramp((green - 0.235) / 0.28) * ramp((0.35 - red + green) / 0.19)
    shadow = ramp((0.28 - red) / 0.20)
    atypical = 0.37 + 0.63 * torch.maximum(highlight, shadow)
    lip_u = gain[0] * wet_u * atypical
    lip_l = gain[1] * wet_l * atypical
    raw_u = torch.where(
        category == 4,
        lip_u,
        torch.where(
            category == 9, gain[2] * ramp((1.2 - hu) / 1.45), torch.where(category == 8, gain[3] * wet_u, 0.0)
        ),
    )
    raw_l = torch.where(
        category == 5,
        lip_l,
        torch.where(
            category == 10,
            gain[2] * ramp((hl + 0.92) / 1.10),
            torch.where(category == 8, gain[3] * wet_l, 0.0),
        ),
    )
    alpha_u = cu * exterior_u * raw_u
    alpha_l = cl * exterior_l * raw_l
    # Keep old, under-lit supports from showing as holes at either margin. At a
    # junction these pigments are recorded field values, not an image-space repair.
    top_color = torch.stack(query(rim[0], upper[:, 0]), 1)
    low_color = torch.stack(query(rim[1], lower[:, 0]), 1)
    deep = torch.where(category == 8, 0.76, torch.where((category == 9) | (category == 10), 0.89, 1.0))
    target = torch.where((alpha_u > alpha_l)[:, None], top_color, low_color) * deep[:, None]
    return rgb + torch.maximum(alpha_u, alpha_l)[:, None] * (target - rgb)


def near_contact(inc, top, gap, width):
    return (
        ramp((gap - 5.0) / 7.5)
        * ramp((-top - 1.2) / 5.25)
        * ramp((width - 31.0) / 10.0)
        * ramp((13.5 - inc) / 10.0)
    )


def arch_cover(
    profile,
    config,
    category,
    prior,
    upper,
    lower,
    color,
    inc,
    top,
    lip,
    gap,
    width,
    lower_rigid,
    response=None,
    rim=None,
    tissue=None,
    contact=None,
):
    # These two activations control optical visibility only. Rigid positions never follow
    # the soft tissue. The lower supports still rotate in their own physical jaw frame.
    opening = ramp((inc - 3.8) / 6.0) * ramp((gap - 11.0) / 11.0)
    high = ramp((-top - 0.62) / 5.5)
    wide = ramp((width - 30.0) / 10.0)
    show = opening * high * wide
    show_upper = opening * (0.35 + 0.65 * high) * ramp((width - 27.0) / 9.0)
    show_lower = opening * ramp((width - 27.0) / 7.0) * (0.54 + 0.46 * ramp((4.65 - lip) / 2.0))
    up = show + config[0] * (show_upper - show)
    lo = show + config[1] * (show_lower - show)
    if response is not None:
        basis = optical_coordinates(inc, top, lip, gap, width)
        activation = torch.sigmoid(response @ basis)
        up = up * activation[0]
        lo = lo * activation[1]
    if contact is not None:
        smile = near_contact(inc, top, gap, width)
        up = up + (1.0 - up) * smile * contact[0]
        lo = lo + (1.0 - lo) * smile * contact[1]
    a, b, z, weight = query(profile[0], upper[:, 0])
    c, d, l, amount = query(profile[1], lower[:, 0])
    y = upper[:, 1]
    h = lower[:, 1]
    # A donor is an existing support whose recorded optical energy resembles enamel
    # although the movement belongs to deforming lip, lining, or tongue tissue.
    bright = ramp((color[:, 1] - 0.25) / 0.29) * ramp((0.30 - color[:, 0] + color[:, 1]) / 0.17)
    donor = torch.maximum(prior, 0.98 * bright)
    A = weight * ramp((y - a + 1.7) / 1.8) * ramp((b + 1.7 - y) / 1.5)
    B = amount * ramp((h - c + 1.5) / 1.6) * ramp((d + 1.5 - h) / 1.6)
    # The native exterior lip remains when it covers the aperture. Remove redundant
    # donor opacity only where the fitted surface can account for the recorded light.
    narrow = ramp((y - top + 0.43) / 2.2)
    lower_rim = ramp((lip - h + 0.32) / 1.8)
    front = ramp((upper[:, 2] - z + 7.5) / 5.0)
    surface = ramp((lower[:, 2] - l + 7.5) / 5.0)
    upper_soft = torch.maximum(config[2] * donor, config[3] * narrow * front)
    lower_soft = torch.maximum(config[2] * donor, config[4] * lower_rim * surface)
    U = up * A
    L = lo * B
    us = U * upper_soft.clamp(0.0, 0.985)
    ls = L * lower_soft.clamp(0.0, 0.985)
    hard = torch.where(category == 9, U, torch.where(category == 10, L, 0.0))
    lost = config[5] * hard + torch.where(
        category == 4,
        us,
        torch.where(
            category == 5,
            ls,
            torch.where(
                category == 8, torch.maximum(us, ls), torch.where(category == 11, L * 0.57 * donor, 0.0)
            ),
        ),
    )
    if contact is not None:
        # Multiple old crowns can sit behind a single fitted front. Residual optical
        # depth there would show as a second incisal boundary, especially on yaw.
        # Remove that old depth only inside the fitted arch's measured lateral span.
        upper_back = (
            weight
            * ramp((y - b + 2.6) / 1.9)
            * ramp((b + 6.1 - y) / 2.0)
            * ramp((upper[:, 2] - z + 5.0) / 3.0)
        )
        lower_back = (
            amount
            * ramp((c + 1.7 - h) / 1.2)
            * ramp((h - c + 4.6) / 2.0)
            * ramp((lower[:, 2] - l + 4.0) / 3.0)
        )
        take_u = contact[2] * ramp((up - 0.05) / 0.43) * upper_back
        take_l = contact[3] * ramp((lo - 0.12) / 0.51) * lower_back
        reduction = torch.where(category == 9, take_u, torch.where(category == 10, take_l, 0.0))
        lost = lost + (1.0 - lost) * reduction
    # Posterior parts of the native field receive little direct light behind raised
    # lips. Occlusal depth is measured against this actor's recovered arch.
    deepU = ramp((upper[:, 2] - z - 5.0) / 9.0)
    deepL = ramp((lower[:, 2] - l - 5.0) / 9.0)
    shade = torch.where(category == 9, up * deepU, torch.where(category == 10, lo * deepL, 0.0))
    dim = 1.0 - config[6] * shade
    alpha = torch.where(lower_rigid, lo, up)
    light = torch.where(lower_rigid, 1.0 - config[8] * (1.0 - high), 1.0 - config[7] * (1.0 - high))
    shaded = color * dim[:, None]
    if rim is not None:
        shaded = junction_color(
            rim, tissue, category, upper, lower, shaded, up, lo, top, lip, a, d, z, l, weight, amount
        )
    return alpha, light, 1.0 - lost, shaded


class OralField(nn.Module):
    def __init__(self, net, payload):
        super().__init__()
        field = net.A
        use = payload["mask"]
        if use.dtype != np.bool_ or use.shape != (len(field.x),) or not np.any(use):
            raise ValueError("Invalid calibrated carrier mask")
        index = np.flatnonzero(use)
        tag = field.part[index].detach().cpu().numpy().astype("i")
        xyz = field.x[index].detach().cpu().numpy().astype("f")
        if not np.isin(tag, (4, 5, 8, 9, 10, 11)).all():
            raise ValueError("Unexpected non-oral carrier")
        if signature(xyz, tag) != str(payload["cloud"]):
            raise ValueError("Resampled carrier layout requires a new oral fit")
        size = len(index)
        D = payload["delta"]
        coefficients = payload["light"]
        gain = payload["gain"]
        if D.shape != (size, 10) or coefficients.shape != (size, 15) or gain.shape != (size,):
            raise ValueError("Inconsistent coefficient shapes")
        if not all(np.isfinite(x).all() for x in (D, coefficients, gain)):
            raise ValueError("Nonfinite oral coefficients")
        if (
            np.max(np.abs(D[:, :3])) > 6.0
            or np.max(np.abs(D[:, 3:5])) > 8.0
            or np.max(np.abs(D[:, 5:])) > 1.0
            or np.max(np.abs(gain)) > 1.0
        ):
            raise ValueError("Unsafe field magnitude")
        if np.any(D[~np.isin(tag, (9, 10)), :4]):
            raise ValueError("Soft tissue geometry must be preserved")

        def buf(name, x, dtype=None):
            self.register_buffer(
                name,
                torch.as_tensor(x, dtype=dtype or field.x.dtype, device=field.x.device),
                persistent=False,
            )

        origin = net.inc0.detach().cpu().numpy()
        if "origin" in payload:
            from .reference import estimate

            centre = payload["origin"]
            if (
                centre.shape != (3,)
                or not np.isfinite(centre).all()
                or np.max(abs(centre - origin)) > 20.0
                or np.max(abs(centre - estimate(net))) > 0.015
            ):
                raise ValueError("Dental reference does not match the actor")
            origin = centre
        buf("origin", origin)
        buf("index", index, torch.long)
        buf("lower", (tag == 10)[:, None], torch.bool)
        buf("soft", ~np.isin(tag, (9, 10)), torch.bool)
        buf("position", D[:, :3])
        buf("area", np.exp(D[:, 3])[:, None, None])
        buf("density", D[:, 4])
        buf("base", D[:, 5:8])
        buf("response", D[:, 8:])
        buf("light", coefficients)
        buf("gain", gain)
        if "occlusion" in payload:
            prior = payload["occlusion"]
            if (
                "crown" not in payload
                or "gate" not in payload
                or prior.shape != (size,)
                or not np.isfinite(prior).all()
                or np.min(prior) < 0.0
                or np.max(prior) > 1.0
            ):
                raise ValueError("Invalid source optical density")
            buf("donor", prior)
            buf("tags", tag, torch.long)
        if "crown" in payload:
            if "gate" not in payload or "occlusion" not in payload:
                raise ValueError("Measured crowns require a physical visibility profile")
            crown = payload["crown"]
            if (
                crown.shape != (size, 16)
                or not np.isfinite(crown).all()
                or np.any(crown[:, 12] < 0.0)
                or np.any(crown[:, 12] > 1.0)
                or np.any(crown[:, 13:] < 0.0)
                or np.any(crown[:, 13:] > 1.5)
            ):
                raise ValueError("Invalid measured crowns")
            selected = np.flatnonzero(crown[:, 12] > 0.0)
            if not len(selected) or not np.isin(tag[selected], (9, 10)).all():
                raise ValueError("Only hard surfaces may be remeshed")
            active = crown[selected]
            covariance = active[:, 3:12].reshape(-1, 3, 3)
            rx, ry, rz = (active[:, :3] - origin).T
            outside = (np.abs(rx) > 27.0) | (np.abs(ry) > 14.0) | (rz < -9.0) | (rz > 27.0)
            if outside.any() or np.any(D[selected]) or np.any(coefficients[selected]):
                raise ValueError("Invalid redistributed crown support")
            if (
                np.max(abs(covariance - covariance.transpose(0, 2, 1))) > 0.0001
                or np.linalg.eigvalsh(covariance).min() <= 0.0
                or np.max(abs(covariance)) > 2.0
            ):
                raise ValueError("Invalid crown displacement or covariance")
            buf("rigid", selected, torch.long)
            buf("moving", (tag[selected] == 10)[:, None], torch.bool)
            buf("xyz", active[:, :3])
            buf("shape", covariance)
            buf("alpha", active[:, 12])
            buf("albedo", active[:, 13:])
        if "gate" in payload:
            profile = payload["profile"]
            config = payload["gate"]
            if (
                "occlusion" not in payload
                or profile.shape != (2, 129, 4)
                or config.shape != (9,)
                or not np.isfinite(profile).all()
                or not np.isfinite(config).all()
                or np.max(abs(profile)) > 36.0
                or np.min(profile[:, :, 3]) < 0.0
                or np.max(profile[:, :, 3]) > 1.0
                or np.min(config) < 0.0
                or np.any(config > np.array([1.0, 1.0, 2.0, 1.0, 1.0, 0.99, 1.0, 0.4, 0.4]))
            ):
                raise ValueError("Invalid arch opacity profile")
            buf("profile", profile)
            buf("gate", config)
            if "contact" in payload:
                coexist = payload["contact"]
                if (
                    coexist.shape != (4,)
                    or not np.isfinite(coexist).all()
                    or np.min(coexist) < 0.0
                    or np.max(coexist) > 1.0
                ):
                    raise ValueError("Invalid optical replacement profile")
                buf("coexist", coexist)
            if "rim" in payload:
                rim = payload["rim"]
                gain = payload["tissue"]
                if (
                    rim.shape != (2, 129, 3)
                    or not np.isfinite(rim).all()
                    or np.min(rim) < 0.0
                    or np.max(rim) > 1.0
                    or gain.shape != (4,)
                    or not np.isfinite(gain).all()
                    or np.min(gain) < 0.0
                    or np.max(gain) > 1.0
                ):
                    raise ValueError("Invalid adjacent tissue profile")
                buf("rim", rim)
                buf("tissue", gain)
            if "coverage" in payload:
                coverage = payload["coverage"]
                if (
                    coverage.shape != (2, 8)
                    or not np.isfinite(coverage).all()
                    or np.max(abs(coverage)) > 20.0
                ):
                    raise ValueError("Invalid visibility response")
                buf("coverage", coverage)

    def forward(self, finish, args, state):
        n, V, *_ = args
        x, cov, opacity, c = state
        arch = V[n.arch]
        centre = arch.mean(0)
        R = n.localfit @ (arch - centre)
        inc = ((self.origin - n.arch_c) @ R + centre)[1] - self.origin[1]
        top = V[finish.contact.upper_rim].mean(0)
        bottom = V[finish.contact.lower_rim].mean(0)
        gap = bottom[1] - top[1]
        local = (bottom - centre) @ R.T + n.arch_c - self.origin
        high = V[n.A.r.sticky_up.reshape(5, 19)[2]]
        low = V[n.A.r.sticky_lo.reshape(5, 19)[2]].flip(0)
        width = 0.5 * (high[-1, 0] - high[0, 0] + low[-1, 0] - low[0, 0]).abs()
        signal = features(
            inc, top[1] - self.origin[1], top[2] - self.origin[2], local[1], local[2], gap, width
        )
        active = ramp((gap - 5.0) / 7.0)
        soft = torch.where(self.soft, active, 1.0)
        i = self.index
        pos, ellipsoid, amount, native = x[i], cov[i], opacity[i], c[i]
        if hasattr(self, "profile"):
            lower = (pos - centre) @ R.T + n.arch_c - self.origin
            available, shade, multiplier, native = arch_cover(
                self.profile,
                self.gate,
                self.tags,
                self.donor,
                pos - self.origin,
                lower,
                native,
                inc,
                top[1] - self.origin[1],
                local[1],
                gap,
                width,
                self.moving[:, 0],
                getattr(self, "coverage", None),
                getattr(self, "rim", None),
                getattr(self, "tissue", None),
                getattr(self, "coexist", None),
            )
            multiplier = multiplier.index_fill(0, self.rigid, 1.0)
        if hasattr(self, "rigid"):
            local = (self.xyz - n.arch_c) @ R + centre
            motion = R.T @ self.shape @ R
            pos = pos.index_copy(0, self.rigid, torch.where(self.moving, local, self.xyz))
            ellipsoid = ellipsoid.index_copy(
                0, self.rigid, torch.where(self.moving[:, :, None], motion, self.shape)
            )
            alpha = self.alpha * available if hasattr(self, "donor") else self.alpha
            amount = amount.index_copy(0, self.rigid, alpha)
            color = self.albedo * shade[:, None] if hasattr(self, "profile") else self.albedo
            native = native.index_copy(0, self.rigid, color)
        pos = pos + torch.where(self.lower, self.position @ R, self.position)
        beta = torch.exp(self.density * soft)
        a = amount * beta / (1.0 + (beta - 1.0) * amount)
        if hasattr(self, "donor"):
            a = a * multiplier
        physical = torch.stack([ramp((9.5 - inc) / 7.5), ramp((gap - 22.0) / 8.0)])
        tint = self.base + (self.response @ physical)[:, None]
        intensity = 0.21 * active * self.gain * torch.tanh((self.light @ signal) / 0.21)
        rgb = (native + tint * soft[:, None] + intensity[:, None]).clamp(0.0, 2.0)
        return (
            x.index_copy(0, i, pos),
            cov.index_copy(0, i, ellipsoid * self.area),
            opacity.index_copy(0, i, a),
            c.index_copy(0, i, rgb),
        )


def install(stage, bundle, *, jaw=True, material=True):
    """Apply once to an uncaptured stage. Use jaw=False for existing registered-expression tracks."""
    if getattr(stage, "graph", None) is not None or hasattr(stage, "_fitted_oral"):
        raise RuntimeError("Install once on an uncaptured VolumetricStage")
    with np.load(Path(bundle), allow_pickle=False) as z:
        version = z["version"]
        if version.shape != () or version.dtype.kind not in "iu" or int(version) not in (1, 2, 3):
            raise ValueError("Unsupported oral package")
        params = stage.control.d
        changes = {}
        if jaw and int(version) == 1:
            keys = ["jaw_surface"] + (["jaw_companion"] if "jaw_companion" in z else [])
            if any(k not in params or k not in z for k in keys):
                raise ValueError("Missing calibrated jaw controls")
            if signature(*[params[k] for k in keys]) != str(z["controls"]):
                raise ValueError("Control model changed since calibration")
            for k in keys:
                correction = z[k]
                if (
                    correction.shape != params[k].shape
                    or not np.isfinite(correction).all()
                    or np.max(abs(correction)) > 15.0
                ):
                    raise ValueError("Invalid jaw correction")
                changes[k] = params[k] + correction
        if int(version) >= 2:
            from .measured import MeasuredField

            if not material:
                raise ValueError("Measured oral packages contain no jaw correction")
            if int(version) == 3:
                from .opposed import OpposedField

                module = OpposedField(stage.net, dict(z)).eval()
            else:
                module = MeasuredField(stage.net, dict(z)).eval()
        else:
            module = OralField(stage.net, z).eval() if material else None
    handle = stage.net.enamel_finish.register_forward_hook(module) if material else None
    params.update(changes)
    stage._fitted_oral = (module, handle)
    return stage


def configure(stage):
    """Install the actor's explicit calibration once, before live acceleration and capture."""
    if "oral_field" not in stage.ctx.calibration:
        if "oral_fold" in stage.ctx.calibration:
            raise ValueError("The upper fold requires an opposed oral field")
        return stage
    path = stage.ctx.resolve_calibration("oral_field")
    if "oral_fold" in stage.ctx.calibration:
        from .fold import bind, load

        fold = load(stage.A.r, stage.ctx.resolve_calibration("oral_fold"), path)
        install(stage, path)
        bind(stage.A, fold)
        return stage
    return install(stage, path)

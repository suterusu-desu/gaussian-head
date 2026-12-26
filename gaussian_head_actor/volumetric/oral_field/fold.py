# SPDX-License-Identifier: MIT
"""Optional upper mucosal fold guard for the opposed oral field.

The deployed archive contains one direction in the subject's lower expression
basis. Every response uses current GNM geometry, before surface transport.
The aperture, stretch and lift limits scale with this mouth and its incisors.
"""

import numpy as np
import torch

from .runtime import ramp, signature
from .sources import digest, smooth


def roll(y):
    """Return the wet height, vertical roll and remaining inner fold depth."""
    center = y[..., 6:13].mean(-1)
    side = (y[..., 3:6] + y[..., 13:16]).mean(-1) * 0.5
    middle = center[..., 2] - center[..., 0]
    shoulder = side[..., 2] - side[..., 0]
    fold = center[..., 4] - center[..., 3]
    return center[..., 2], middle, fold - (middle - shoulder)


def response(upper_y, lower_y, tip, crown, slack, neutral, movement):
    wet, middle, reserve = roll(upper_y)
    gap = lower_y.mean(-1) - wet
    # Closing, rounding and contact use the existing driver. Guard only an
    # exposed upper arch with both a stretched front and a compressed return.
    open_lip = ramp((gap - crown - 2.0 * slack) / (0.25 * crown))
    exposed = ramp((tip - wet) / (0.125 * crown) - 1.0)
    tension = ramp((middle / neutral - 0.75) / 0.15)
    pressure = ramp((slack - reserve) / slack)
    # Release toward half the closed-lip roll. Limit travel even on an
    # extreme drive, before applying the same deformation to all sites.
    lift = torch.minimum(((middle - 0.5 * neutral) / movement).clamp_min(0.0), 1.35 * neutral)
    # Stretch and compression measure the same fold. Their harmonic mean
    # preserves a partial release while still requiring both signs of strain.
    strain = (2.0 * tension * pressure) / (tension + pressure).clamp_min(1.0e-8)
    return lift * open_lip * exposed * strain


def rig_signature(rig):
    return signature(rig.V_rest_np, rig.F_np, rig.B_exp_np[200:350])


def dimensions(rig, profile):
    upper = rig.sticky_up.detach().cpu().numpy().reshape(5, 19)
    lower = rig.sticky_lo.detach().cpu().numpy().reshape(5, 19)[2, 6:13]
    rest = rig.V_rest_np[upper]
    width = float(np.linalg.norm(rest[2, 0] - rest[2, -1]))
    neutral = float(roll(rest[..., 1])[1])
    slack = 0.5 * float((rest[4, 6:13, 1] - rest[3, 6:13, 1]).mean())
    # The measured profile's horizontal samples are at half-millimetre intervals.
    if profile.shape != (2, 129, 4) or not np.isfinite(profile).all():
        raise ValueError("Invalid fold calibration profile")
    front = profile[0, np.abs(np.arange(-64, 65) * 0.5) < 0.15 * width]
    reliable = front[front[:, 3] > 0.8]
    if len(reliable) < max(3, 0.75 * len(front)):
        raise ValueError("Insufficient central incisor coverage")
    crown = float(np.median(reliable[:, 1] - reliable[:, 0]))
    if not (
        0.05 * width < neutral < 0.25 * width
        and 0.02 * neutral < slack < 0.4 * neutral
        and 0.12 * width < crown < 0.5 * width
    ):
        raise ValueError("Insufficient exposed crown or neutral upper fold")
    return upper, lower, width, neutral, slack, crown


def deformation(rig, origin, width, mode):
    """Rebuild a compact upper-lip displacement from the existing subject basis."""
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid fold calibration origin")
    if mode.shape != (150,) or mode.dtype != np.float32 or not np.isclose(np.linalg.norm(mode), 1.0):
        raise ValueError("Expected a unit lower-expression mode")
    x, y, z = ((rig.V_rest_np - origin) / width).T
    # Fade over a mouth-width-relative support band. Keep both rigid arches,
    # the tongue and the opposing lip fixed even if the jaws touch.
    weight = (
        smooth((1.15 - np.abs(x)) / 0.42)
        * smooth((y + 0.88) / 0.42)
        * smooth((0.28 - y) / 0.21)
        * smooth((0.49 - z) / 0.42)
    )
    for part in ("teeth", "lower_teeth_and_gums", "upper_teeth_and_gums", "tongue", "lower_lip"):
        weight[rig.G[part]] = 0.0
    weight[rig.sticky_lo.detach().cpu().numpy()] = 0.0
    ids = np.flatnonzero(weight > 0.0)
    field = np.zeros_like(rig.V_rest_np)
    field[ids] = np.einsum("p,pij->ij", mode, rig.B_exp_np[200:350, ids]) * weight[ids, None]
    upper = rig.sticky_up.detach().cpu().numpy().reshape(5, 19)
    unit = -field[upper[2, 6:13], 1].mean()
    if not np.isfinite(unit) or abs(unit) < 1.0e-5:
        raise ValueError("Degenerate upper fold direction")
    field /= unit
    movement = -float(roll(field[upper, 1])[1])
    if not 0.25 < movement < 0.95 or np.linalg.norm(field, axis=1).max() > 1.5:
        raise ValueError("Unstable upper fold direction")
    return ids, field[ids], movement


class Fold:
    def __init__(self, rig, profile, origin, mode):
        top, bottom, width, neutral, slack, crown = dimensions(rig, profile)
        ids, delta, movement = deformation(rig, origin, width, mode)
        dev = rig.V_rest.device
        self.upper = torch.as_tensor(top, device=dev)
        self.lower = torch.as_tensor(bottom, device=dev)
        self.index = torch.as_tensor(ids, device=dev)
        self.delta = torch.as_tensor(delta, device=dev)
        self.limits = rig.V_rest.new_tensor([origin[1], crown, slack, neutral, movement])

    def lift(self, vertices):
        return response(vertices[..., self.upper, 1], vertices[..., self.lower, 1], *self.limits.unbind())

    def apply(self, vertices):
        return vertices.index_add(0, self.index, self.delta * self.lift(vertices))


def load(rig, archive, oral):
    with np.load(archive, allow_pickle=False) as z:
        if (
            set(z.files) != {"version", "rig", "oral", "mode"}
            or z["version"].shape != ()
            or z["version"].dtype.kind not in "ui"
            or int(z["version"]) != 1
            or z["rig"].shape != ()
            or str(z["rig"]) != rig_signature(rig)
            or z["oral"].shape != ()
            or str(z["oral"]) != digest(oral)
        ):
            raise ValueError("Upper fold calibration does not match the rig and oral archive")
        mode = z["mode"]
    with np.load(oral, allow_pickle=False) as data:
        if (
            data["version"].shape != ()
            or data["version"].dtype.kind not in "iu"
            or int(data["version"]) != 3
        ):
            raise ValueError("The upper fold requires an opposed oral field")
        return Fold(rig, data["profile"], data["origin"], mode)


def bind(material, fold):
    # Both CPU charts and accelerated inference invoke this geometry function.
    # The caller's expression, camera, gaze and torso inputs remain unchanged.
    original = material.geometry

    def geometry(e, g, w=None):
        return fold.apply(original(e, g, w))

    material.geometry = geometry

# SPDX-License-Identifier: MIT
"""Optional actor-calibrated transport of upper skin, brow fibres and lid margins.

Keep the requested GNM pose as the first 383 controls in a portable packet.
The carrier supplies the other controls (including blink and ocular motion).
The measured motion replaces the shared brow/widening contribution once.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch


def identity(ctx):
    roles = ctx.actor_hashes()
    roles.pop("calibration/upper_motion", None)
    return hashlib.sha256(json.dumps(roles, sort_keys=True).encode("utf8")).hexdigest()


def validate(data, expected):
    shapes = {
        "motion": ((2, 135, 161, 3), 10.0),
        "irradiance": ((2, 190, 301), 0.48),
        "eyes": ((2, 3), 130.0),
        "lids": ((2, 2, 2), 3.0),
    }
    if set(data) != {"version", "source", "subject", *shapes}:
        raise ValueError("Incomplete upper-face response or unknown archive fields")
    version = np.asarray(data["version"])
    if version.shape or version.dtype.kind not in "iu" or version.item() not in (1, 2):
        raise ValueError("Unsupported upper-face calibration")
    if version.item() == 2:
        shapes["irradiance"] = ((2, 251, 301), 0.82)
    for key in ("source", "subject"):
        digest = str(data[key])
        if len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise ValueError("Invalid upper-face signature")
    if str(data["subject"]) != expected:
        raise ValueError("Wrong actor, controller or calibration for upper-face response")
    for name, (shape, bound) in shapes.items():
        a = data[name]
        if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all() or np.max(abs(a)) > bound:
            raise ValueError(f"Invalid upper-face array {name}")
    eye = data["eyes"]
    if (
        not 48.0 < eye[0, 0] - eye[1, 0] < 78.0
        or abs(eye[0, 1:] - eye[1, 1:]).max() > 6.0
        or np.max(abs(eye.mean(0) - [4.0, 4.0, -75.0])) > 18.0
    ):
        raise ValueError("Invalid eye frame")
    motion = data["motion"]
    if (
        np.linalg.norm(motion, axis=-1).max() > 13.0
        or abs(motion[..., 2]).max() > 3.51
        or max(np.max(abs(np.diff(motion, axis=i))) for i in (1, 2)) > 2.5
    ):
        raise ValueError("Invalid local skin differential")


def _split_squint(value, press):
    # The press observation already contains some compression. Leave the
    # remaining range available for an explicit squint, including full closure.
    coupled = 0.45 * press
    return np.maximum(0.0, value - coupled) / (1.0 - coupled)


def semantic(q):
    def pair(key):
        return np.clip(
            np.array([q.get(key + s, q.get(key, 0.0)) for s in ("_l", "_r")], dtype="f"),
            -1.0 if key == "brow" else 0.0,
            1.0,
        )

    h, wide, blink, squint = map(pair, ("brow", "wide", "blink", "squint"))
    carrier = dict(q)
    for name in ("brow", "wide", "squint"):
        for suffix in ("", "_l", "_r"):
            carrier.pop(name + suffix, None)
    a, b = _split_squint(squint, np.maximum(-h, 0.0))
    carrier.update(squint_l=float(a), squint_r=float(b))
    return carrier, np.r_[h, wide, blink].astype("f")


def xr(weights):
    """Retain independent inner/outer deltas and binocular gaze in the GNM carrier."""
    w = np.asarray(weights, dtype="f")
    if w.shape != (68,) or not np.isfinite(w).all():
        raise ValueError("Expected 68 finite OpenXR weights")
    w = w.clip(0.0, 1.0)
    common = np.minimum(w[22:24], w[57:59])
    press = w[:2].copy()
    h = common - press
    signal = np.r_[h, w[59:61], w[12:14]]
    w[:2] = 0.0
    w[22:24] -= common
    w[57:59] -= common
    w[59:61] = 0.0
    w[28:30] = _split_squint(w[28:30], np.maximum(0.0, -h))
    return w, signal


class Driver:
    def __init__(self, controller):
        self.controller = controller
        self.widths = {controller()[0].size, controller.openxr(np.zeros(68, "f"))[0].size}
        if min(self.widths) < 596 or self.widths.intersection({383 + n + 6 for n in self.widths}):
            raise ValueError("Ambiguous upper-face pose width")

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "controller"), name)

    def _pack(self, original, solve_carrier, signal):
        nominal, eyes = original
        if nominal.size not in self.widths:
            raise ValueError("Incompatible upper-face controller")
        if np.any(signal[:4]):
            actual, gaze = solve_carrier()
            if nominal.shape != actual.shape or not np.array_equal(eyes, gaze):
                raise ValueError("Carrier changed gaze or control layout")
        else:
            actual = nominal
        return np.concatenate((nominal[:383], actual, signal)), eyes

    def __call__(self, values=None, **motions):
        q = {} if values is None else dict(values)
        q.update(motions)
        original = self.controller(q)
        carrier, signal = semantic(q)
        return self._pack(original, lambda: self.controller(carrier), signal)

    def openxr(self, weights, gaze=None):
        if isinstance(weights, dict):
            v = np.zeros(68, "f")
            for k, x in weights.items():
                v[self.names.index(k)] = x
            weights = v
        carrier, signal = xr(weights)
        original = self.controller.openxr(weights, gaze)
        return self._pack(original, lambda: self.controller.openxr(carrier, gaze), signal)

    def unpack(self, packet, dest):
        dest.fill(0.0)
        if packet.ndim != 1 or packet.size - 389 not in self.widths:
            return packet  # native GLR/GMR replay or a pre-calibration controller
        signal = packet[-6:]
        if (
            not np.isfinite(packet).all()
            or abs(signal[:2]).max() > 1.0
            or signal[2:].min() < 0.0
            or signal[2:].max() > 1.0
        ):
            raise ValueError("Invalid upper-face control packet")
        dest[:] = signal
        return packet[383:-6]


@torch.no_grad()
def configure(stage, signal):
    from .raster import make_stage_cam
    from .upper_material import Transport

    if not stage.lips or not hasattr(stage.net, "ocular"):
        raise ValueError("Upper-face calibration requires integrated eyes and the extended controller")
    with np.load(stage.ctx.resolve_calibration("upper_motion"), allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)):
            raise ValueError("Duplicate upper-face calibration arrays")
        data = dict(archive)
    validate(data, identity(stage.ctx))
    stage.load(*stage.control(), make_stage_cam(0.0, 0.0, device=None)[0])
    result = stage.net.field(stage.e, stage.g, stage.W, fade=False)
    layer = Transport(
        data,
        signal,
        result[0][0].detach().cpu().numpy(),
        stage.A.part.cpu().numpy(),
        result[3].detach().cpu().numpy(),
        stage.A.r.G,
    )
    stage.control = Driver(stage.control)
    stage.net.upper_motion = layer

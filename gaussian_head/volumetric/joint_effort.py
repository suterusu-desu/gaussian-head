# SPDX-License-Identifier: MIT
"""Optional actor-calibrated range for an effortful open smile."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def peak():
    return {"jaw": 1.0, "smile": 1.0, "squint": 1.0, "blink": 1.0, "nose": 0.85}


def _ease(x):
    x = max(0.0, min(1.0, float(x)))
    return x * x * (3.0 - 2.0 * x)


def activation(q, guided=True):
    """Ease off when other muscle commands conflict with opening."""
    strength = float(q.get("joy", 0.0))
    if not np.isfinite(strength):
        raise ValueError("Nonfinite laugh effort")
    w = _ease(strength) * _ease((q.get("jaw", 0.0) - 0.47) / 0.53) * _ease(q.get("smile", 0.0) / 0.96)
    if not w:
        return 0.0
    for k in ("grit", "pucker", "snarl", "press", "funnel", "tongue", "lips", "puff", "suck"):
        w *= 1.0 - _ease(q.get(k, 0.0))
    for k in ("jaw_x", "mouth_x"):
        w *= 1.0 - _ease((abs(q.get(k, 0.0)) - 0.35) / 0.65)
    if guided:
        for k, h in (("grit", 0.35), ("snarl", 0.38), ("pucker", 0.30), ("tongue", 0.56)):
            w *= 1.0 - _ease(q.get(k, 0.0) / h)
    return w


def clearance(q, amount):
    """Two overlapping modes for travel of the wet margin past the incisors."""
    j = q.get("jaw", 0.0)
    u = amount * 3.15 * (1.0 - _ease((j - 0.60) / 0.325))
    v = amount * 1.48 * _ease((j - 0.65) / 0.23) * (1.0 - _ease((j - 0.85) / 0.15))
    return u, v


def excursion(q, amount):
    t = amount * _ease((q.get("jaw", 0.0) - 0.755) / 0.24)
    nose = max(0.0, min(1.0, q.get("nose", 0.0)))
    s = max(0.0, min(1.0, q.get("smile", 0.0)))
    mx = max(-1.0, min(1.0, q.get("mouth_x", 0.0)))
    jx = max(-1.0, min(1.0, q.get("jaw_x", 0.0)))
    return t * np.asarray([0.85 - nose, 3.0 * (1.0 - s), 2.3 * mx, 2.3 * jx, 3.0 * (1.0 - amount)], "f")


def articulate(shape, q, w, axis, passage, combined):
    if not w:
        return shape
    x = shape.copy()
    x[200:382] += w * axis
    u, v = clearance(q, w)
    x[200:382] += u * passage[0] + v * passage[1]
    x[200:382] += excursion(q, w) @ combined
    x[200:350] = np.clip(x[200:350], -3.5, 3.5)
    x[350:382] = np.clip(x[350:382], -14.0, 14.0)
    return x


class Driver:
    def __init__(self, controller, data):
        self.controller = controller
        self.axes = data["axis"], data["passage"], data["combined"]
        self.probes = None

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "controller"), name)

    def __call__(self, values=None, **motions):
        q = {} if values is None else dict(values)
        q.update(motions)
        effort = np.asarray(q.pop("joy", 0.0))
        if effort.shape or effort.dtype.kind not in "iuf" or not 0.0 <= float(effort) <= 1.0:
            raise ValueError("Expected scalar laugh effort in [0, 1]")
        if self.probes is None:
            shape, gaze = self.controller(q)
        else:
            shape, gaze, upper = self.controller._solve(q, {}, isolate=True)
        q["joy"] = float(effort)
        w = activation(q)
        pose = articulate(shape, q, w, *self.axes)
        sq = q.get("squint", 0.0)
        squeeze = (q.get("squint_l", sq) + q.get("squint_r", sq)) * 0.5
        pressure = 0.72 * _ease(squeeze) + 0.28 * _ease(q.get("nose", 0.0) / 0.85)
        # Expose the rigid arches before reaching the extra excursion. Actual
        # optical ownership still depends on physical lip and crown clearance.
        a = activation(dict(q, jaw=1.0)) * _ease((q.get("jaw", 0.0) - 0.18) / 0.28)
        gain = np.array([w, w * pressure, 0.68 * a, 0.68 * a, 0.96 * a, 0.96 * a], "f")
        if self.probes is not None:
            pose = self.probes.encode(pose, upper)
        return np.concatenate((pose, gain)), gaze

    def openxr(self, weights, gaze=None):
        if self.probes is None:
            return self.controller.openxr(weights) if gaze is None else self.controller.openxr(weights, gaze)
        pose, eyes, upper = self.controller._openxr(weights, gaze, isolate=True)
        return self.probes.encode(pose, upper), eyes


class Surface:
    """Transport the calibrated skin patches and tint exposed oral carriers."""

    def __init__(self, data, gain):
        self.gain = gain
        self.eye = torch.eye(3, device=gain.device)
        self.skin = torch.as_tensor(data["skin_indices"], dtype=torch.long, device=gain.device)
        self.oral = torch.as_tensor(data["oral_indices"], dtype=torch.long, device=gain.device)
        self.region = torch.cat((self.skin, self.oral))
        for key in ("skin_dx", "skin_gradient", "skin_shade", "skin_periorbit", "oral_change"):
            setattr(self, key, torch.as_tensor(data[key], dtype=torch.float32, device=gain.device))

    def __call__(self, field):
        x, cov, opacity, c = field
        i = self.skin
        w = self.gain[0] + (self.gain[1] - self.gain[0]) * self.skin_periorbit
        g = w[:, None, None]
        J = self.eye + g * self.skin_gradient
        old = cov[i]
        local = torch.where(g > 0.0, J @ old @ J.transpose(1, 2), old)
        skin = c[i] * torch.exp(w * self.skin_shade)[:, None]
        oral = c[self.oral] + self.gain[0] * self.oral_change
        return (
            x.index_copy(0, i, x[i] + w[:, None] * self.skin_dx),
            cov.index_copy(0, i, local),
            opacity,
            c.index_copy(0, self.region, torch.cat((skin, oral))),
        )


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(1048576):
            h.update(block)
    return h.hexdigest()


def identify(stage):
    """The response is only valid on the fitted rest cloud and oral geometry."""
    if "oral_field" not in stage.ctx.calibration:
        raise ValueError("Calibrate the rigid oral field before the extended laugh")
    h = hashlib.sha256()
    for data in (stage.A.r.V_rest_np, stage.A.x.detach().cpu().numpy(), stage.A.part.detach().cpu().numpy()):
        a = np.ascontiguousarray(data)
        h.update(repr((a.shape, a.dtype.str)).encode("ascii"))
        h.update(memoryview(a).cast("B"))
    return {
        "subject": h.hexdigest(),
        "actions": _digest(stage.control.path),
        "dental": _digest(stage.ctx.calibration["oral_field"]),
    }


def validate(data, parts, base, binding):
    """Validate the entire payload before mutating any controller or field."""
    keys = {
        "format",
        "source",
        "training",
        "stop",
        "axis",
        "base",
        "passage",
        "combined",
        "skin_indices",
        "skin_dx",
        "skin_gradient",
        "skin_periorbit",
        "skin_shade",
        "oral_indices",
        "oral_change",
        *binding,
    }
    if set(data) != keys:
        raise ValueError("Unexpected or incomplete joint effort archive")
    if str(data.get("format")) != "joint-effort-1":
        raise ValueError("Unsupported joint effort archive")
    for key in ("source", "training", *binding):
        text = str(data.get(key))
        if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
            raise ValueError(f"Invalid {key} signature")
        if key in binding and text != binding[key]:
            raise ValueError(f"Joint effort does not match {key}")
    stop = np.asarray(data.get("stop"))
    if stop.shape or stop.dtype.kind not in "iu" or int(stop) < 12:
        raise ValueError("Invalid development prefix")

    def check(k, shape, limit):
        v = data.get(k)
        if (
            not isinstance(v, np.ndarray)
            or v.shape != shape
            or v.dtype != np.float32
            or not np.isfinite(v).all()
            or np.abs(v).max() > limit
        ):
            raise ValueError(f"Invalid joint effort array {k}")

    check("base", base.shape, 14.0)
    if not np.allclose(data["base"][200:382], base[200:382], atol=1.0e-5, rtol=0.0):
        raise ValueError("The calibrated jaw controls have changed")
    check("axis", (182,), 27.99)
    check("passage", (2, 182), 10.0)
    check("combined", (5, 182), 10.0)
    for key, tags in (("skin_indices", (0,)), ("oral_indices", (4, 9))):
        i = data.get(key)
        if (
            not isinstance(i, np.ndarray)
            or i.ndim != 1
            or not len(i)
            or i.dtype != np.int64
            or i.min() < 0
            or i.max() >= len(parts)
            or len(np.unique(i)) != len(i)
            or not np.isin(parts[i], tags).all()
        ):
            raise ValueError(f"Invalid joint effort supports {key}")
    n = len(data["skin_indices"])
    check("skin_dx", (n, 3), 6.0)
    check("skin_gradient", (n, 3, 3), 0.6)
    check("skin_periorbit", (n,), 1.0)
    check("skin_shade", (n,), 0.5)
    check("oral_change", (len(data["oral_indices"]), 3), 0.45)
    if (
        data["skin_periorbit"].min() < 0.0
        or np.linalg.norm(data["skin_dx"], axis=1).max() > 6.0
        or np.linalg.svd(data["skin_gradient"], compute_uv=False).max() > 0.6
    ):
        raise ValueError("Unsafe skin transport")


def configure(stage, gain):
    with np.load(stage.ctx.resolve_calibration("joint_effort"), allow_pickle=False) as f:
        if len(f.files) != len(set(f.files)):
            raise ValueError("Duplicate joint effort entry")
        data = dict(f)
    parts = stage.A.part.detach().cpu().numpy()
    validate(data, parts, stage.control(peak())[0], identify(stage))
    oral = stage._fitted_oral[0]
    if not hasattr(oral, "profile") or not hasattr(oral, "rigid"):
        raise ValueError("Joint effort requires measured oral coverage")
    ids = data["oral_indices"]
    rigid = oral.index[oral.rigid].detach().cpu().numpy()
    if not np.isin(ids[parts[ids] == 9], rigid).all():
        raise ValueError("Invalid rigid upper arch support")
    stage.net.joint_effort = Surface(data, gain)
    if not hasattr(oral, "coexist"):
        oral.coexist = gain[2:]
    stage.control = Driver(stage.control, data)

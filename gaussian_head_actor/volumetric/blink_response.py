# SPDX-License-Identifier: MIT
"""Move the learned lid residual with the actor's blink stroke."""

from __future__ import annotations

import numpy as np
import torch

from .controls import curve
from .eyelids import Flow
from .raster import make_stage_cam


def stroke(d: dict) -> np.ndarray:
    """Interpolate the deployed blink easing, including the lash approach."""
    knots = np.asarray(d.get("blink_axis"), dtype=float)
    if (
        knots.shape != (4,)
        or not np.isfinite(knots).all()
        or knots[0] != 0.0
        or knots[-1] != 1.0
        or np.any(np.diff(knots) <= 0)
    ):
        raise ValueError("Expected an ordered blink axis from rest to contact")
    t = np.linspace(0.0, 1.0, 129)
    values = np.array([curve(q, (0.0, 0.50, 0.78, 1.0), knots) for q in t])
    if "blink_follow" in d:
        finish = float(d.get("lash_finish", 0.45))
        if not 0.0 <= finish <= 1.0:
            raise ValueError("Invalid lash finish")
        u = np.clip((t - 0.63) / 0.16, 0.0, 1.0)
        values += finish * u * u * (3.0 - 2.0 * u) * (1.0 - values)
    if np.any(np.diff(values) < 0):
        raise ValueError("Nonmonotone blink stroke")
    return values.astype("f")


class BlinkResponse:
    """Use a local chord of the trained mapper while the margin approaches contact.

    Around rest a nonlinear residual can uncover the iris as the underlying
    mesh closes. Estimate an open pose from the current rim and the calibrated
    seal. Keep the current globe frame at both ends, then mix the codes at
    the same fraction as the moving tissue. The carrier is unaffected.
    """

    def __init__(self, command: torch.Tensor, closed: torch.Tensor, actions: dict):
        if (
            command.shape != (2,)
            or closed.shape != (2, 18, 3)
            or not closed.is_floating_point()
            or not torch.isfinite(closed).all()
        ):
            raise ValueError("Expected two blink inputs and two finite GNM rim pairs")
        self.command = command
        self.closed = closed.detach().clone()
        self.values = closed.new_tensor(stroke(actions))

    def opening(self, pose: torch.Tensor):
        """Bracket the live rim with its estimated open and closed samples."""
        # GNM right then left, semantic commands left then right.
        b = self.command.flip(0).clamp(0.0, 1.0)
        u = b * (len(self.values) - 1)
        j = u.long().clamp(0, len(self.values) - 2)
        k = torch.lerp(self.values[j], self.values[j + 1], u - j)
        s = k[:, None, None]
        rim, globe = pose[:, :18], pose[:, 18:]
        # Bound the inverse stroke near closure. The two samples still
        # bracket the current rim with exactly the same weighted center.
        delta = (self.closed - rim) / (1.0 - s).clamp_min(0.48)
        start = torch.cat([rim - s * delta, globe], dim=1)
        stop = torch.cat([rim + (1.0 - s) * delta, globe], dim=1)
        return b, k, start, stop

    def __call__(self, encode, pose: torch.Tensor) -> torch.Tensor:
        raw = encode(pose)
        b, k, start, stop = self.opening(pose)
        chord = torch.lerp(encode(start), encode(stop), k[:, None])
        # Restore the native near-contact material before the visible seal.
        t = ((b - 0.52) / 0.20).clamp(0.0, 1.0)
        weight = 1.0 - t * t * (3.0 - 2.0 * t)
        return torch.where((b > 0.0)[:, None], torch.lerp(raw, chord, weight[:, None]), raw)


@torch.no_grad()
def bind_blink_response(stage):
    """Measure the subject's own endpoint once, before CUDA graph capture."""
    enabled = np.asarray(stage.control.d["blink_response"])
    if enabled.shape != () or enabled.dtype != np.bool_:
        raise ValueError("Expected a boolean blink_response setting")
    if not bool(enabled):
        return
    if not stage.quiet or not hasattr(stage.net, "lid_field") or stage.graph is not None:
        raise ValueError("Need an eager palpebral field and independent blink commands")
    lid = stage.net.lid_field
    if hasattr(lid, "blink_response"):
        raise ValueError("Blink response already bound")
    camera = make_stage_cam(0.0, 0.0, device=None)[0]
    stage.load(*stage.control(blink=1.0), camera)
    vertices = stage.net.field(stage.e, stage.g, stage.W, fade=stage.fade)[3]
    closed = vertices[lid.vertices[:, :18]]
    lid.blink_response = BlinkResponse(stage.net.quiet_brow.values[:2], closed, stage.control.d)
    planes = getattr(stage.net, "planes", None)
    if isinstance(planes, Flow):
        planes.blink_response = lid.blink_response
    stage.load(*stage.control(), camera)

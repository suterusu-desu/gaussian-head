"""MIT. Optional, actor-specific optical calibration for the native volumetric field."""

from __future__ import annotations

import numpy as np

from .archive import arrays, read
from .contact import Contact
from .support import Ocular


def apply_follow(controller, path):
    """Install an actor-matched bank in memory without changing the stored actions file."""
    with arrays(path) as data:
        if set(data.files) != {"prior", "bank"}:
            raise ValueError("Unexpected gaze calibration")
        prior = data["prior"]
        bank = data["bank"]
    if not np.array_equal(controller.d["gaze_follow"], prior):
        raise ValueError("Actor gaze controls changed")
    if (
        bank.shape != (6, 383)
        or prior.shape != bank.shape
        or bank.dtype != prior.dtype
        or not np.isfinite(bank).all()
    ):
        raise ValueError("Invalid gaze controls")
    if not np.array_equal(bank[:, 200:], prior[:, 200:]) or not np.array_equal(bank[4:], prior[4:]):
        raise ValueError("Unauthorized non-axial controls")
    changed = bank != prior
    if np.any(abs(bank[changed]) > 3.461):
        raise ValueError("Out-of-range gaze controls")
    controller.d["gaze_follow"] = bank


class CalibratedEyes:
    def __init__(self, net, data):
        self.support = Ocular(net, data["tarsal"], data["corneal"])
        self.contact = Contact(net, data["contact"]) if "contact" in data else None
        # The live CUDA graph writes the posed lid vertices into stable storage.
        # Primary-only and previous archives retain the original integration path.
        self.pose = None
        if self.contact is not None and self.contact.angular is not None:
            self.pose = self.contact.rest.new_empty(self.contact.rest.shape)

    def __call__(self, field, V, W):
        corrected = self.support(field, V, W)
        if self.contact is not None:
            corrected = self.contact(corrected, V, W)
            if self.pose is not None:
                self.pose.copy_(V[self.contact.vtx].detach())
        return corrected


def configure(stage):
    """Bind the optical response once, before recording any CUDA graph."""
    if not stage.directional or getattr(stage.net, "raw_eye", False):
        raise ValueError("Ocular calibration requires the actor's integrated optical response")
    if hasattr(stage.net, "ocular") or stage.graph is not None:
        raise ValueError("Ocular response already bound or captured")
    with arrays(stage.ctx.calibration["ocular"]) as archive:
        if "version" in archive and any(np.array_equal(archive["version"], v) for v in (2, 3)):
            from .gaze import configure as configure_gaze

            configure_gaze(stage, chief_ray=bool(archive["version"] == 3))
            if "measured_brow" in stage.ctx.calibration:
                from .brow import configure as configure_brow

                configure_brow(stage)
            return
    if "measured_brow" in stage.ctx.calibration:
        raise ValueError("Measured brow requires chief-ray ocular calibration")
    data = read(stage.ctx.calibration["ocular"], stage.ctx.rest_mesh)
    operator = CalibratedEyes(stage.net, data)
    if "follow" in data:
        apply_follow(stage.control, data["follow"])
    stage.net.ocular = operator

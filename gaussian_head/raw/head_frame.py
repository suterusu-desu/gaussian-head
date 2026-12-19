"""Anatomical units for differently framed orbits of one head."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeadFrame:
    """A similarity preserving every camera ray and the shape of the subject.

    Monocular orbit calibration has no physical size measurement. Express it in
    the rig's working units, in which the eye centers are about 57 apart and
    their midpoint is (4, 4, -75). These are a coordinate convention. They
    make no claim about the person's physical interpupillary distance.
    """

    scale: float
    translation: np.ndarray

    @classmethod
    def fitted(cls, joints: np.ndarray) -> "HeadFrame":
        q = np.asarray(joints, np.float64)
        if q.shape != (4, 3) or not np.isfinite(q).all():
            raise ValueError("Expected finite GNM head, jaw and two eye joints")
        eyes = q[2:]
        distance = np.linalg.norm(eyes[0] - eyes[1])
        if not 25 < distance < 105:
            raise ValueError("Implausible fitted eye span for the working frame")
        s = float(57.0 / distance)
        return cls(s, np.array([4.0, 4.0, -75.0]) - s * eyes.mean(0))

    def points(self, x: np.ndarray) -> np.ndarray:
        return (x.astype(np.float64) * self.scale + self.translation).astype(x.dtype)

    def subject(self, actor: dict) -> dict:
        # R is the GNM-to-observed linear map, including uniform scale.
        # Directions and deformations do not acquire the world translation.
        result = dict(actor)
        for key in ("v", "joints", "t"):
            result[key] = self.points(actor[key])
        for key in ("basis", "R", "residual"):
            result[key] = actor[key] * self.scale
        return result

    def scene(self, data: dict) -> dict:
        # R_cam(sX + t) + t'_cam = s(R_cam X + t_cam).
        result = dict(data)
        W = np.asarray(data["W"], np.float64).copy()
        W[:, :3, 3] = self.scale * W[:, :3, 3] - W[:, :3, :3] @ self.translation
        result["W"] = W.astype(data["W"].dtype)
        for key in ("p", "xyz"):
            if key in data:
                result[key] = self.points(data[key])
        return result

    def describe(self):
        return {"scale": self.scale, "translation": self.translation.tolist()}

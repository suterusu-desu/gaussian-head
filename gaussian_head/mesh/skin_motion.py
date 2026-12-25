# SPDX-License-Identifier: MIT
"""Bind sampled skin compression and bilateral eyelids to evaluated mesh keys.

Upper channels are left/right signed elevation, widening and closure. Lower
channels are jaw opening and signed mouth-corner pull. Neither is a PCA vector.
Height is already in the evaluated meshes. This sidecar carries only a small
occlusion estimate at compressed folds, in the neutral mesh's vertex order.
"""

from dataclasses import dataclass

import numpy as np


def channels(upper, lower):
    """Keep negative brow motion independent of negative mouth-corner pull."""
    a, b, wide_l, wide_r, left, right = map(float, upper)
    jaw, pull = map(float, lower)
    if not (
        all(-1 <= x <= 1 for x in (a, b, pull))
        and all(0 <= x <= 1 for x in (wide_l, wide_r, left, right, jaw))
    ):
        raise ValueError("Invalid normalized expression controls")
    return {
        "brow": (max(a, 0) + max(b, 0)) / 2,
        "press": (max(-a, 0) + max(-b, 0)) / 2,
        "blink": min(left, right),
        "blink_left": left,
        "blink_right": right,
        "jaw": jaw,
        "smile": max(pull, 0),
        "frown": max(-pull, 0),
    }


@dataclass(frozen=True)
class SkinMotion:
    weights: dict
    indices: np.ndarray
    occlusion: dict

    def fields(self, skin):
        """Expand nonempty sparse point attributes on exterior skin only."""
        if (
            skin.dtype.kind != "b"
            or skin.ndim != 1
            or np.any(self.indices >= len(skin))
            or not np.all(skin[self.indices])
        ):
            raise ValueError("Skin motion references another anatomical layer")
        for name, values in self.occlusion.items():
            if np.any(values):
                data = np.zeros(len(skin), "f4")
                data[self.indices] = values
                yield name, data


def load(path, inputs, poses, count):
    """Validate the sidecar against actual neutral and posed input digests."""
    from .provenance import digest

    if digest(path) != inputs["skin-motion.npz"]:
        raise ValueError("Stale skin motion archive")
    with np.load(path, allow_pickle=False) as z:
        names = z["names"].tolist()
        hashes = z["poses"].tolist()
        if z["neutral"].shape != ():
            raise ValueError("Expected a single neutral digest")
        rest = z["neutral"].item()
        upper, lower = z["upper"], z["lower"]
        ids, shade = z["indices"], z["occlusion"]
    n = len(poses)
    if (
        not isinstance(names, list)
        or not all(isinstance(k, str) for k in names)
        or any(k.startswith("steer_") for k in names)
        or len(names) != n
        or len(set(names)) != n
        or set(names) != set(poses)
        or "neutral" not in names
        or rest != inputs["neutral.npz"]
        or hashes != [inputs[f"poses/{k}.npz"] for k in names]
    ):
        raise ValueError("Skin motion does not match the sampled poses")
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= count)
        or np.any(ids[1:] <= ids[:-1])
        or upper.shape != (n, 6)
        or lower.shape != (n, 2)
        or shade.shape != (n, len(ids))
        or any(
            a.dtype.kind != "f" or not np.isfinite(a).all()
            for a in (upper, lower, shade)
        )
        or np.any((shade < 0) | (shade > 0.5))
        or any(a[names.index("neutral")].any() for a in (upper, lower, shade))
    ):
        raise ValueError("Invalid skin motion fields")
    weights = {name: channels(upper[i], lower[i]) for i, name in enumerate(names)}
    return SkinMotion(weights, ids, dict(zip(names, shade, strict=True)))

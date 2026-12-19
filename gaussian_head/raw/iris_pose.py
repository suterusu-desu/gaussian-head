"""MIT. Binocular inverse-GNM initialization from registered iris evidence."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def gaze_seed(rig, W, K, xy, confidence, closed=None):
    """Return shared gaze (degrees), RMS (pixels), and net bilateral confidence.

    Missing measurements yield NaN gaze and zero confidence. Callers can retain
    an existing seed on invisible frames. This estimator has no temporal state.
    """
    from ..volumetric.base_rig import CORNEAL_APEX_INDEX

    W, K, xy, confidence = (np.asarray(v, dtype=float) for v in (W, K, xy, confidence))
    n = len(W)
    if (
        W.shape not in ((n, 4, 4), (n, 3, 4))
        or K.shape != (n, 3, 3)
        or xy.shape != (n, 2, 2)
        or confidence.shape != (n, 2)
        or not n
    ):
        raise ValueError("Expected per-view cameras and bilateral iris centers")
    if not np.isfinite(W).all() or not np.isfinite(K).all() or (K[:, 0, 0] <= 0.0).any():
        raise ValueError("Invalid camera")
    mask = np.isfinite(xy).all(2) & np.isfinite(confidence)
    if closed is not None:
        closed = np.asarray(closed, dtype=bool)
        if closed.shape != (n, 2):
            raise ValueError("Expected two closure flags per view")
        mask &= ~closed
    weight = np.where(mask, confidence, 0.0).clip(0.0, 1.0)
    target = np.where(mask[:, :, None], xy, 0.0)
    center = np.asarray(rig.J_rest_np[[3, 2]], dtype=float)
    apex = [CORNEAL_APEX_INDEX[key] for key in ("right", "left")]
    offset = np.asarray(rig.V_rest_np[apex], dtype=float) - center
    matrix = K @ W[:, :3]

    def projected(g):
        vector = np.column_stack([g[:, 1], -g[:, 0], np.zeros(n)])
        rotation = Rotation.from_rotvec(np.deg2rad(vector)).as_matrix()
        world = center + offset @ rotation.transpose(0, 2, 1)
        h = world @ matrix[:, :, :3].transpose(0, 2, 1) + matrix[:, None, :, 3]
        if (h[:, :, 2] <= 0.0).any():
            raise ValueError("Pupil behind camera")
        return h[:, :, :2] / h[:, :, 2:]

    g = np.zeros((n, 2))
    for _ in range(9):
        uv = projected(g)
        e = uv - target
        w = weight / (1.0 + (e * e).sum(2) / 9.0) ** 0.45
        J = np.stack([(projected(g + step) - uv) / 0.03 for step in np.eye(2) * 0.03], axis=3)
        H = np.einsum("bk,bkij,bkil->bjl", w, J, J)
        z = np.einsum("bk,bkij,bki->bj", w, J, e)
        step = np.linalg.solve(H + 0.00001 * np.eye(2), z[:, :, None])[:, :, 0]
        g = (g - step.clip(-16.0, 16.0)).clip(-42.97, 42.97)
    valid = weight.sum(1)
    rms = np.sqrt((weight[:, :, None] * (projected(g) - target) ** 2).sum((1, 2)) / valid.clip(0.0001))
    g[valid == 0.0] = np.nan
    rms[valid == 0.0] = np.nan
    return g.astype("f"), rms.astype("f"), valid.astype("f")

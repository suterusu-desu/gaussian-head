"""MIT. Binocular inverse-GNM initialization from registered iris evidence."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

# Iris, outer and inner corner, upper and lower lid of each eye, left in the picture first.
EYES = ((range(468, 473), (33, 133), (159, 145)), (range(473, 478), (263, 362), (386, 374)))


def _opening(xy):
    """Height of each eye over its width."""
    span = lambda pair: np.linalg.norm(xy[:, pair[0]] - xy[:, pair[1]], axis=1)
    return np.stack([span(lids) / span(corners) for _, corners, lids in EYES], 1)


class IrisGaze:
    """Gaze from the irises of the photographs, relative to the corners of the eyes.

    The landmark fit of a performance turns the eyes by a constant amount that the
    actor never looked, and it can run to the end of their travel. Training then
    paints a second iris on the white of the eye. A head pose that is off by a few
    pixels moves corners and iris alike, so only the distance between them counts.
    Zero is the look of the neutral orbit, which the painted irises come from.

    `W`, `K` and `xy` are level views of the neutral head from the front.
    """

    def __init__(self, vertices, joints, basis, W, K, xy):
        self.rig = SimpleNamespace(V_rest_np=vertices, J_rest_np=joints)
        if len(W) < 8:
            raise ValueError("Too few level front views show the resting eyes")
        P = K @ W[:, :3]
        corners = []
        for k in [k for _, pair, _ in EYES for k in pair]:
            rows = (xy[:, k, :, None] * P[:, 2:] - P[:, :2]).reshape(-1, 4)
            corners.append(np.linalg.lstsq(rows[:, :3], -rows[:, 3], rcond=None)[0])
        self.corners = np.array(corners)
        near = np.linalg.norm(vertices[None] - self.corners[:, None], axis=2).argmin(1)
        self.basis, self.open = basis[:, near], np.median(_opening(xy), 0)
        self.zero = np.zeros(2)
        self.zero = np.nanmedian(self(W, K, xy, np.zeros((len(W), len(basis)))), 0)

    def __call__(self, W, K, xy, e):
        """Gaze of each frame in degrees. Closed eyes give NaN."""
        points = self.corners + np.einsum("nk,kaj->naj", e, self.basis)
        camera = np.einsum("nij,naj->nai", W[:, :3, :3], points) + W[:, None, :3, 3]
        pixels = np.einsum("nij,naj->nai", K, camera)
        shift = pixels[..., :2] / pixels[..., 2:] - xy[:, [k for _, pair, _ in EYES for k in pair]]
        iris = np.stack([xy[:, list(ids)].mean(1) for ids, _, _ in EYES], 1)
        target = iris + shift.reshape(-1, 2, 2, 2).mean(2)
        closed = ~(_opening(xy) > 0.45 * self.open)
        g = gaze_seed(self.rig, W, K, target, np.ones((len(W), 2)), closed=closed)[0] - self.zero
        return g.clip(-42.97, 42.97)


def capture_gaze(root):
    """Function that gives a fitted track of `raw.prediction` the gaze of its photographs."""
    from .prediction import segments

    with np.load(root / "subject.npz") as s, np.load(root / "scene.npz") as scene, \
            np.load(root / "neutral_landmarks.npz") as neutral:
        W, K, xy = scene["W"], np.broadcast_to(scene["K"], (len(scene["W"]), 3, 3)), neutral["xy"]
        level = (np.abs(np.arctan2(W[:, 0, 2], W[:, 2, 2])) < np.deg2rad(25)) & (np.abs(W[:, 1, 2]) < 0.14)
        level &= np.isfinite(xy).all((1, 2)) & (np.ptp(xy, axis=1) > 0).all(1)
        look = IrisGaze(s["v"], s["joints"], s["basis"], W[level], K[level], xy[level])
    with np.load(root / "aligned.npz") as fit, np.load(root / "features.npz") as features:
        performance = fit["W"], np.broadcast_to(fit["K"], (len(fit["W"]), 3, 3)), features["xy"]
    takes = {f"temporal{k}": slice(a, b) for k, a, b in segments()}

    def measured(name, e, fitted):
        if name in takes:
            W, K, xy = (v[takes[name]] for v in performance)
            rows = np.arange(len(W))
        else:
            with np.load(root / f"fit{name[-1]}.npz") as study:
                rows = np.flatnonzero(study["valid"])
                W, xy = study["W"][rows], study["xy"][rows]
                K = np.broadcast_to(study["K"], (len(rows), 3, 3))
        if len(e) == 1:  # One pose for a study that the camera circles.
            front = np.abs(np.arctan2(W[:, 0, 2], W[:, 2, 2])) < np.deg2rad(25)
            W, K, xy, rows = W[front], K[front], xy[front], rows[front]
        g = look(W, K, xy, np.broadcast_to(e, (len(W), e.shape[1])) if len(e) == 1 else e[rows])
        seen = np.isfinite(g).all(1)
        if seen.sum() < 3:
            return fitted
        if len(e) == 1:
            return np.median(g[seen], 0)[None].astype("f")
        # A closed eye goes on to where it looks when it opens.
        return np.stack([np.interp(np.arange(len(e)), rows[seen], v[seen]) for v in g.T], 1).astype("f")

    return measured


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

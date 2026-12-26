"""Retarget external GNM v4 fits to one registered head, before field evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

from ..limits import FACE_LIMIT
from .context import AssetContext, file_sha256


def _statistics(core, studies):
    """One vote per study, five for the core, independent of clip duration."""
    groups = [core, *studies]
    if any(x.ndim != 2 or x.shape[1] != 383 or not len(x) for x in groups):
        raise ValueError("Expected nonempty training tracks of width 383")
    x = np.concatenate(groups).astype(np.float64)[:, :350]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite training coefficients")
    weight = np.concatenate([np.full(len(a), (1 if i else 5) / len(a)) for i, a in enumerate(groups)])
    weight /= weight.sum()
    mean = weight @ x
    centered = x - mean
    cov = (centered * weight[:, None]).T @ centered
    return mean, cov


def _study(path):
    with np.load(path) as data:
        train = data["train"]
        if train.dtype != bool or train.ndim != 1 or np.any(train & (~data["valid"] | data["hold"])):
            raise ValueError("Invalid study split")
        return data["e"][train]


@dataclass(frozen=True)
class DirectDrive:
    """Fit once per actor. Only map external performances, never native training poses."""

    mean: np.ndarray
    projection: np.ndarray
    rest_gap: np.ndarray
    gap_basis: np.ndarray
    closure: np.ndarray
    subject_sha256: str
    mesh_sha256: str

    @classmethod
    def fit(cls, root: str | Path):
        from .train.capture import RegisteredCapture

        root = Path(root).resolve()
        ctx = AssetContext.from_json(root / "actor.json")
        cap = RegisteredCapture.from_json(root / "registered.json")
        studies = []
        manifest = root / "supplement" / "manifest.json"
        if manifest.is_file():
            clips = json.loads(manifest.read_text(encoding="utf-8"))["clips"]
            for row in clips:
                path = (manifest.parent / row["id"] / "registration.npz").resolve()
                if path.parent.parent != manifest.parent:
                    raise ValueError("Invalid study directory")
                studies.append(_study(path))
        mean, cov = _statistics(cap.e[~cap.sequence.check], studies)
        with np.load(ctx.resolve_gnm_model()) as model:
            masks = {str(k): v > .5 for k, v in zip(model["vertex_group_names"], model["vertex_groups"])}
        with np.load(ctx.landmarks) as data:
            centers = data["landmark_indices"][[542, 549, 554, 551, 171, 178, 183, 180]]
        with np.load(ctx.resolve_subject()) as data:
            basis = data["basis"][:350].astype(np.float64)
        lips = masks["upper_lip"] | masks["lower_lip"]
        orbit = masks["left_orbital_region"] | masks["right_orbital_region"]
        face = masks["skin_exterior"] | lips
        v = np.unique(np.r_[np.flatnonzero(face)[::9], np.flatnonzero(lips)[::3],
                            np.flatnonzero(orbit)[::4], centers])
        weight = np.where((lips | orbit)[v], 2.5, 1.)
        weight[np.isin(v, centers)] = 12.
        # Solve the regularized shape-preserving projection once, not per frame.
        design = (basis[:, v] * weight[None, :, None]).reshape(350, -1)
        gram = design @ design.T / len(v)
        precision = np.linalg.solve(cov + .02 * np.eye(350), np.eye(350))
        projection = np.linalg.solve(gram + .001 * precision, gram)

        def gaps(y):
            pairs = y.reshape(-1, 2, 2, 2)
            return (pairs[..., 1] - pairs[..., 0]).mean(axis=2)

        with np.load(ctx.rest_mesh) as data:
            rest_gap = gaps(data["rest"][centers, 1].astype(np.float64))[0]
        gap_basis = gaps(basis[:200, centers, 1])
        with np.load(root / "capture/tracks/closure.npz") as data:
            blink = data["upper"].reshape(200).astype(np.float64)
        # Identify the block controlling each eye from its measured displacement.
        blocks = np.zeros((2, 200))
        blocks[0, :100], blocks[1, 100:] = blink[:100], blink[100:]
        response = blocks @ gap_basis
        order = response.argmin(axis=0)
        slopes = response[order, np.arange(2)]
        if len(set(order)) != 2 or not np.all(np.isfinite(slopes) & (slopes < -1e-5)):
            raise ValueError("Need distinct closing directions for both eyes")
        return cls(mean, projection, rest_gap, gap_basis, blocks[order] / slopes[:, None],
                   file_sha256(ctx.resolve_subject()), file_sha256(ctx.rest_mesh))

    def save(self, path):
        """Save only the fitted map, without individual training poses or frames."""
        with Path(path).open("xb") as f:
            np.savez(f, **vars(self))

    @classmethod
    def load(cls, path, actor):
        ctx = actor if isinstance(actor, AssetContext) else AssetContext.from_json(actor)
        subject = file_sha256(ctx.resolve_subject())
        mesh = file_sha256(ctx.rest_mesh)
        shapes = {"mean": (350,), "projection": (350, 350), "rest_gap": (2,),
                  "gap_basis": (200, 2), "closure": (2, 200)}
        with np.load(path, allow_pickle=False) as data:
            if str(data["subject_sha256"]) != subject or str(data["mesh_sha256"]) != mesh:
                raise ValueError("The direct drive was fitted to a different subject or rest mesh")
            arrays = {k: data[k] for k in shapes}
        for k, x in arrays.items():
            if x.shape != shapes[k] or x.dtype.kind != "f" or not np.isfinite(x).all():
                raise ValueError(f"Invalid direct drive array {k}")
        return cls(**arrays, subject_sha256=subject, mesh_sha256=mesh)

    def map(self, expression, opening, *, rest=None):
        """One pose or a batch. Opening is measured right/left, 0 shut and 1 at rest.

        Pass rest for absolute source fits. Omit it for already rest-relative poses.
        """
        x = np.array(expression, dtype=np.float64, copy=True)
        ratio = np.asarray(opening, dtype=np.float64)
        if x.ndim not in (1, 2) or x.shape[-1] != 383 or ratio.shape != (*x.shape[:-1], 2):
            raise ValueError("Expected matching 383-D poses and two eye openings")
        if rest is not None:
            if np.shape(rest) != (383,):
                raise ValueError("Expected one 383-D source rest pose")
            x -= rest
        if not np.isfinite(x).all() or not np.isfinite(ratio).all() or np.any(ratio < 0):
            raise ValueError("Invalid pose or eye opening")
        gap = self.rest_gap + x[..., :200] @ self.gap_basis
        t = np.clip(1 - ratio / .4, 0, 1)
        correction = np.minimum(-2.8 - gap, 0) * (t * t * (3 - 2 * t))
        x[..., :200] += correction @ self.closure
        fitted = self.mean + (x[..., :350] - self.mean) @ self.projection.T
        x[..., :350] = np.clip(fitted, -FACE_LIMIT, FACE_LIMIT)
        return x.astype(np.float32)

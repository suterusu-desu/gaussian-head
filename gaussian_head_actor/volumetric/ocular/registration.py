"""MIT. Validate supplementary sweeps and exclude repeated photographs before any optical fitting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from gaussian_head_actor.raw.sweep_fit import angles, withheld

from ..context import file_sha256
from .basis import Sweep


def checksum(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in value)
    ):
        raise ValueError("Invalid SHA256 digest")
    return value.lower()


@dataclass(frozen=True)
class Registered:
    samples: Sweep
    yaw: np.ndarray
    source_sha256: str
    rest_sha256: str
    registration_sha256: str
    duplicates: tuple[int, ...] = ()

    @classmethod
    def read(cls, folder, rest_sha256):
        folder = Path(folder)
        photo = np.load(folder / "raw.npy", mmap_mode="r", allow_pickle=False)
        path = folder / "registration.npz"
        required = {"f", "W", "K", "yaw", "train", "hold", "xy", "e", "g", "source_sha256", "rest_sha256"}
        with np.load(path, allow_pickle=False) as data:
            if not required.issubset(data.files):
                raise ValueError("Missing sweep registration fields")
            d = {k: data[k] for k in required}
        source = checksum(d["source_sha256"].item())
        rest = checksum(d["rest_sha256"].item())
        if rest != checksum(rest_sha256):
            raise ValueError("The cameras and actor use different rest meshes")
        if photo.ndim != 4 or photo.dtype != np.uint8 or photo.shape[-1] != 3:
            raise ValueError("Expected RGB8 photographs")
        n = len(photo)
        if not np.issubdtype(d["f"].dtype, np.integer) or not np.array_equal(d["f"], np.arange(n)):
            raise ValueError("The register must cover the native source rows exactly once in order")
        train = d["train"]
        hold = d["hold"]
        yaw = d["yaw"]
        if train.dtype != np.bool_ or hold.dtype != np.bool_ or train.shape != (n,) or hold.shape != (n,):
            raise ValueError("Explicit boolean training and validation masks required")
        if (train & hold).any() or not hold.any():
            raise ValueError("Expected disjoint training and validation")
        if (
            yaw.shape != (n,)
            or not np.isfinite(yaw[train | hold]).all()
            or (abs(yaw[train | hold]) > 180.0).any()
        ):
            raise ValueError("Invalid camera azimuths")
        if np.any(train & withheld(yaw)):
            raise ValueError("Angle reserved for evaluation appears in training")
        if d["e"].shape != (383,) or d["g"].shape != (2,):
            raise ValueError("Expected one registered expression and binocular gaze")
        if np.any(abs(d["g"]) > [43.0, 32.0]) or d["g"][1] > 26.0:
            raise ValueError("Gaze exceeds the calibrated controller")
        W, K = d["W"], d["K"]
        if W.shape != (n, 4, 4) or K.shape != (n, 3, 3) or d["xy"].shape != (n, 478, 2):
            raise ValueError("Invalid camera or landmark dimensions")
        use = train | hold
        if not all(np.isfinite(a[use]).all() for a in (W, K, d["xy"])):
            raise ValueError("Invalid camera or landmark values")
        measured = angles(W[use])[0]
        if not np.allclose(measured, yaw[use], atol=1.0e-3) or withheld(measured[train[use]]).any():
            raise ValueError("The azimuth partition does not match the registered cameras")
        R = W[use, :3, :3]
        if (
            not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1.0e-3)
            or (np.linalg.det(R) < 0.998).any()
        ):
            raise ValueError("Camera rotations must be proper and orthogonal")
        if not np.allclose(W[use, 3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1.0e-5):
            raise ValueError("Invalid extrinsic transform")
        if (
            np.any(K[use, 0, 0] <= 0.0)
            or np.any(K[use, 1, 1] <= 0.0)
            or not np.allclose(K[use, 2], [0.0, 0.0, 1.0])
        ):
            raise ValueError("Invalid native intrinsics")
        q = Sweep(photo, d["xy"], W, K, d["e"], d["g"], train, hold)
        q.samples()
        return cls(q, yaw, source, rest, file_sha256(path))

    def receipt(self):
        t = self.samples
        return {
            "source_sha256": self.source_sha256,
            "rest_sha256": self.rest_sha256,
            "registration_sha256": self.registration_sha256,
            "training": np.flatnonzero(t.training).tolist(),
            "held": np.flatnonzero(t.held).tolist(),
            "removed_duplicates": list(self.duplicates),
            "gaze": t.g.tolist(),
        }


def fingerprints(rgb):
    return [hashlib.sha256(memoryview(np.ascontiguousarray(frame))).digest() for frame in rgb]


def unique_takes(takes, primary_hashes, primary_rgb):
    """Remove duplicates on both sides of a split. Pixels are read here solely to hash them."""
    admitted = set(map(checksum, primary_hashes))
    for take in takes:
        if take.source_sha256 in admitted:
            raise ValueError("Source already allocated to another capture")
        admitted.add(take.source_sha256)
    shapes = {t.samples.rgb.shape[1:] for t in takes}
    primary = set()
    for images in primary_rgb:
        if images is not None and images.shape[1:] in shapes:
            primary.update(fingerprints(images))
    keys = [fingerprints(t.samples.rgb) for t in takes]
    count = Counter(h for group in keys for h in group)
    result = []
    for take, group in zip(takes, keys, strict=True):
        unique = np.array([count[h] == 1 and h not in primary for h in group], dtype=bool)
        q = take.samples
        clean = replace(q, training=q.training & unique, held=q.held & unique)
        if not clean.held.any():
            raise ValueError("No independent evaluation views remain")
        clean.samples()
        result.append(replace(take, samples=clean, duplicates=tuple(np.flatnonzero(~unique).tolist())))
    return tuple(result)


def registered_sweeps(seq, ctx, folders):
    """Resolve photographs against the actor's own calibration and primary source registry."""
    if not folders:
        raise ValueError("At least one supplementary source is required")
    root = Path(seq.paths.training_frames).parent
    primary = json.loads((root / "sources.json").read_text(encoding="utf-8-sig"))
    if not isinstance(primary, list) or not primary:
        raise ValueError("Invalid primary source registry")
    hashes = [checksum(row["sha256"]) for row in primary]
    rest = file_sha256(ctx.rest_mesh)
    takes = [Registered.read(path, rest) for path in folders]
    images = [seq.source, *seq.held[1:], *seq.portraits.values()]
    return unique_takes(takes, hashes, images)

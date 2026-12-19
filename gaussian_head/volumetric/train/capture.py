"""Registered RGB captures, pose tracks and the regression split shared by fit and replay."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .data import CaptureDatasetPaths, CaptureSequence, SplitSpec


def _finite(name: str, a: np.ndarray, *shape: int) -> np.ndarray:
    if a.shape != shape or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} with shape {shape}, got {a.shape}")
    return a


@dataclass
class RegisteredCapture:
    sequence: CaptureSequence
    driver: Path
    torso: np.ndarray | None
    e: np.ndarray
    g: np.ndarray
    W: np.ndarray
    K: np.ndarray
    original_neutral: Path | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "RegisteredCapture":
        """Resolve a private, registered capture manifest, without importing actor code."""
        manifest = Path(path).expanduser().resolve()
        raw = json.loads(manifest.read_text(encoding="utf-8-sig"))
        root = (manifest.parent / Path(raw.get("asset_root", ".")).expanduser()).resolve()

        def resolve(value: str) -> Path:
            return (root / Path(value).expanduser()).resolve()

        single = ("training_frames", "scene_npz", "aligned_npz", "features_npz",
                  "glr_landmarks_npz", "measure_dir", "tracks_dir", "motion_dir")
        missing = [key for key in (*single, "driver") if not raw.get(key)]
        if missing:
            raise ValueError(f"Missing registered capture inputs: {', '.join(missing)}")

        held = [resolve(v) for v in raw.get("held_mattes", [])]
        fits = [resolve(v) for v in raw.get("held_fits", [])]
        if len(held) != len(fits):
            raise ValueError("Each held matte needs a matching held fit")
        native = raw.get("held_portraits", [None] * len(held))
        if not isinstance(native, list) or len(native) != len(held):
            raise ValueError("Supply one optional portrait array per held set")
        portraits = [resolve(p) if p is not None else None for p in native]
        spec = SplitSpec(**raw.get("split", {}))
        spec.dyn_check()
        spec.neutral_train()
        paths = CaptureDatasetPaths(
            **{key: resolve(raw[key]) for key in single},
            held_mattes=held, held_fits=fits, split=spec, held_portraits=portraits,
        )
        seq = CaptureSequence(paths)
        n = seq.size
        check = np.concatenate([spec.dyn_check(), *[
            np.arange(len(m["camera"])) % 8 == 3 for m in seq.meas[1:]
        ]])
        if seq.check.dtype != np.bool_ or not np.array_equal(seq.check, check):
            raise ValueError("Observation labels disagree with the capture split")
        if seq.source.shape != (seq.dyn_size + spec.neutral_count, 720, 720, 3) or seq.source.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB 720x720 dynamic frames followed by the neutral orbit")
        for image in seq.held[1:]:
            if image.dtype != np.uint8 or image.shape[1:] != (720, 720, 3):
                raise ValueError("Expected uint8 RGB 720x720 held frames")

        _finite("orbit extrinsics", seq.scene["W"], spec.neutral_count, 4, 4)
        _finite("orbit intrinsics", seq.scene["K"], spec.neutral_count, 3, 3)

        driver = resolve(raw["driver"])
        with np.load(driver, allow_pickle=False) as pose:
            e, g = pose["e"], pose["g"]
            if e.ndim != 2 or e.shape[1] not in (383, 583, 585, 587, 591, 595, 596):
                raise ValueError(f"Unsupported pose shape {e.shape}")
            _finite("expressions", e, n, e.shape[1])
            _finite("gaze", g, n, 2)
            W = _finite("camera extrinsics", pose["W"], n, 4, 4)
            K = _finite("camera intrinsics", pose["K"], n, 3, 3)
        torso = None
        if raw.get("torso"):
            torso = _finite("torso", np.load(resolve(raw["torso"]), allow_pickle=False), n, 6)
        original = resolve(raw["original_neutral"]) if raw.get("original_neutral") else None
        if original is not None and not original.is_file():
            raise FileNotFoundError(original)
        return cls(seq, driver, torso, e, g, W, K, original)

    def prediction_seeds(self, predictions=()) -> tuple[np.ndarray, np.ndarray]:
        """Use fitted GNM tracks for specified takes, preserving the flow reference driver."""
        if self.e.shape[1] != 383:
            raise ValueError("Registration needs a 383-D GNM driver")
        e, g = self.e.astype("f"), self.g.astype("f")
        segments = self.sequence.split.segments
        replaced = set()
        for take, path in predictions:
            index = int(take) - 1
            if not 0 <= index < len(segments) or index in replaced:
                raise ValueError(f"Invalid or duplicate prediction take: {take}")
            a, b = segments[index]
            with np.load(path, allow_pickle=False) as fit:
                for name, dst in (("expr", e), ("gaze_deg", g)):
                    if name not in fit or fit[name].dtype.kind != "f":
                        raise ValueError(f"Expected floating-point {name} in {path}")
                    dst[a:b] = _finite(name, fit[name].astype("f"), b - a, dst.shape[1])
            replaced.add(index)
        return e, g

    def summary(self) -> dict:
        seq = self.sequence
        return {
            "resolution": 720,
            "dynamic": seq.dyn_size,
            "held": seq.size - seq.dyn_size,
            "orbit": seq.split.neutral_count,
            "pose_width": self.e.shape[1],
            "tracked_torso": self.torso is not None,
            "regression_frames": int(seq.check.sum()) + len(seq.split.neutral_check),
            "fit_frames": int((~seq.check).sum()) + len(seq.split.neutral_train()),
            "segments": [list(r) for r in seq.ranges],
        }


def training_windows(seq: CaptureSequence, rng: np.random.Generator, window: int = 5) -> list[list[int]]:
    """One disjoint shuffled pass, preserving contiguous time only in dynamic clips."""
    if window < 1:
        raise ValueError("window must be positive")
    windows: list[list[int]] = []
    for start, end in seq.ranges:
        current: list[int] = []
        for i in range(start, end):
            if seq.check[i]:
                current = []
                continue
            if not current or len(current) >= window or i >= seq.dyn_size:
                current = []
                windows.append(current)
            current.append(i)
    windows.extend([int(seq.size + i)] for i in seq.split.neutral_train())
    rng.shuffle(windows)
    return windows

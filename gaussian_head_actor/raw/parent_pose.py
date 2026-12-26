"""Initialize material binding from this run's camera-conditioned prediction pass."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from ..volumetric.context import file_sha256
from .prediction import segments


def load_track(folder, name):
    """One prediction fit. A fit from before the resting correction still bends the neutral face."""
    path = Path(folder) / (name + ".npz")
    with np.load(path, allow_pickle=False) as track:
        if "rest_e" not in track:
            raise ValueError(f"{path} has no resting correction. "
                             "Run gaussian_head_actor.raw.prediction again with --only fit, then the later stages")
        return track["e"], track["g"], track["rest_e"]


def _track(folder, name, count):
    path = folder / (name + ".npz")
    e, g = (values.astype("f") for values in load_track(folder, name)[:2])
    if e.shape != (count, 383) or g.shape != (count, 2):
        raise ValueError(f"Invalid GNM prediction dimensions in {path}")
    if not np.isfinite(e).all() or not np.isfinite(g).all():
        raise ValueError(f"Nonfinite GNM predictions in {path}")
    return np.concatenate((e, g), 1)


def closed_upper(captures):
    """Validate the measured margin against its own prediction and observations."""
    root = Path(captures)
    with np.load(root / "tracks/closure.npz", allow_pickle=False) as data:
        for key, path in (("source", "tracks/stereo1.npz"), ("observation", "measure/held1.npz")):
            if data[key].shape != () or str(data[key]) != file_sha256(root / path):
                raise ValueError("Different blink measurements or prediction since the contact solve")
        upper = data["upper"]
    if (upper.shape != (200,) or upper.dtype != np.float32
            or not np.isfinite(upper).all() or np.max(abs(upper)) > 3.5):
        raise ValueError("Invalid measured blink")
    return upper


def motion_sources(captures):
    root = Path(captures)
    names = ["measure/observations.npz", "glr729_landmarks.npz"]
    names.extend(f"tracks/temporal{k}.npz" for k, _, _ in segments())
    return np.array([file_sha256(root / name) for name in names])


def moving_upper(captures):
    """An independent correction for each measured partial closure or wink."""
    with np.load(Path(captures) / "tracks/closure.npz", allow_pickle=False) as data:
        if not np.array_equal(data["motion_sources"], motion_sources(captures)):
            raise ValueError("Different measurements or GNM performance since aperture solve")
        rows, upper = data["frames"], data["moving"]
    if (rows.ndim != 1 or rows.dtype.kind != "i" or (np.diff(rows) <= 0).any()
            or (rows < 0).any() or (rows >= segments()[-1][2]).any()
            or upper.shape != (len(rows), 200) or upper.dtype != np.float32
            or not np.isfinite(upper).all() or (abs(upper) > 3.5).any()):
        raise ValueError("Invalid measured aperture")
    return rows, upper


def predicted_poses(captures, *, closure=False):
    """Return 1,152 moving rows, one pose per static study and all 81 gaze rows.

    Poses are produced by raw.prediction. Use the same deployed e and g as
    the downstream registration, with no time resampling or cross-take mixing.
    """
    folder = Path(captures) / "tracks"
    dynamic = np.concatenate([_track(folder, f"temporal{k}", b - a) for k, a, b in segments()])
    held = {k: _track(folder, f"stereo{k}", 1)[0] for k in (1, 2, 3)}
    if closure:
        held[1][:200] = closed_upper(captures)
        rows, upper = moving_upper(captures)
        dynamic[rows, :200] = upper
    held[4] = _track(folder, "stereo4", 81)
    return dynamic, held

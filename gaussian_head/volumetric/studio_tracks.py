"""Independent control scores and calibrated source cameras for the live studio."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .scores import Score, alma, closure, laugh_effort, play, rotate, sustained


def base() -> dict[str, float]:
    return {"yaw": 0.0, "pitch": 0.0, "zoom": 1.035}


@dataclass(frozen=True)
class Track:
    title: str
    count: int
    fps: float
    start: int = 0
    neutral: bool = False
    score: Score | None = None
    fixed: bool = False
    blink: bool = False
    hold_view: bool = False
    zoom: float = 1.035
    stereo: int | None = None

    @property
    def tracked(self) -> bool:
        return self.score is None

    @property
    def marks(self) -> list[int]:
        return list(self.score.parts.values()) if self.score else []

    def controls(self, i: int) -> dict[str, float]:
        if self.score is None:
            raise ValueError("Use fitted controls on a captured take")
        q = base()
        q["zoom"] = self.zoom
        q.update(self.score.seq[i])
        if self.fixed:
            q.update(yaw=0.0, pitch=0.0)
        return q


def independent(*, effort: bool = False) -> list[Track]:
    def track(title, score, **kw):
        return Track(title, len(score.seq), score.fps, score=score, **kw)

    study = alma(reversal="balanced")
    menu = [
        track("Control study", play()),
        track("Turntable", rotate(), zoom=1.0),
        track("ALMA study  ·  Moving", study, hold_view=True),
        track("ALMA study  ·  Fixed", study, hold_view=True, fixed=True),
        track("Jaw held open", sustained(), hold_view=True),
        track("Blink sweep", closure(), hold_view=True, blink=True),
    ]
    if effort:
        menu.append(track("Laugh effort", laugh_effort(), hold_view=True, zoom=0.74))
    return menu


def _array(data, key: str, shape: tuple[int, ...]):
    value = data[key]
    if value.shape != shape or value.dtype.kind not in "fi" or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite numeric {key} table of shape {shape}")
    return value.astype(np.float32, copy=False)


def _cameras(path: Path):
    with np.load(path, allow_pickle=False) as data:
        n = len(data["W"])
        W = _array(data, "W", (n, 4, 4))
        K = _array(data, "K", (n, 3, 3))
        if (K[:, (0, 1), (0, 1)] <= 0).any():
            raise ValueError("Expected positive focal lengths")
        return W, K


class Captures:
    """Registered source frames and pose tables. No fitted data enter manual controls."""

    def __init__(self, descriptor: str | Path):
        self.path = Path(descriptor).expanduser().resolve()
        data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        root = self.path.parent / Path(data.get("asset_root", ".")).expanduser()

        def path(key):
            return (root / Path(data[key]).expanduser()).resolve()

        self.images = np.load(path("training_frames"), mmap_mode="r", allow_pickle=False)
        shape = self.images.shape
        if (
            len(shape) != 4
            or shape[-1] != 3
            or shape[1] != shape[2]
            or not 1 <= shape[1] <= 4096
            or self.images.dtype != np.uint8
        ):
            raise ValueError("Expected uint8 RGB frames with shape (frames, side, side, 3)")
        self.side = shape[1]
        fps = float(data.get("fps", 24))
        if not 0 < fps <= 240:
            raise ValueError("Invalid capture frame rate")
        self.tracks: list[Track] = []
        self.held: list[tuple[np.ndarray, np.ndarray]] = []
        self.held_frames: list[np.ndarray | None] = []
        self.orbit_sources: list[tuple[str, int]] = []
        takes = data.get("takes", [])
        end = 0
        if takes:
            driver = path("driver")
            self.W, self.K = _cameras(driver)
            n = len(self.W)
            with np.load(driver, allow_pickle=False) as f:
                e = f["e"]
                if e.ndim != 2 or e.shape[1] not in (383, 583, 585, 587, 591, 595, 596):
                    raise ValueError("Unsupported expression width")
                self.e = _array({"e": e}, "e", (n, e.shape[1]))
                self.g = _array(f, "g", (n, 2))
            self.torso = None
            if data.get("torso"):
                x = np.load(path("torso"), allow_pickle=False)
                self.torso = _array({"torso": x}, "torso", (n, 6))
            for i, entry in enumerate(takes):
                start, count = entry["start"], entry["count"]
                if (
                    type(start) is not int
                    or type(count) is not int
                    or count < 1
                    or start < end
                    or start + count > min(len(self.images), n)
                ):
                    raise ValueError(f"Invalid or overlapping range for take {i + 1}")
                end = start + count
                self.tracks.append(Track(str(entry.get("name", f"Take {i + 1}")), count, fps, start))
        if data.get("orbit_start") is not None:
            start = data["orbit_start"]
            self.orbit_w, self.orbit_k = _cameras(path("scene_npz"))
            count = len(self.orbit_w)
            if type(start) is not int or start < end or count < 1 or start + count > len(self.images):
                raise ValueError("Neutral orbit is out of range or overlaps a captured take")
            self.tracks.append(Track("Neutral orbit", count, fps, start, neutral=True))
            with np.load(path("scene_npz"), allow_pickle=False) as scene:
                if "names" in scene and scene["names"].shape == (count,):
                    names = [re.fullmatch(r"(v?)([0-9]{4})\.bmp", str(x)) for x in scene["names"]]
                    if all(names):
                        self.orbit_sources = [
                            ("vertical" if m[1] else "horizontal", int(m[2])) for m in names
                        ]
        # The driver appends registered stereo rows after the dynamic takes.
        # These are sampled views, with their own source indices and no clock.
        for group, filename in enumerate(data.get("held_mattes", [])):
            if not takes:
                raise ValueError("Stereo views require the preceding dynamic take ranges")
            matte = np.load(root / Path(filename).expanduser(), mmap_mode="r", allow_pickle=False)
            with np.load(path("measure_dir") / f"held{group + 1}.npz", allow_pickle=False) as f:
                selected = f["index"]
                video = f["frame"] if "frame" in f else None
            if (
                matte.shape[1:] != self.images.shape[1:]
                or matte.dtype != np.uint8
                or selected.ndim != 1
                or selected.dtype.kind not in "iu"
                or not selected.size
                or selected.min() < 0
                or selected.max() >= len(matte)
                or np.unique(selected).size != selected.size
                or end + selected.size > len(self.e)
            ):
                raise ValueError(f"Invalid stereo registration for group {group + 1}")
            self.held.append((matte, selected))
            if video is not None and (
                video.shape != selected.shape or video.dtype.kind not in "iu" or video.min() < 0
            ):
                raise ValueError("Invalid stereo video frame numbers")
            self.held_frames.append(video)
            self.tracks.append(Track(f"Stereo views  ·  {group + 1}", len(selected), fps, end, stereo=group))
            end += len(selected)
        if self.held and end != len(self.e):
            raise ValueError("Stereo registration does not cover the trailing driver rows")
        if not self.tracks:
            raise ValueError("Supply takes or orbit_start in the track descriptor")

    def source_index(self, track: Track, i: int) -> int:
        if track.stereo is not None:
            return int(self.held[track.stereo][1][i])
        return track.start + i

    def source_video(self, track: Track, i: int) -> tuple[str, int] | None:
        """Map a registered preview to the original shot, never to an array offset."""
        if not track.tracked or not 0 <= i < track.count:
            raise ValueError("Invalid capture track or frame")
        if track.neutral:
            return self.orbit_sources[i] if self.orbit_sources else None
        if track.stereo is not None:
            video = self.held_frames[track.stereo]
            return (f"held-{track.stereo + 1}", int(video[i])) if video is not None else None
        return track.title, i

    def source(self, track: Track, i: int) -> np.ndarray:
        frames = self.images if track.stereo is None else self.held[track.stereo][0]
        return frames[self.source_index(track, i)]

    def pose(self, track: Track, i: int):
        """Return the fitted pose and camera, without reading the corresponding image."""
        if not track.tracked or not 0 <= i < track.count:
            raise ValueError("Invalid capture track or frame")
        if track.neutral:
            return (np.zeros(383, "f"), np.zeros(2, "f"), self.orbit_w[i], self.orbit_k[i], None)
        j = track.start + i
        return (self.e[j], self.g[j], self.W[j], self.K[j], None if self.torso is None else self.torso[j])


def difference(a: np.ndarray, b: np.ndarray, gain: int) -> np.ndarray:
    if a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("Expected matching uint8 images")
    return np.clip(np.abs(a.astype(np.int16) - b) * gain, 0, 255).astype(np.uint8)

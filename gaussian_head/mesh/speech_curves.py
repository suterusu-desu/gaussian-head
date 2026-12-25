# SPDX-License-Identifier: MIT
"""Offline bridge from Audio2Face-3D style blendshape curves to GNM channels.

Reads the time series that NVIDIA's Audio2Face-3D client and Omniverse tools
write, or any ARKit-named table, and returns weights for the head's 68 OpenXR
expression channels plus eye rotations. It does not talk to a service, run a
network or ship curves. Nothing here is meant for realtime use.

The CSV and per-frame layouts match NVIDIA's public sample client. The
``facsNames`` / ``weightMat`` layout of the Omniverse exporter is read as
described by its users and has not been checked against a real export.

Sides are the person's own. Channels that the head cannot reproduce are named
in the report instead of being dropped silently.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

MAX_BYTES = 256 * 1024 * 1024
MAX_FRAMES = 600_000


def _pair(source, target):
    return {
        source + "Left": ((target + "_l", 1.0),),
        source + "Right": ((target + "_r", 1.0),),
    }


def _both(target, *ends):
    return tuple((f"{target}_{end}", 1.0) for end in ends or ("l", "r"))


# ARKit's own names, first letter lower case.
ARKIT = {
    **_pair("eyeBlink", "eyes_closed"),
    **_pair("eyeSquint", "lid_tightener"),
    **_pair("eyeWide", "upper_lid_raiser"),
    **_pair("eyeLookUp", "eyes_look_up"),
    **_pair("eyeLookDown", "eyes_look_down"),
    "eyeLookInLeft": (("eyes_look_right_l", 1.0),),
    "eyeLookOutLeft": (("eyes_look_left_l", 1.0),),
    "eyeLookInRight": (("eyes_look_left_r", 1.0),),
    "eyeLookOutRight": (("eyes_look_right_r", 1.0),),
    "jawForward": (("jaw_thrust", 1.0),),
    "jawLeft": (("jaw_sideways_left", 1.0),),
    "jawRight": (("jaw_sideways_right", 1.0),),
    "jawOpen": (("jaw_drop", 1.0),),
    "mouthClose": (("lips_toward", 1.0),),
    "mouthFunnel": _both("lip_funneler", "lb", "lt", "rb", "rt"),
    "mouthPucker": _both("lip_pucker"),
    "mouthLeft": (("mouth_left", 1.0),),
    "mouthRight": (("mouth_right", 1.0),),
    **_pair("mouthSmile", "lip_corner_puller"),
    **_pair("mouthFrown", "lip_corner_depressor"),
    **_pair("mouthDimple", "dimpler"),
    **_pair("mouthStretch", "lip_stretcher"),
    "mouthRollLower": _both("lip_suck", "lb", "rb"),
    "mouthRollUpper": _both("lip_suck", "lt", "rt"),
    "mouthShrugLower": (("chin_raiser_b", 1.0),),
    "mouthShrugUpper": (("chin_raiser_t", 1.0),),
    **_pair("mouthPress", "lip_pressor"),
    **_pair("mouthLowerDown", "lower_lip_depressor"),
    **_pair("mouthUpperUp", "upper_lip_raiser"),
    **_pair("browDown", "brow_lowerer"),
    "browInnerUp": _both("inner_brow_raiser"),
    **_pair("browOuterUp", "outer_brow_raiser"),
    "cheekPuff": _both("cheek_puff"),
    **_pair("cheekSquint", "cheek_raiser"),
    **_pair("noseSneer", "nose_wrinkler"),
    "tongueOut": (("tongue_out", 1.0),),
}

# The head has five whole-tongue channels. A tip or a roll moves less of it.
TONGUE = {
    "tongueUp": (("tongue_up", 1.0),),
    "tongueDown": (("tongue_down", 1.0),),
    "tongueLeft": (("tongue_left", 1.0),),
    "tongueRight": (("tongue_right", 1.0),),
    "tongueTipUp": (("tongue_up", 0.6),),
    "tongueTipDown": (("tongue_down", 0.6),),
    "tongueTipLeft": (("tongue_left", 0.6),),
    "tongueTipRight": (("tongue_right", 0.6),),
    "tongueRollUp": (("tongue_up", 0.35),),
    "tongueRollDown": (("tongue_down", 0.35),),
    "tongueStretch": (("tongue_out", 0.4),),
    "tongueIn": (("tongue_out", -1.0),),
    "tongueRollLeft": (),
    "tongueRollRight": (),
    "tongueWide": (),
    "tongueNarrow": (),
}
POSE = {"headRoll": (), "headPitch": (), "headYaw": ()}
SOURCES = {**ARKIT, **TONGUE, **POSE}

CHANNELS = tuple(dict.fromkeys(name for row in SOURCES.values() for name, _ in row))
# A closure lost between two output frames is visible, so peaks are kept.
CONTACTS = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "mouthClose",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthRollLower",
    "mouthRollUpper",
)


@dataclass(frozen=True)
class Curves:
    """times [T] in seconds, increasing. weights [T, N] as exported."""

    times: np.ndarray
    names: tuple[str, ...]
    weights: np.ndarray

    def __post_init__(self):
        times = np.asarray(self.times, float)
        weights = np.asarray(self.weights, float)
        if times.ndim != 1 or weights.shape != (len(times), len(self.names)):
            raise ValueError("Curve times, names and weights disagree in size")
        if not 0 < len(times) <= MAX_FRAMES:
            raise ValueError("Expected between one frame and the frame limit")
        if not np.isfinite(times).all() or not np.isfinite(weights).all():
            raise ValueError("Curves contain values that are not finite")
        if (np.diff(times) <= 0).any():
            raise ValueError("Curve times must increase")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "weights", weights)

    @property
    def fps(self):
        if len(self.times) < 2:
            return None
        return float(1 / np.median(np.diff(self.times)))


def canonical(name):
    """Common spelling of one ARKit or Audio2Face-3D shape name."""
    text = str(name).strip().rsplit(".", 1)[-1]
    text = re.sub(r"[_\s-]L$", "Left", text)
    text = re.sub(r"[_\s-]R$", "Right", text)
    parts = [p for p in re.split(r"[_\s-]+", text) if p]
    if not parts:
        raise ValueError("Empty blendshape name")
    text = parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])
    return text[:1].lower() + text[1:]


def _named(names):
    result = tuple(canonical(name) for name in names)
    unknown = sorted(set(result) - set(SOURCES))
    if unknown:
        raise ValueError(f"Unknown blendshape names: {', '.join(unknown[:8])}")
    if len(set(result)) != len(result):
        raise ValueError("A blendshape appears more than once")
    return result


def _number(text, where):
    try:
        return float(text)
    except (TypeError, ValueError):
        raise ValueError(f"Expected a number in {where}") from None


def _read_csv(text):
    rows = list(csv.reader(text.splitlines()))
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise ValueError("Expected a header and at least one frame")
    header = [cell.strip() for cell in rows[0]]
    clock = [k for k, c in enumerate(header) if c.lower() in ("timecode", "time")]
    if len(clock) != 1:
        raise ValueError("Expected one timeCode column")
    prefixed = [k for k, c in enumerate(header) if c.startswith("blendShapes.")]
    columns = prefixed or [
        # An unnamed first column is the row index that pandas writes.
        k
        for k, c in enumerate(header)
        if k != clock[0] and c and not c.lower().startswith("unnamed")
    ]
    if any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("Rows disagree with the header")
    names = _named(header[k] for k in columns)
    table = [
        [_number(row[k], f"row {i + 2}") for k in (clock[0], *columns)]
        for i, row in enumerate(rows[1:])
    ]
    table = np.asarray(table, float)
    return Curves(table[:, 0], names, table[:, 1:])


def _read_json(text):
    data = json.loads(text)
    if isinstance(data, dict) and "weightMat" in data:
        names = _named(data.get("facsNames", ()))
        fps = _number(data.get("exportFps"), "exportFps")
        if not fps > 0:
            raise ValueError("Expected a positive exportFps")
        weights = np.asarray(data["weightMat"], float)
        if weights.ndim != 2 or data.get("numFrames", len(weights)) != len(weights):
            raise ValueError("weightMat disagrees with numFrames")
        return Curves(np.arange(len(weights)) / fps, names, weights)
    frames = data.get("frames") if isinstance(data, dict) else data
    if not isinstance(frames, list) or not frames:
        raise ValueError("Unrecognised curve file")
    try:
        keys = tuple(frames[0]["blendShapes"])
        if any(tuple(sorted(f["blendShapes"])) != tuple(sorted(keys)) for f in frames):
            raise ValueError("Frames hold different blendshapes")
        times = [_number(f["timeCode"], "timeCode") for f in frames]
        table = [[_number(f["blendShapes"][k], k) for k in keys] for f in frames]
    except (KeyError, TypeError):
        raise ValueError("Unrecognised curve frame") from None
    return Curves(np.asarray(times), _named(keys), np.asarray(table, float))


def read_curves(path):
    """Load a client CSV, an Omniverse JSON export or a list of JSON frames."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Curve file is larger than the limit")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".csv":
        return _read_csv(text)
    if path.suffix.lower() == ".json":
        return _read_json(text)
    raise ValueError("Expected a .csv or .json curve file")


def limit(curves, *, below=-0.05, above=2.0):
    """Clamp to [0, 1]. Refuse values too far out to be a gain overshoot.

    The exporters apply gains above one and can skip their own clamp, so mild
    overshoot is normal. Anything further means a wrong file or unit.
    """
    low, high = curves.weights.min(0), curves.weights.max(0)
    if low.min() < below or high.max() > above:
        k = int(np.argmin(low) if low.min() < below else np.argmax(high))
        raise ValueError(f"{curves.names[k]} is outside any plausible weight range")
    report = {
        name: [float(a), float(b)]
        for name, a, b in zip(curves.names, low, high, strict=True)
        if a < 0 or b > 1
    }
    return replace(curves, weights=curves.weights.clip(0, 1)), report


def resample(curves, fps, *, start=None, end=None):
    """Monotone interpolation onto an even frame clock, keeping contact peaks."""
    if not np.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError("Expected a positive frame rate")
    t, w = curves.times, curves.weights
    start = t[0] if start is None else float(start)
    end = t[-1] if end is None else float(end)
    if end < start:
        raise ValueError("The clip ends before it starts")
    count = int(np.floor((end - start) * fps + 1e-6)) + 1
    if count > MAX_FRAMES:
        raise ValueError("Too many output frames")
    clock = start + np.arange(count) / fps
    if len(t) == 1:
        return Curves(clock, curves.names, np.repeat(w, count, axis=0))
    inside = clock.clip(t[0], t[-1])
    value = PchipInterpolator(t, w, axis=0)(inside)
    for name in CONTACTS:
        if name not in curves.names:
            continue
        k = curves.names.index(name)
        slot = np.round((t - start) * fps).astype(int)
        good = (slot >= 0) & (slot < count)
        np.maximum.at(value[:, k], slot[good], w[good, k])
    return Curves(clock, curves.names, value)


@dataclass(frozen=True)
class Performance:
    """GNM channel weights [T, C] in [0, 1] and eye rotations in degrees.

    gaze [T, 2, 2]: left then right eye, yaw toward the person's left, pitch up.
    """

    times: np.ndarray
    channels: tuple[str, ...]
    weights: np.ndarray
    gaze: np.ndarray
    report: dict

    def frame(self, index):
        """Channel dictionary accepted by HeadRig.control."""
        row = self.weights[index]
        return {n: float(v) for n, v in zip(self.channels, row, strict=True) if v > 0}

    def matrix(self, names):
        """Weights ordered for a rig's own channel list."""
        order = {name: k for k, name in enumerate(names)}
        missing = [name for name in self.channels if name not in order]
        if missing:
            raise ValueError(f"The rig lacks channels: {', '.join(missing[:8])}")
        result = np.zeros((len(self.times), len(names)), np.float32)
        result[:, [order[name] for name in self.channels]] = self.weights
        return result

    def save(self, path):
        np.savez_compressed(
            path,
            times=self.times,
            channels=np.asarray(self.channels),
            weights=self.weights.astype("f4"),
            gaze_deg=self.gaze.astype("f4"),
        )


def to_gnm(curves, *, jaw=1.0, gaze_deg=(30.0, 25.0), tongue_floor=0.2):
    """Map ARKit-named curves onto the head's channels.

    jaw: gain on jaw opening. gaze_deg: rotation at full look, across and up.
    tongue_floor: share of tongue raise that fits behind closed teeth.

    `mouthClose` cancels jaw opening, so it can close what the jaw has opened
    and no more. The head's `lips_toward` has that same unit: equal weights of
    the two hold the lips together. The tongue only rises or leaves the mouth
    into the room that the jaw gives it.
    """
    if not np.isfinite(jaw) or not 0 <= jaw <= 1.5:
        raise ValueError("Expected a jaw gain between 0 and 1.5")
    if not 0 <= tongue_floor <= 1:
        raise ValueError("Expected a tongue floor between 0 and 1")
    unknown = set(curves.names) - set(SOURCES)
    if unknown:
        raise ValueError(f"Unknown blendshape names: {', '.join(sorted(unknown)[:8])}")
    curves, overshoot = limit(curves)
    total = np.zeros((len(curves.times), len(CHANNELS)))
    at = {name: k for k, name in enumerate(CHANNELS)}
    lost = {}
    for k, name in enumerate(curves.names):
        value = curves.weights[:, k]
        if not SOURCES[name] and value.max() > 0.01:
            lost[name] = float(value.max())
        for target, gain in SOURCES[name]:
            total[:, at[target]] += gain * value
    total[:, at["jaw_drop"]] *= jaw
    total = total.clip(0, 1)
    limited = {}

    def hold(name, bound):
        value = total[:, at[name]]
        cut = float((value - bound).max())
        if cut > 1e-6:
            limited[name] = cut
        np.minimum(value, bound, out=value)

    room = total[:, at["jaw_drop"]].copy()
    hold("lips_toward", room)
    opened = room - total[:, at["lips_toward"]]
    hold("tongue_up", np.minimum(1, tongue_floor + (1 - tongue_floor) * room * 2))
    hold("tongue_out", np.minimum(1, 3 * opened))
    for side in ("l", "r"):
        hold("upper_lid_raiser_" + side, 1 - total[:, at["eyes_closed_" + side]])
    gaze = np.zeros((len(total), 2, 2))
    for k, side in enumerate(("l", "r")):
        for axis, plus, minus in ((0, "left", "right"), (1, "up", "down")):
            swing = total[:, at[f"eyes_look_{plus}_{side}"]]
            swing = swing - total[:, at[f"eyes_look_{minus}_{side}"]]
            gaze[:, k, axis] = gaze_deg[axis] * swing
    report = {
        "frames": len(total),
        "fps": curves.fps,
        "clamped": overshoot,
        "limited": limited,
        "not_reproduced": lost,
        "absent": sorted(set(ARKIT) - set(curves.names)),
    }
    return Performance(curves.times, CHANNELS, total, gaze, report)

"""Character-agnostic semantic facial controller, studio presets, and verification scores.

Provides 24 calibrated facial channels + 4 paired controls, C1 Hermite curve interpolation,
decoupled frontalis brow vs blink, nonlinear mid-blink lower-lid coupling, 9 interactive
studio presets, and 5 built-in verification motion scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Canonical 24 semantic channels: (name, min_val, max_val, group, label).
CHANNEL_SPECS: tuple[tuple[str, float, float, str, str], ...] = (
    ("blink", 0.0, 1.0, "eyes", "Blink Both"),
    ("blink_l", 0.0, 1.0, "eyes", "Blink Left"),
    ("blink_r", 0.0, 1.0, "eyes", "Blink Right"),
    ("squint", 0.0, 1.0, "eyes", "Squint"),
    ("wide", 0.0, 1.0, "eyes", "Eyes Wide"),
    ("gaze_x", -30.0, 30.0, "eyes", "Gaze Horizontal (deg)"),
    ("gaze_y", -22.0, 22.0, "eyes", "Gaze Vertical (deg)"),
    ("brow", 0.0, 1.0, "face", "Brow Raise"),
    ("brow_in", 0.0, 1.0, "face", "Inner Brow Raise"),
    ("brow_out", 0.0, 1.0, "face", "Outer Brow Raise"),
    ("frown", 0.0, 1.0, "face", "Brow Furrow"),
    ("nose", 0.0, 1.0, "face", "Nose Wrinkle"),
    ("cheek", 0.0, 1.0, "face", "Cheek Raise"),
    ("smile", 0.0, 1.0, "mouth", "Smile Both"),
    ("smile_l", 0.0, 1.0, "mouth", "Smile Left"),
    ("smile_r", 0.0, 1.0, "mouth", "Smile Right"),
    ("smirk", -1.0, 1.0, "mouth", "Smirk L/R"),
    ("jaw", 0.0, 1.0, "mouth", "Jaw Open"),
    ("open", 0.0, 1.0, "mouth", "Mouth Open"),
    ("pucker", 0.0, 1.0, "mouth", "Lip Pucker"),
    ("funnel", 0.0, 1.0, "mouth", "Lip Funnel"),
    ("purse", 0.0, 1.0, "mouth", "Lip Purse"),
    ("frown_m", 0.0, 1.0, "mouth", "Mouth Frown"),
    ("stretch", 0.0, 1.0, "mouth", "Lip Stretch"),
)

CHANNELS: dict[str, tuple[float, float]] = {
    name: (lo, hi) for name, lo, hi, _, _ in CHANNEL_SPECS
}

PAIRED_CONTROLS: dict[str, tuple[str, str]] = {
    "blink_both": ("blink_l", "blink_r"),
    "smile_both": ("smile_l", "smile_r"),
    "brow_all": ("brow_in", "brow_out"),
    "gaze": ("gaze_x", "gaze_y"),
}

# 9 studio pose presets covering rest, blinks, brows, gaze, smile, speech, and full jaw open.
PRESETS: dict[str, dict[str, float]] = {
    "Neutral": {},
    "Blink": {"blink": 1.0},
    "Wink L": {"blink_l": 1.0, "cheek": 0.35},
    "Brow Raise": {"brow": 0.9, "wide": 0.25},
    "Furrow": {"frown": 0.85, "squint": 0.35},
    "Smile": {"smile": 0.9, "cheek": 0.55, "squint": 0.25},
    "Open Jaw": {"jaw": 0.85, "open": 0.65},
    "Pucker": {"pucker": 0.85, "funnel": 0.30},
    "Side Glance": {"gaze_x": 24.0, "gaze_y": -6.0, "smirk": 0.35},
}

SCORES: tuple[str, ...] = (
    "control_study",
    "turntable",
    "alma_study",
    "sustained_jaw_reversal",
    "blink_sweep",
)


def hermite(t: float) -> float:
    """C1 smoothstep Hermite curve in [0, 1]."""
    u = max(0.0, min(1.0, float(t)))
    return u * u * (3.0 - 2.0 * u)


def pulse(t: float, t0: float, t1: float, hold: float = 0.0) -> float:
    """Smooth symmetric C1 pulse rising at t0, holding, and returning at t1."""
    if t <= t0 or t >= t1:
        return 0.0
    span = t1 - t0
    rise = max(0.5 * (span - hold), 1e-6)
    if t < t0 + rise:
        return hermite((t - t0) / rise)
    if t > t1 - rise:
        return hermite((t1 - t) / rise)
    return 1.0


def validate_channels(values: dict[str, float]) -> dict[str, float]:
    """Validate and clamp channel values; reject unknown channels and non-finite inputs."""
    cleaned: dict[str, float] = {}
    for key, raw in values.items():
        if key not in CHANNELS:
            raise ValueError(f"Unknown facial control channel: {key!r}")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for channel {key!r}: {raw!r}")
        lo, hi = CHANNELS[key]
        cleaned[key] = max(lo, min(hi, val))
    return cleaned


def preset_channels(name: str) -> dict[str, float]:
    """Return a validated copy of a named studio preset."""
    if name not in PRESETS:
        raise ValueError(f"Unknown studio preset {name!r}; expected one of {sorted(PRESETS)}")
    return validate_channels(PRESETS[name])


def lower_lid_blink_curve(blink: float) -> float:
    """Nonlinear lower-lid rise during mid-blink (peaks gently without eyeball bulge)."""
    b = max(0.0, min(1.0, float(blink)))
    return 0.28 * (b ** 1.4) + 0.12 * math.sin(math.pi * b)


@dataclass
class SemanticController:
    """Maps 24 semantic channels into rig expression vectors and 2D eye gaze angles.

    Supports either a loaded calibrated action dictionary (mapping channel names to
    (E,) basis vectors from a private project's controls.npz) or a synthetic basis
    for CPU testing.
    """

    expr_dim: int
    action_basis: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        validated: dict[str, np.ndarray] = {}
        for name, vec in self.action_basis.items():
            arr = np.asarray(vec, dtype=np.float64)
            if arr.shape != (self.expr_dim,):
                raise ValueError(
                    f"Action basis '{name}' must have shape ({self.expr_dim},), got {arr.shape}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Action basis '{name}' contains non-finite values")
            validated[name] = arr
        self.action_basis = validated

    def evaluate(self, values: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (expression_vector[E], gaze_deg[2]) with decoupled brow/blink semantics."""
        ch = validate_channels(values or {})
        e = np.zeros(self.expr_dim, dtype=np.float64)

        # Resolve paired blink & smile channels cleanly without double-counting.
        blink_l = max(ch.get("blink", 0.0), ch.get("blink_l", 0.0))
        blink_r = max(ch.get("blink", 0.0), ch.get("blink_r", 0.0))
        smile_l = max(ch.get("smile", 0.0), ch.get("smile_l", 0.0), max(0.0, ch.get("smirk", 0.0)))
        smile_r = max(ch.get("smile", 0.0), ch.get("smile_r", 0.0), max(0.0, -ch.get("smirk", 0.0)))

        # Decouple frontalis brow raise from blink so blinking does not drag the forehead.
        brow_in = max(ch.get("brow", 0.0), ch.get("brow_in", 0.0))
        brow_out = max(ch.get("brow", 0.0), ch.get("brow_out", 0.0))

        resolved: dict[str, float] = {
            **ch,
            "blink_l": blink_l,
            "blink_r": blink_r,
            "smile_l": smile_l,
            "smile_r": smile_r,
            "brow_in": brow_in,
            "brow_out": brow_out,
        }
        # Avoid applying both 'blink' and 'blink_l'/'blink_r' if per-side bases exist.
        if "blink_l" in self.action_basis and "blink_r" in self.action_basis:
            resolved.pop("blink", None)
        if "smile_l" in self.action_basis and "smile_r" in self.action_basis:
            resolved.pop("smile", None)
        if "brow_in" in self.action_basis and "brow_out" in self.action_basis:
            resolved.pop("brow", None)

        for key, weight in resolved.items():
            if weight == 0.0 or key in ("gaze_x", "gaze_y"):
                continue
            basis = self.action_basis.get(key)
            if basis is not None:
                e += weight * basis

        gaze = np.array([ch.get("gaze_x", 0.0), ch.get("gaze_y", 0.0)], dtype=np.float64)
        return e, gaze

    @classmethod
    def from_npz(cls, path: Any, expr_dim: int = 383) -> "SemanticController":
        """Load calibrated action basis vectors from a project actions.npz file."""
        data = np.load(path)
        basis: dict[str, np.ndarray] = {}
        for name in CHANNELS:
            if name in data.files:
                arr = np.asarray(data[name], dtype=np.float64)
                if arr.shape == (expr_dim,):
                    basis[name] = arr
        return cls(expr_dim=expr_dim, action_basis=basis)


@dataclass(frozen=True)
class ScoreFrame:
    """Single frame of a character-agnostic verification or showcase score."""

    frame_index: int
    time_s: float
    chapter: str
    yaw_deg: float
    pitch_deg: float
    channels: dict[str, float]


def build_score(name: str, *, fps: int = 30) -> list[ScoreFrame]:
    """Generate a deterministic, character-agnostic verification score at native fps."""
    if name not in SCORES:
        raise ValueError(f"Unknown score {name!r}; expected one of {SCORES}")
    if fps <= 0:
        raise ValueError("fps must be positive")

    frames: list[ScoreFrame] = []
    if name == "blink_sweep":
        total = max(int(round(2.0 * fps)), 10)
        for i in range(total):
            t = i / max(total - 1, 1)
            b = pulse(t, 0.15, 0.85, hold=0.15)
            frames.append(
                ScoreFrame(
                    frame_index=i,
                    time_s=i / fps,
                    chapter="blink_sweep",
                    yaw_deg=0.0,
                    pitch_deg=0.0,
                    channels=validate_channels({"blink": b}),
                )
            )
        return frames

    if name == "turntable":
        total = max(int(round(6.0 * fps)), 24)
        for i in range(total):
            t = i / max(total - 1, 1)
            yaw = 35.0 * math.sin(2.0 * math.pi * t)
            pitch = 8.0 * math.sin(4.0 * math.pi * t)
            blink = pulse(t, 0.35, 0.45) + pulse(t, 0.78, 0.88)
            frames.append(
                ScoreFrame(
                    frame_index=i,
                    time_s=i / fps,
                    chapter="turntable",
                    yaw_deg=yaw,
                    pitch_deg=pitch,
                    channels=validate_channels({"blink": min(1.0, blink)}),
                )
            )
        return frames

    if name == "sustained_jaw_reversal":
        total = max(int(round(4.0 * fps)), 20)
        for i in range(total):
            t = i / max(total - 1, 1)
            jaw = pulse(t, 0.10, 0.90, hold=0.35)
            smile = 0.45 * pulse(t, 0.25, 0.75, hold=0.15)
            frames.append(
                ScoreFrame(
                    frame_index=i,
                    time_s=i / fps,
                    chapter="jaw_reversal",
                    yaw_deg=18.0 * math.sin(math.pi * t),
                    pitch_deg=0.0,
                    channels=validate_channels({"jaw": jaw, "open": 0.75 * jaw, "smile": smile}),
                )
            )
        return frames

    if name == "alma_study":
        # Full-face living portrait cadence: gaze darts, natural blinks, brow lift, smile, speech.
        total = max(int(round(8.0 * fps)), 32)
        for i in range(total):
            t = i / max(total - 1, 1)
            yaw = 24.0 * math.sin(2.0 * math.pi * t)
            pitch = 5.0 * math.cos(2.0 * math.pi * t)
            blink = min(1.0, pulse(t, 0.14, 0.22) + pulse(t, 0.62, 0.70))
            brow = 0.75 * pulse(t, 0.24, 0.46, hold=0.06)
            smile = 0.85 * pulse(t, 0.44, 0.76, hold=0.10)
            jaw = 0.55 * pulse(t, 0.70, 0.94, hold=0.06)
            gaze_x = 18.0 * math.sin(3.0 * math.pi * t)
            gaze_y = -6.0 * math.sin(2.0 * math.pi * t)
            ch = validate_channels(
                {
                    "blink": blink,
                    "brow": brow,
                    "smile": smile,
                    "cheek": 0.5 * smile,
                    "jaw": jaw,
                    "open": 0.6 * jaw,
                    "gaze_x": gaze_x,
                    "gaze_y": gaze_y,
                }
            )
            chapter = (
                "gaze_blink"
                if t < 0.25
                else "brow_lift"
                if t < 0.46
                else "smile_cheek"
                if t < 0.72
                else "jaw_speech"
            )
            frames.append(ScoreFrame(i, i / fps, chapter, yaw, pitch, ch))
        return frames

    # Default: control_study — isolated chapter per anatomical muscle group on fixed camera.
    chapters: list[tuple[str, dict[str, float]]] = [
        ("blink", {"blink": 1.0}),
        ("wink_left", {"blink_l": 1.0, "cheek": 0.3}),
        ("brow_raise", {"brow": 0.95}),
        ("furrow_squint", {"frown": 0.85, "squint": 0.5}),
        ("gaze_sweep", {"gaze_x": 25.0, "gaze_y": -8.0}),
        ("smile", {"smile": 0.95, "cheek": 0.55}),
        ("jaw_open", {"jaw": 0.90, "open": 0.70}),
        ("pucker_funnel", {"pucker": 0.85, "funnel": 0.4}),
    ]
    per_chapter = max(int(round(1.5 * fps)), 8)
    idx = 0
    for chap, peak in chapters:
        for k in range(per_chapter):
            u = k / max(per_chapter - 1, 1)
            env = pulse(u, 0.08, 0.92, hold=0.22)
            scaled = {name: val * env for name, val in peak.items()}
            frames.append(
                ScoreFrame(
                    frame_index=idx,
                    time_s=idx / fps,
                    chapter=chap,
                    yaw_deg=0.0,
                    pitch_deg=0.0,
                    channels=validate_channels(scaled),
                )
            )
            idx += 1
    return frames

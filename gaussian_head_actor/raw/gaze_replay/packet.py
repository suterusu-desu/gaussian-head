# SPDX-License-Identifier: MIT
"""Self-contained motion sidecar. No footage, driver writes, or appearance data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...volumetric.blink_response import stroke
from ...volumetric.context import AssetContext
from ...volumetric.sourceclock import Shot, clock, interpolate
from ...volumetric.train.capture import RegisteredCapture
from .camera import gaps
from .observe import digest, load_observations, write_archive
from .solve import solve

FORMAT = "source-driven-gaze-v1"


def _signature(ctx):
    if ctx.rest_mesh is None or ctx.actions is None:
        raise ValueError("Requires the fitted rest mesh and calibrated actions")
    return {"subject_hash": digest(ctx.resolve_subject()), "actions_hash": digest(ctx.actions),
                "mesh_hash": digest(ctx.rest_mesh), "rig_hash": digest(ctx.resolve_gnm_model())}


def _changes(row, check):
    return np.concatenate([np.arange(a + 1, b) for a, b in gaps(row, check)])


def _commands(actions, closure):
    if (not actions.get("frontalis", False) or "quiet_brow" not in actions
            or not actions.get("blink_response", False)):
        raise ValueError("First enable the actor's independent blink response with --blink")
    values = stroke(actions)
    # GNM orders anatomical right then left. The controller uses left then right.
    return np.interp(closure[:, ::-1], values, np.linspace(0.0, 1.0, len(values))).astype("f")


def _array(data, name, *shape):
    value = data[name]
    if value.shape != shape or value.dtype.kind != "f" or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return value


def _camera(w):
    r = w[:, :3, :3]
    if (not np.allclose(w[:, 3], [0, 0, 0, 1]) or (w[:, 2, 3] <= 0).any()
            or not np.allclose(r @ r.swapaxes(1, 2), np.eye(3), atol=0.001)
            or not np.allclose(np.linalg.det(r), 1.0, atol=0.001)):
        raise ValueError("Invalid gaze camera transform")
    return w


@dataclass(frozen=True)
class Replay:
    baseline: Shot
    changed: np.ndarray
    upper: np.ndarray
    gaze: np.ndarray
    camera: np.ndarray
    blink: np.ndarray

    def packet(self, i):
        """Return the usual e, g, W, K, torso arguments for a single source frame."""
        base = self.baseline
        if not 0 <= i < len(base):
            raise IndexError(i)
        e, g, w = base.e[i], base.g[i], base.W[i]
        j = np.searchsorted(self.changed, i)
        if j < len(self.changed) and self.changed[j] == i:
            # Independent brow drive stays on the original track. Extra muscle
            # commands are zero except for the measured left/right blink phase.
            packet = np.zeros(595, dtype="f")
            packet[:200] = self.upper[j]
            packet[200:383] = e[200:]
            packet[383:583] = e[:200]
            packet[591:593] = self.blink[j]
            e, g, w = packet, self.gaze[j], self.camera[j]
        return e, g, w, base.K[i], base.torso[i]


def _decode(data, signature):
    for key, expected in {"format": FORMAT, **signature}.items():
        if not np.array_equal(data[key], expected):
            raise ValueError(f"Wrong gaze replay or actor ({key})")
    row, check = data["rows"], data["reserved"]
    changed = _changes(row, check)
    if not np.array_equal(changed, data["estimated_frames"]):
        raise ValueError("Replay must only modify interiors of missing gaze transitions")
    frame = np.flatnonzero(row >= 0)
    if not np.array_equal(check[frame], np.arange(len(frame)) % 8 == 3):
        raise ValueError("Recorded gaze holdouts disagree with the registration split")

    def anchors(name, *shape, poses=False):
        values = _array(data, name, len(frame), *shape)
        if poses:
            _camera(values)
        return interpolate(frame, values, len(row), poses=poses)

    base = Shot("held-4", row, check, anchors("expressions", 383), anchors("directions", 2),
                anchors("transforms", 4, 4, poses=True), anchors("intrinsics", 3, 3), anchors("body", 6))
    n = len(changed)
    upper = _array(data, "upper", n, 200)
    blink = _array(data, "blink", n, 2)
    gaze = _array(data, "gaze", n, 2)
    if ((np.abs(upper) > 3.5).any() or (blink < 0).any() or (blink > 1).any()
            or (np.abs(gaze) > 90).any() or (base.K[:, (0, 1), (0, 1)] <= 0).any()):
        raise ValueError("Out-of-range gaze replay controls or lens")
    return Replay(base, changed, upper, gaze, _camera(_array(data, "camera", n, 4, 4)), blink)


def load(actor, drive):
    """Playback needs only the same actor and this sidecar."""
    with np.load(drive) as archive:
        return _decode(archive, _signature(AssetContext.from_json(actor)))


def fit(actor, capture, observations, out):
    from ...volumetric.base_rig import OfficialGNMRig

    ctx = AssetContext.from_json(actor)
    signature = _signature(ctx)
    registered = RegisteredCapture.from_json(capture)
    study = next(s for s in clock(registered) if s.name == "held-4")
    if (study.e.shape != (240, 383) or study.torso is None
            or not registered.sequence.fits[4].get("measured_holds", False)):
        raise ValueError("Expected the final measured gaze driver with torso tracking")
    active = _changes(study.row, study.check)
    source = registered.sequence.paths.glr_landmarks_npz
    glr = load_observations(observations, source)
    if digest(ctx.resolve_landmarks()) != glr["prior"]:
        raise ValueError("Actor and gaze study came from different landmark archives")
    with np.load(ctx.actions) as actions:
        blink = _array(actions, "blink", 383)
        rig = OfficialGNMRig(ctx, device="cpu")
        upper, gaze, camera, closure = solve(
            rig.V_rest_np, rig.B_exp_np, rig.G, np.stack(rig.eye_rims), study, glr, blink
        )
        commands = _commands(actions, closure[active])

    # Store original anchor packets only. Rebuild ordinary interpolations with
    # the official source clock instead of accepting arbitrary dense tracks.
    direct = study.row >= 0
    packet = dict(
        format=FORMAT, **signature, source_hash=glr["source_hash"], prior_hash=glr["prior"],
        observations_hash=digest(observations), registration_hash=digest(registered.driver),
        rows=study.row, reserved=study.check, expressions=study.e[direct], directions=study.g[direct],
        transforms=study.W[direct], intrinsics=study.K[direct], body=study.torso[direct],
        estimated_frames=active, upper=upper[active], gaze=gaze[active], camera=camera[active], blink=commands,
    )
    replay = _decode(packet, signature)
    for key in ("e", "g", "W", "K", "torso"):
        if not np.array_equal(getattr(replay.baseline, key), getattr(study, key)):
            raise ValueError(f"Cannot reproduce registered source clock ({key})")
    return write_archive(out, **packet)

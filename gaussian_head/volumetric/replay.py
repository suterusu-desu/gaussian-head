"""Reconstruct registered frames and compare raw RGB before any video encoding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .context import AssetContext, file_sha256
from .stage import VolumetricStage
from .train.capture import RegisteredCapture


def camera_rows(capture):
    """Yield the renderer's inputs only. Never feed a source image into the stage."""
    seq = capture.sequence
    for i in range(seq.size):
        joints = None if capture.torso is None else capture.torso[i]
        yield capture.e[i], capture.g[i], capture.W[i], capture.K[i], joints
    neutral = np.zeros(383, "f")
    center = np.zeros(2, "f")
    for i in range(seq.split.neutral_count):
        yield neutral, center, seq.scene["W"][i], seq.scene["K"][i], None


def summarize(rows, start, end):
    group = rows[start:end]
    check = [r["mae"] for r in group if r["excluded"]]
    temporal = [r["delta_mae"] for r in group if "delta_mae" in r]
    return {
        "start": start,
        "stop": end,
        "count": len(group),
        "mae": float(np.mean([r["mae"] for r in group])),
        "excluded_count": len(check),
        "excluded_mae": float(np.mean(check)) if check else None,
        "transitions": len(temporal),
        "delta_mae": float(np.mean(temporal)) if temporal else None,
    }


def measure_frame(rgb, source, previous=None, reference=None):
    error = np.subtract(rgb, source, dtype=np.int16)
    row = {"mae": float(np.abs(error).mean())}
    if previous is not None:
        # Difference between consecutive render deltas and source deltas.
        row["delta_mae"] = float(np.abs(error - previous).mean())
    if reference is not None:
        difference = np.abs(np.subtract(rgb, reference, dtype=np.int16))
        row.update(
            reference_max=int(difference.max()), reference_mae=float(difference.mean())
        )
    return error, row


@torch.no_grad()
def replay(
    config,
    capture_file,
    output,
    *,
    reference=None,
    tolerance=0,
    eager=False,
    intermediate=None,
):
    """Write a lossless array in dynamic, stereo, orbit order and per-frame statistics."""
    if not 0 <= tolerance <= 255:
        raise ValueError("tolerance must be an integer RGB code distance in [0, 255]")
    ctx = AssetContext.from_json(config)
    capture = RegisteredCapture.from_json(capture_file)
    seq = capture.sequence
    count = seq.size + seq.split.neutral_count
    shape = (count, 720, 720, 3)
    ref = None
    if reference is not None:
        ref = np.load(reference, "r", allow_pickle=False)
        if (
            not isinstance(ref, np.ndarray)
            or ref.dtype != np.uint8
            or ref.shape != shape
        ):
            raise ValueError(f"Expected reference uint8 RGB {shape}")
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "rgb.partial.npy"
    if any(
        (dest / name).exists() for name in ("rgb.npy", "rgb.partial.npy", "report.json")
    ):
        raise ValueError("Choose a new replay output directory")
    if intermediate is not None:
        # A base/refined response has no final calibrated eyelid, body or
        # material controllers. Exercise the native training render directly.
        from .loader import restore_volumetric_model
        from .raster import T, u8

        checkpoint = Path(intermediate)
        net = restore_volumetric_model(ctx, checkpoint).eval()
        if net.fmt.get("articulate"):
            raise ValueError("Use the normal replay path for a complete actor")
        gaussians = len(net.A.x)
        eager = True

        def render(e, g, w, k, joints):
            return u8(net(T(e), T(g), T(w), T(k), size=720, fade=False)[0])
    else:
        checkpoint = ctx.checkpoint
        assets = ctx.actor_hashes()
        stage = VolumetricStage(
            ctx,
            graph=not eager,
            accelerate=not eager,
            reuse=not eager,
            fade=False,
            base=0,
            integrate=True,
            torso="unified",
            verbose=False,
        )
        gaussians = len(stage.A.x)

        def render(e, g, w, k, joints):
            return stage.read(stage.render(e, g, w, k, 720, torso=joints))

    output_array = np.lib.format.open_memmap(tmp, "w+", np.uint8, shape)
    rows = []
    starts = {a for a, _ in seq.split.segments}
    previous = None
    mask = np.zeros(count, bool)
    mask[: seq.size] = seq.check
    mask[seq.size + np.asarray(seq.split.neutral_check, dtype=int)] = True
    for i, (e, g, w, k, joints) in enumerate(camera_rows(capture)):
        if i in starts or i >= seq.dyn_size:
            previous = None
        rgb = render(e, g, w, k, joints)
        output_array[i] = rgb
        previous, row = measure_frame(
            rgb, seq.image(i), previous, None if ref is None else ref[i]
        )
        rows.append(dict(index=i, excluded=bool(mask[i]), **row))
        if (i + 1) % 200 == 0:
            print(f"Replayed {i + 1}/{count}", flush=True)
    if len(rows) != count:
        raise RuntimeError("Incomplete camera stream")
    output_array.flush()
    del output_array
    tmp.replace(dest / "rgb.npy")
    summary = {
        "capture": capture.summary(),
        "gaussians": int(gaussians),
        "intermediate": intermediate is not None,
        "frames": count,
        "checkpoint_sha256": file_sha256(checkpoint),
        "driver_sha256": file_sha256(capture.driver),
        "eager": eager,
        "segments": [
            summarize(rows, a, b) for a, b in [*seq.ranges, (seq.size, count)]
        ],
    }
    if intermediate is None:
        summary["assets_sha256"] = assets
    if ref is not None:
        maximum = max(r["reference_max"] for r in rows)
        summary.update(
            reference_max=maximum,
            reference_mae=float(np.mean([r["reference_mae"] for r in rows])),
            differing_frames=sum(r["reference_max"] > 0 for r in rows),
            tolerance=tolerance,
            passed=maximum <= tolerance,
        )
    (dest / "report.json").write_text(
        json.dumps(dict(**summary, rows=rows), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary

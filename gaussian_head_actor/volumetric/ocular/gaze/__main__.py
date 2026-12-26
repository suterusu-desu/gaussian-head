# SPDX-License-Identifier: MIT
"""CPU calibration of an optional ocular response from complete frontal gaze footage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ...context import AssetContext, file_sha256
from ...train.capture import RegisteredCapture
from ..extract import open_stage
from . import anatomy, archive, coverage, fit, recording
from .runtime import Gaze, require_integrated


def write_actor(settings, ctx, path: Path):
    """Keep all upstream paths relative to the original run where possible."""
    from ....raw.signed_motion import _relative

    out = path.parent / "actor.json"
    calibration = dict(settings.get("calibration") or {})
    calibration["ocular"] = _relative(path, ctx.asset_root)
    result = dict(settings, asset_root=_relative(ctx.asset_root, out.parent), calibration=calibration)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return out


@torch.no_grad()
def train(
    *,
    actor: Path,
    capture: Path,
    recording_path: Path,
    mesh_tflite: Path,
    train_end: int,
    output: Path,
    chief_ray: bool = False,
):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    settings = json.loads(actor.read_text(encoding="utf-8"))
    if "asset_hashes" in settings:
        raise ValueError("Calibrate the raw actor before packaging it")
    ctx = AssetContext.from_json(actor)
    cap = RegisteredCapture.from_json(capture)
    if Path(cap.sequence.paths.scene_npz).resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    stage = open_stage(ctx, "cpu")
    require_integrated(stage.net)
    support, primary = coverage.measure(stage, cap)
    direct, cameras = recording.observe(cap, stage.A.r, recording_path, mesh_tflite, train_end)
    anatomy_data, structure, n = anatomy.measure(stage, direct)
    values = dict(**support, **anatomy_data)

    # The compiled first-party CPU integrator is local build output. Never load
    # an existing library from a caller-supplied results directory.
    output.mkdir(parents=True)
    cache = output / "cache"
    cache.mkdir()
    diffuse, color = fit.calibrate(stage, direct, n, values, cache, chief_ray=chief_ray)
    path = output / "ocular.npz"
    archive.save(path, ctx, dict(**values, **diffuse), chief_ray=chief_ray)
    Gaze(stage.net, archive.load(path, ctx, chief_ray=chief_ray), chief_ray=chief_ray)
    result = write_actor(settings, ctx, path)
    report = dict(
        version=3 if chief_ray else 2,
        actor_sha256=file_sha256(actor),
        capture_sha256=file_sha256(capture),
        driver_sha256=file_sha256(cap.driver),
        output_sha256=file_sha256(result),
        recording_sha256=file_sha256(recording_path),
        landmarker_sha256=file_sha256(mesh_tflite),
        rest_sha256=file_sha256(ctx.rest_mesh),
        checkpoint_sha256=file_sha256(ctx.checkpoint),
        ocular_sha256=file_sha256(path),
        **primary,
        **cameras,
        **structure,
        **color,
    )
    with (output / "receipt.json").open("x", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--actor", type=Path, required=True, help="Integrated actor JSON with blink_response and no ocular archive"
    )
    parser.add_argument("--capture", type=Path, required=True, help="Registered primary capture JSON")
    parser.add_argument(
        "--recording",
        dest="recording_path",
        type=Path,
        required=True,
        help="Uncropped complete head, light studio, neutral into elevated lateral gaze",
    )
    parser.add_argument(
        "--mesh-tflite", type=Path, required=True, help="Same 478-point face landmark model used in registration"
    )
    parser.add_argument(
        "--train-end",
        type=int,
        required=True,
        help="Exclusive training end. Reserve all later motion before fitting.",
    )
    parser.add_argument(
        "--chief-ray",
        action="store_true",
        help="Include finite-camera refracted pigment support for oblique views (archive v3)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New private directory for actor.json, ocular.npz, receipt and local CPU build",
    )
    path = train(**vars(parser.parse_args()))
    print(path)


if __name__ == "__main__":
    main()

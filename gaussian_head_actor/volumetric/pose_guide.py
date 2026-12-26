# SPDX-License-Identifier: MIT
"""Export paired GNM controls and evaluated cage positions for a separate mesh fit.

A semantic expression and an OpenXR channel with the same name can produce
different motions on a personalized actor. Store the packet the field consumed,
and its evaluated vertices, on the same camera. No asset is fitted or modified.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .context import file_sha256
from .raster import T, make_stage_cam


def _validate(rows):
    if not isinstance(rows, list) or not rows or rows[0] != {"name": "neutral", "actor": {}}:
        raise ValueError('Start the pose list with {"name": "neutral", "actor": {}}')
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) not in ({"name", "actor"}, {"name", "openxr"}):
            raise ValueError("Expected a name and either actor or openxr controls")
        name = row["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("Invalid pose name")
        if name.lower() in seen:
            raise ValueError("Duplicate pose name")
        seen.add(name.lower())
        channel = "actor" if "actor" in row else "openxr"
        controls = row[channel]
        if not isinstance(controls, dict) or any(
            not isinstance(k, str) or type(v) not in (int, float) or not np.isfinite(float(v))
            for k, v in controls.items()
        ):
            raise ValueError(f"Expected finite numeric controls for {name}")
        if channel == "openxr" and any(not 0 <= v <= 1 for v in controls.values()):
            raise ValueError("OpenXR weights must lie in [0, 1]")


def _evaluate(stage, pose, gaze, camera):
    # Preserve split-eye gaze exactly as VolumetricStage.field does. No camera
    # turn, presentation fade or torso transform belongs in the neutral delta.
    stage.load(pose, gaze[0] if gaze.ndim == 2 else gaze, camera)
    eyes = T(gaze, device=stage.device) if gaze.ndim == 2 else stage.g
    vertices = stage.net.field(stage.e, eyes, stage.W, fade=False)[3]
    return vertices.detach().cpu().numpy().copy()


@torch.no_grad()
def _write(stage, rows, out, sources):
    camera = make_stage_cam(0.0, 0.0, device=None)[0]
    record = []
    rest = None
    for index, row in enumerate(rows):
        controller = stage.control if "actor" in row else stage.control.openxr
        pose, gaze = controller(row.get("actor", row.get("openxr")))
        if (pose.ndim != 1 or pose.size < 383 or gaze.shape not in ((2,), (2, 2))
                or not np.isfinite(pose).all() or not np.isfinite(gaze).all()):
            raise ValueError(f"Invalid pose packet at {row['name']}")
        vertices = _evaluate(stage, pose, gaze, camera)
        if vertices.shape != (17821, 3) or not np.isfinite(vertices).all():
            raise ValueError("Expected finite GNM v4 HEAD cage positions")
        if index == 0:
            if np.any(pose) or np.any(gaze):
                raise ValueError("The first control did not give a neutral packet")
            rest = vertices
        path = out / f"{index:04}.npz"
        extra = {}
        if getattr(stage, "upper_slot", None) is not None:
            # The requested expression and the expression delivered to GNM
            # differ when measured material motion replaces part of the solve.
            # Export both for fitting vs. replay, without changing old guides.
            actual = stage.e.detach().cpu().numpy().copy()
            if pose.size < 383 * 2 + 6 or not np.array_equal(actual, pose[383:766]):
                raise ValueError("The upper-face carrier does not match the evaluated rig")
            extra.update(carrier_pca=actual, upper_controls=pose[-6:])
        np.savez(path, pose=pose, pca=pose[:383], gaze=gaze, W=camera,
                 vertices=vertices, motion=vertices - rest, **extra)
        record.append({**row, "file": path.name, "sha256": file_sha256(path)})
    manifest = {
        "schema": 1,
        "coordinate_frame": "registered actor millimetres, +X right, +Y down, -Z anterior",
        "sources": sources,
        "poses": record,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf8")


def export(actor: Path, controls: Path, out: Path) -> Path:
    """Freeze a private pose guide in a new directory. Uses the CPU stage."""
    from .stage import VolumetricStage

    if out.exists():
        raise FileExistsError(out)
    rows = json.loads(controls.read_text(encoding="utf8"))
    _validate(rows)
    stage = VolumetricStage(actor, device="cpu", graph=False, accelerate=False, reuse=False,
                            fade=False, base=0, verbose=False)
    sources = {
        "actor": file_sha256(actor),
        "controls": file_sha256(controls),
        "model": file_sha256(stage.ctx.resolve_gnm_model()),
        "assets": stage.ctx.actor_hashes(),
    }
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "poses"
        folder.mkdir()
        _write(stage, rows, folder, sources)
        folder.rename(out)
    return out / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.actor, args.controls, args.out))


if __name__ == "__main__":
    main()

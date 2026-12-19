"""Freeze an explicitly configured inference asset set in a private directory.

Only the actor side of the runtime is copied. Keep licensed model dependencies
and platform-specific compiled code in the host environment.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .context import AssetContext, file_sha256


def bundle(config: Path, destination: Path) -> Path:
    """Build a relocatable data-only actor. Reject partial copies and collisions."""
    ctx = AssetContext.from_json(config)
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(destination)
    inputs = {
        "actions": ctx.actions,
        "checkpoint": ctx.checkpoint,
        "stage2": ctx.resolve_stage2(),
        "subject": ctx.resolve_subject(),
        "rest_field": ctx.resolve_rest_field(),
        "rest_mesh": ctx.rest_mesh,
        "landmarks": ctx.landmarks,
        "openxr_map": ctx.resolve_openxr_map(),
    }
    if not ctx.actions or not ctx.checkpoint:
        raise ValueError("Expected explicit actions and checkpoint paths")
    if not ctx.calibration:
        raise ValueError("List the actor's calibration data explicitly in the manifest")
    # Some older configurations resolve these paths implicitly relative to
    # the original project. Preserve the resolved tables when moving the actor.
    calibration = dict(ctx.calibration)
    if "specular_init" not in calibration and "specular_cal" in calibration:
        calibration["specular_init"] = calibration.pop("specular_cal")
    for key, relative in (
        ("specular_init", "poses3/specular.npz"),
        ("mentalis_surface", "audit/silhouette/surface.npz"),
        ("skin_recovery", "measure/rotation/likeness/material.npz"),
        ("neck_cast", "measure/rotation/likeness/cast.npz"),
        ("enamel_plate", "audit/arch16/plate-runtime.npz"),
        ("enamel_dye", "audit/arch16/dye.npz"),
        ("oral_calibration", "audit/arch22/oral-calibration.npz"),
        ("torso_refined", "audit/throat/refined.npz"),
        ("shoulder_refined", "measure/rotation/shoulder/refined.npz"),
    ):
        source = ctx.resolve_calibration(key, relative, required=False)
        if source is not None and key not in calibration:
            calibration[key] = source
    groups = ctx.resolve_vertex_groups_dir()
    model = ctx.resolve_gnm_model()
    if groups is None:
        raise ValueError("Expected the GNM fitter vertex groups directory")
    locked = {}
    manifest = {"asset_root": ".", "calibration": {}, "verify_data_hashes": True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as parent:
        tmp = Path(parent) / "actor"
        tmp.mkdir()

        def copy(source: Path, stem: str):
            if source.suffix.lower() not in (".npz", ".npy", ".pt"):
                raise ValueError(f"Expected a data archive for {stem}")
            target = tmp / (stem + source.suffix)
            digest = file_sha256(source)
            shutil.copyfile(source, target)
            if file_sha256(target) != digest:
                raise OSError(f"Archive copy mismatch for {stem}")
            locked[target.name] = digest
            return target.name

        for key, path in inputs.items():
            if path is not None:
                manifest[key] = copy(path, key)
        for i, (key, path) in enumerate(sorted(calibration.items())):
            manifest["calibration"][key] = copy(path, f"calibration-{i:03}")
        # Record the machine dependencies separately. No paths to source
        # projects, binary extensions or private capture pixels are needed.
        manifest["asset_hashes"] = locked
        manifest["asset_roles"] = {
            **{key: manifest[key] for key, path in inputs.items() if path is not None},
            **{"calibration/" + key: name for key, name in manifest["calibration"].items()},
        }
        # Retain the camera solve's identity after relocation without shipping
        # source photographs, tracking paths or the scene archive.
        scene = inputs["subject"].with_name("scene.npz")
        if ctx.capture_scene_sha256 is not None:
            manifest["capture_scene_sha256"] = ctx.capture_scene_sha256
        elif (inputs["subject"].name == "subject.npz" and ctx.landmarks is not None
              and ctx.landmarks.parent == scene.parent and scene.is_file()):
            manifest["capture_scene_sha256"] = file_sha256(scene)
        manifest["gnm_hash"] = file_sha256(model)
        manifest["vertex_group_hashes"] = {
            p.name: file_sha256(p) for p in sorted(groups.glob("*.npz"))
        }
        if not manifest["vertex_group_hashes"]:
            raise ValueError("No fitter vertex groups found")
        (tmp / "actor.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        tmp.rename(destination)
    return destination / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New private directory outside version control",
    )
    args = parser.parse_args()
    print(bundle(args.config, args.out))


if __name__ == "__main__":
    main()

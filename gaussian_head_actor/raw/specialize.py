"""Fit actor-specific oral and ocular response, optionally including native portrait studies.

Run after the primary eleven-video reconstruction. No checkpoint, control,
identity or calibration from a different subject is an input.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from ..volumetric.context import AssetContext, file_sha256
from .pipeline import _write, provenance, raw_description
from .precision import check_glr_file
from .sweeps import ARCHES, PERFORMANCES, check_predictions, sources

KEYS = dict(oral="oral_field", ocular="ocular", corners="corner_motion", joy="joint_effort", maxilla="maxilla")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def capture_inputs(path):
    """All registered data consumed by the specialist fits, including native sensors."""
    data = _load(path)
    base = (path.parent / Path(data.get("asset_root", ".")).expanduser()).resolve()

    def resolve(value):
        return (base / Path(value).expanduser()).resolve()

    files = [path]
    for key in ("driver", "training_frames", "scene_npz", "aligned_npz", "features_npz", "glr_landmarks_npz"):
        files.append(resolve(data[key]))
    for key in ("torso", "original_neutral"):
        if data.get(key):
            files.append(resolve(data[key]))
    for key in ("held_fits", "held_mattes", "held_portraits"):
        files.extend(resolve(value) for value in data.get(key, []) if value is not None)
    measure = resolve(data["measure_dir"])
    files.append(measure / "observations.npz")
    files.extend(measure / f"held{k + 1}.npz" for k in range(len(data.get("held_mattes", []))))
    registry = resolve(data["training_frames"]).with_name("sources.json")
    if registry.exists():
        files.append(registry)
    return files


def inputs(root, sweeps):
    data = _load(root / "inputs.json")
    source = data["source"]
    manifest = _load(root / "raw.json")
    if manifest != raw_description(source):
        raise ValueError("Raw manifest does not describe this run")
    glr = root / "capture/glr729_landmarks.npz"
    check_glr_file(glr)
    extra = []
    studies = {}
    if sweeps:
        studies = _load(root / "sweeps/register.json")
        videos = {k: Path(v) for k, v in studies["source"].items()}
        if studies != _load(root / "sweeps/inputs.json") or studies != sources(root, videos)[1]:
            raise ValueError("Supplemental studies changed since registration")
        for role in videos:
            folder = root / "sweeps" / role
            check_predictions(folder)
            extra.extend(folder / name for name in ("glr.npz", "gmr.npz", "tracked.npz", "raw.npy"))
            if role not in PERFORMANCES:
                extra.append(folder / "registration.npz")
            if role == "joy":
                extra.append(folder / "scope.json")
        dental = root / "dental"
        if dental.is_dir():
            pair = _load(dental / "register.json")
            clips = {k: Path(v) for k, v in pair["source"].items()}
            if set(clips) != set(ARCHES) or "joy" not in videos:
                raise ValueError("The maxilla requires two dental captures and the joy study")
            if pair != _load(dental / "inputs.json") or pair != sources(root, clips)[1]:
                raise ValueError("Dental cameras or captures changed since registration")
            if set(pair["sha256"].values()).intersection(studies["sha256"].values()):
                raise ValueError("Repeated dental capture")
            for role in ARCHES:
                folder = dental / role
                check_predictions(folder)
                extra.extend(folder / name for name in ("glr.npz", "gmr.npz", "tracked.npz", "raw.npy", "stereo.npz"))
            studies = dict(studies, dental=pair)
    elif provenance(source) != data["sha256"]:
        raise ValueError("Primary sources changed")
    actor = root / "final/actor.json"
    ctx = AssetContext.from_json(actor)
    if ctx.subject != root / "capture/subject.npz" or ctx.rest_mesh != root / "field/field.npz":
        raise ValueError("The final actor belongs to another reconstruction")
    if set(ctx.calibration).intersection(KEYS.values()):
        raise ValueError("Expected an unmodified primary actor")
    if ctx.checkpoint is None or ctx.actions is None or ctx.rest_field is None:
        raise ValueError("Finish training and actor control calibration first")
    capture = root / "capture.json"
    paths = [actor, *capture_inputs(capture), glr, *extra, ctx.subject, ctx.rest_mesh, ctx.rest_field,
             ctx.actions, ctx.checkpoint, ctx.resolve_stage2(), *ctx.calibration.values()]
    return {"primary": data, "studies": studies,
            "actor_files": {str(p): file_sha256(p) for p in dict.fromkeys(paths)}}


def destination(root, sweeps):
    """Allow a same-actor test of what the extra captures actually contribute."""
    return root / ("specialized-sweeps" if sweeps else "specialized")


def plan(root, roles, mesh):
    """Name each module and its exact output, in dependency order."""
    dest = destination(root, bool(roles))
    sweeps = root / "sweeps"
    cap = root / "capture.json"
    oral = dest / "oral"
    args = ["--capture", cap, "--footage", root / "raw.json", "--out", oral, "--evaluate"]
    if "laugh" in roles:
        args.extend(("--sweeps", sweeps))
    yield "oral", "gaussian_head_actor.volumetric.oral_field", args, oral / "tissue.npz"
    eye = dest / "ocular"
    args = ["--capture", cap, "--output", eye]
    if {"high", "temple"}.intersection(roles):
        args.extend(("--sweeps", sweeps))
    yield "ocular", "gaussian_head_actor.volumetric.ocular", args, eye / "ocular.npz"
    if "corners" in roles:
        target = dest / "corners.npz"
        args = ["--sweep", sweeps / "corners", "--output", target]
        yield "corners", "gaussian_head_actor.raw.corners", args, target
    if "joy" in roles:
        target = dest / "joy.npz"
        args = ["--capture", cap, "--sweep", sweeps / "joy", "--landmarks", mesh, "--output", target]
        yield "joy", "gaussian_head_actor.raw.joy", args, target
    if set(roles).intersection(ARCHES):
        if "joy" not in roles or not set(ARCHES).issubset(roles):
            raise ValueError("The maxilla requires two dental captures and the joy study")
        target = dest / "maxilla.npz"
        args = ["--first", root / "dental/arch", "--second", root / "dental/arch_side", "--output", target]
        yield "maxilla", "gaussian_head_actor.volumetric.maxilla", args, target


def extend(parent, target, stage, archive):
    """Add one measured response, preserving the original path resolutions."""
    ctx = AssetContext.from_json(parent)
    key = KEYS[stage]
    if key in ctx.calibration or target.exists():
        raise FileExistsError(target)
    if not archive.is_file() or archive.stat().st_size == 0:
        raise FileNotFoundError(archive)
    ctx.calibration[key] = archive.resolve()
    _write(target, asdict(ctx))


def run(root, *, sweeps=False, start="oral", through=None, extract_wrapper=None):
    root = Path(root).resolve()
    dest = destination(root, sweeps)
    receipt = inputs(root, sweeps)
    roles = set(receipt["studies"].get("source", {}))
    roles.update(receipt["studies"].get("dental", {}).get("source", {}))
    if extract_wrapper is not None and (
        not isinstance(extract_wrapper, (list, tuple)) or not extract_wrapper
        or not all(isinstance(p, str) and p for p in extract_wrapper)
    ):
        raise ValueError("Expected a nonempty wrapper argument list")
    stages = list(plan(root, roles, receipt["primary"]["source"]["mesh_tflite"]))
    names = [step[0] for step in stages]
    if through is None:
        through = names[-1]
    if start not in names or through not in names or names.index(start) > names.index(through):
        raise ValueError(f"Choose an ordered interval in {names}")
    record = dest / "inputs.json"
    if record.exists():
        if _load(record) != receipt:
            raise ValueError("Cannot resume across different sources or primary actors")
    else:
        if start != "oral":
            raise FileNotFoundError(record)
        dest.mkdir()
        _write(record, receipt)
    parent = root / "final/actor.json"
    for name, module, args, archive in stages:
        target = dest / ("actor.json" if name == names[-1] else f"after-{name}.json")
        proof = dest / (name + ".json")
        if names.index(name) < names.index(start):
            saved = _load(proof)
            if any(saved[key] != file_sha256(p) for key, p in (
                ("parent", parent), ("actor", target), ("output", archive)
            )):
                raise ValueError("Specialized actor or archive changed on resume")
        else:
            if proof.exists() or target.exists():
                raise FileExistsError(target)
            cmd = [sys.executable, "-B", "-u", "-m", module, "--actor", str(parent), *map(str, args)]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
            if name == "ocular" and "--sweeps" in args:
                if extract_wrapper is not None:
                    cmd.extend(["--extract-wrapper-json", json.dumps(extract_wrapper)])
            else:
                env["CUDA_VISIBLE_DEVICES"] = "-1"
                if name == "ocular":
                    cmd.extend(["--device", "cpu"])
            print("begin", name, flush=True)
            subprocess.run(cmd, check=True, env=env, cwd=root)
            extend(parent, target, name, archive)
            _write(proof, dict(command=cmd, parent=file_sha256(parent), actor=file_sha256(target),
                               output=file_sha256(archive)))
            print("complete", name, target, flush=True)
        parent = target
        if name == through:
            return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--sweeps", action="store_true", help="Include the optional registered studies")
    cli.add_argument("--start", choices=list(KEYS), default="oral")
    cli.add_argument("--through", choices=list(KEYS))
    cli.add_argument("--extract-wrapper-json", type=json.loads,
                     help="Optional command prefix for the supplementary eye CUDA subprocess only")
    args = cli.parse_args()
    run(args.run, sweeps=args.sweeps, start=args.start, through=args.through,
        extract_wrapper=args.extract_wrapper_json)


if __name__ == "__main__":
    main()

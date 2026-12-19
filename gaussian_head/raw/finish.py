"""Fit independent material responses, then rebuild and strictly reload a single head."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from importlib import import_module
import json
from pathlib import Path

import torch

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.loader import restore_volumetric_model
from ..volumetric.raster import save_torch
from ..volumetric.train.capture import RegisteredCapture
from .appearance import _validate_model
from .pipeline import _write

FAMILIES = ("oral", "wet", "likeness")


def source(ctx, cap):
    if cap.torso is None or cap.e.shape[1] != 383 or ctx.actions is None:
        raise ValueError("Calibrate from registered GNM poses, torso and fitted controls")
    return {
        name: file_sha256(path)
        for name, path in (
            ("driver", cap.driver),
            ("checkpoint", ctx.checkpoint),
            ("rest", ctx.rest_field),
            ("actions", ctx.actions),
            ("subject", ctx.subject),
            ("binding", ctx.stage2),
        )
    }


def difference(original, updated):
    missing = original.keys() - updated.keys()
    if missing:
        raise ValueError(f"Lost model state: {sorted(missing)}")
    delta = {}
    for k, tensor in updated.items():
        # The saved checkpoint is loaded on CPU. The fitted state can still be on CUDA.
        value = tensor.detach().cpu()
        if k in original:
            old = original[k].detach().cpu()
            if old.dtype != value.dtype or old.shape != value.shape:
                raise ValueError(f"Unexpected replacement of {k}")
            if torch.equal(old, value):
                continue
        if not torch.isfinite(value).all():
            raise ValueError(f"Invalid extension state for {k}")
        delta[k] = value.clone()
    return delta


def fit(ctx, cap, family, folder, device="cuda"):
    inputs = source(ctx, cap)
    out = Path(folder).resolve() / family
    if (out / "fit.json").exists():
        raise FileExistsError(out)
    out.mkdir(exist_ok=True, parents=True)
    saved = torch.load(ctx.checkpoint, map_location="cpu", weights_only=True)
    _validate_model(saved["model"], "materials")
    # Each fit starts from the same unmodified field. A previous material cannot
    # silently become an input to another fit through mutable module state.
    net = restore_volumetric_model(ctx, device=device).eval().requires_grad_(False)
    layer = import_module(f".{family}", __package__)
    spec, paths, flags = layer.calibrate(net, cap, out)
    delta = difference(saved["weights"], net.state_dict())
    record = {}
    for key, p in paths.items():
        path = Path(p).resolve()
        record[key] = {"file": str(path.relative_to(out)), "sha256": file_sha256(path)}
    save_torch(out / "weights.pt", **delta)
    _write(
        out / "fit.json",
        dict(
            family=family,
            source=inputs,
            spec=spec,
            flags=flags,
            archives=record,
            weights_sha256=file_sha256(out / "weights.pt"),
        ),
    )
    print("Fitted", family, sorted(spec), len(delta), "state updates", flush=True)


def merge(model, patch, changes, spec, flags):
    extensions = model.setdefault("extensions", {})
    conflict = (changes.keys() & patch.keys()) | (extensions.keys() & spec.keys())
    conflict.update(k for k, v in flags.items() if k in model and model[k] != v)
    if "extensions" in flags or conflict:
        raise ValueError(f"Conflicting material state: {sorted(conflict)}")
    patch.update(changes)
    extensions.update(spec)
    model.update(flags)


def combine(ctx, cap, folder, device="cuda"):
    inputs = source(ctx, cap)
    root = Path(folder).resolve()
    if (root / "actor.json").exists():
        raise FileExistsError(root)
    cfg = torch.load(ctx.checkpoint, map_location="cpu", weights_only=True)
    _validate_model(cfg["model"], "materials")
    calibration = dict(ctx.calibration)
    patch = {}
    for family in FAMILIES:
        location = root / family
        info = json.loads((location / "fit.json").read_text(encoding="utf-8"))
        if info["family"] != family or info["source"] != inputs:
            raise ValueError(f"Mismatched calibration inputs for {family}")
        for k, entry in info["archives"].items():
            p = (location / entry["file"]).resolve()
            if k in calibration or not p.is_relative_to(location) or file_sha256(p) != entry["sha256"]:
                raise ValueError(f"Conflicting or stale calibration {k}")
            calibration[k] = p
        weights = location / "weights.pt"
        if file_sha256(weights) != info["weights_sha256"]:
            raise ValueError(f"Changed material state for {family}")
        changes = torch.load(weights, map_location="cpu", weights_only=True)
        merge(cfg["model"], patch, changes, info["spec"], info["flags"])
    cfg["weights"].update(patch)
    new = replace(ctx, checkpoint=root / "response.pt", calibration=calibration)
    save_torch(new.checkpoint, **cfg)
    # Round trip via the deployed path, including SHA checks and strict state loading.
    draft = root / "candidate.json"
    _write(draft, asdict(new))
    net = restore_volumetric_model(AssetContext.from_json(draft), device=device).eval()
    restored = net.state_dict()
    different = [k for k, v in cfg["weights"].items() if not torch.equal(restored[k].cpu(), v)]
    if different:
        raise ValueError(f"Extension state changed after reload: {different}")
    _write(
        root / "fit.json",
        dict(source=inputs, model=cfg["model"], checkpoint_sha256=file_sha256(new.checkpoint)),
    )
    draft.replace(root / "actor.json")
    print("Reloaded", len(net.A.x), "Gaussians", sorted(cfg["model"]["extensions"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*FAMILIES, "combine"))
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    ctx = AssetContext.from_json(args.actor)
    cap = RegisteredCapture.from_json(args.capture)
    if args.stage == "combine":
        combine(ctx, cap, args.out)
    else:
        fit(ctx, cap, args.stage, args.out)


if __name__ == "__main__":
    main()

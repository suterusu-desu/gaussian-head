"""Fit a registered actor from a fresh refined response through a Studio playback checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from ..volumetric.base_rig import OfficialGNMRig
from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.train import RegisteredCapture, calibrate_actor_controls, stages
from .appearance_calibration import (
    estimate_specular,
    eye_geometry,
    measure_forehead,
    measure_lighting,
)
from .appearance_eyes import fit_optics

SCHEDULE = {"articulate": 2900, "dental": 5600, "lens": 5100, "light": 6300, "surface": 7200,
                "strain": 5600, "jaw": 5700, "cervical": 8450}
OCULAR = ("ocular_pigment", "ocular_beam", "ocular_beam_trust", "ocular_irradiance")


def schedule(start="articulate", through="cervical", steps=None, counts=None, *, lens_only=False):
    names = list(SCHEDULE)
    if start not in names or through not in names or names.index(start) > names.index(through):
        raise ValueError("Invalid stage interval")
    selected = names[names.index(start):names.index(through) + 1]
    if lens_only and "light" in selected:
        selected.remove("light")
    plan = {name: SCHEDULE[name] if steps is None else steps for name in selected}
    for name, n in (counts or {}).items():
        if name not in plan:
            raise ValueError(f"Step override outside requested interval: {name}")
        plan[name] = n
    if not plan or any(type(n) is not int or n < 1 for n in plan.values()):
        raise ValueError("Each selected stage requires a positive step count")
    return plan


def _validate_model(model, stage, lens_only=False):
    required = ["refined"]
    for name, flags in (
        ("articulate", ("articulate",)),
        ("dental", ("dental", "aperture")),
        ("lens", ("lens",)),
        ("light", ("ocular_photometry", "window", "palpebral", "pigment", "angular_integral",
                   "scatter", "pupil_light")),
        ("surface", ("finish",)),
        ("strain", ("strain",)),
        ("jaw", ("jaw_material",)),
        ("cervical", ("cervical",)),
    ):
        if stage == name:
            break
        if name != "light" or not lens_only:
            required.extend(flags)
    missing = [k for k in required if not model.get(k)]
    if missing:
        raise ValueError(f"{stage} requires parent with {', '.join(missing)}")
    if "jaw_material" in required and not model["jaw_material"].get("anchor"):
        raise ValueError("Studio playback requires the anchored jaw path")
    known = {"articulate", "dental", "lens", "window", "finish", "strain", "jaw_material",
             "cervical", "extensions"}
    unexpected = sorted(k for k in known if model.get(k) and k not in required)
    if unexpected:
        raise ValueError(f"Unexpected later-stage modules for {stage}: {', '.join(unexpected)}")


def _checkpoint(path, next_stage, lens_only):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    _validate_model(saved["model"], next_stage, lens_only)
    if not saved["weights"] or not all(torch.isfinite(t).all() for t in saved["weights"].values()):
        raise ValueError(f"Invalid checkpoint weights in {path}")
    return saved["model"]


def _record(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def _configure_eyes(ctx, cap, parent, folder, device):
    existing = [key for key in OCULAR if key in ctx.calibration]
    if existing:
        if len(existing) != len(OCULAR):
            raise ValueError("Supply all four optical calibration archives or derive all four from the capture")
        for key in OCULAR:
            ctx.resolve_calibration(key)
        return ctx
    from .ocular import calibrate_eyes

    net = stages._frozen_parent(ctx, parent, torch.device(device))
    paths = calibrate_eyes(net, cap, folder)
    calibration = {key: Path(paths[key]).resolve() for key in OCULAR}
    if not all(path.is_file() for path in calibration.values()):
        raise ValueError("Incomplete ocular calibration")
    return replace(ctx, calibration={**ctx.calibration, **calibration})


def fit_appearance(ctx, cap, parent, out, *, start="articulate", through="cervical",
                   steps=None, counts=None, rate=1., device="cuda", lens_only=False, views=None):
    """Run an ordered set of stages. Restart from any saved boundary using its actor.json."""
    plan = schedule(start, through, steps, counts, lens_only=lens_only)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite learning rate")
    s = cap.sequence
    if len(s.split.segments) != 5 or len(s.ranges) != 9 or cap.e.shape != (s.size, 383):
        raise ValueError("This schedule requires five performances, four held studies and a 383-D pose track")
    if "cervical" in plan and cap.torso is None:
        raise ValueError("Provide registered six-channel torso controls or use --through jaw")
    root = Path(out).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Choose a new output directory to retain the source actor")
    ckpt = Path(parent).resolve()
    fmt = _checkpoint(ckpt, next(iter(plan)), lens_only)
    ctx = replace(ctx, rest_field=ctx.resolve_rest_field(fmt["source"]).resolve(), checkpoint=ckpt)
    root.mkdir(parents=True, exist_ok=True)
    report = {"steps": plan, "rate": rate, "lens_only": lens_only, "parent_sha256": file_sha256(ckpt),
                  "rest_sha256": file_sha256(ctx.rest_field), "capture": cap.summary(), "stages": {}}
    if "articulate" in plan or "light" in plan:
        rig = OfficialGNMRig(ctx, device="cpu")
        if "articulate" in plan:
            forehead = measure_forehead(rig, cap, root / "forehead.npz")
        spec = estimate_specular(cap, eye_geometry(rig, cap))
        spec_path = root / "specular.npz"
        np.savez(spec_path, **spec)
        ctx = replace(ctx, calibration={**ctx.calibration, "specular_init": spec_path})
        report["reflection_observations"] = int(spec["selected"].sum())
        if "light" in plan:
            lighting = measure_lighting(cap, spec)
            report["angular_training_frames"] = len(lighting[1])
            np.save(root / "illumination.npy", lighting[0])
        del rig
    print("appearance", report, flush=True)
    common = {"rate": rate, "device": device}
    names = [k for k in SCHEDULE if not (k == "light" and lens_only)]
    for stage, count in plan.items():
        print("begin", stage, count, flush=True)
        begin = time.perf_counter()
        dest = root / stage
        dest.mkdir()
        kw = dict(**common, steps=count)
        if views is not None and stage in ("dental", "jaw"):
            from ..volumetric.train.appearance_views import AppearanceViews

            kw["appearance_views"] = AppearanceViews(views, ctx, stage, seed=7542)
            report["views_sha256"] = file_sha256(Path(views) / "views.json")
        args = ctx, s, cap.driver, ckpt
        if stage == "articulate":
            ckpt = stages.train_articulate(*args, forehead, dest, **kw)
        elif stage == "dental":
            ckpt = stages.train_dental(*args, dest, with_aperture=True, **kw)
        elif stage == "lens":
            ckpt = fit_optics(ctx, cap, ckpt, dest, **kw)
        elif stage == "light":
            ctx = _configure_eyes(ctx, cap, ckpt, root / "ocular", device)
            ckpt = fit_optics(ctx, cap, ckpt, dest, lighting=lighting, **kw)
        elif stage == "surface":
            ckpt = stages.train_surface_skin(*args, dest, variant="skin", **kw)
        elif stage == "strain":
            ckpt = stages.train_strain(*args, dest, **kw)
        elif stage == "jaw":
            ckpt = stages.train_jowl(*args, dest, **kw)
        elif stage == "cervical":
            ckpt = stages.train_cervical(*args, dest, torso=cap.torso, **kw)
        else:
            raise ValueError(stage)
        index = names.index(stage) + 1
        _checkpoint(ckpt, names[index] if index < len(names) else "done", lens_only)
        ctx = replace(ctx, checkpoint=ckpt.resolve())
        if stage in ("jaw", "cervical") and ctx.actions is None:
            actions = calibrate_actor_controls(ctx, s, cap.driver, root / "controls")
            ctx = replace(ctx, actions=actions)
            report["controls"] = "basic"
        _record(dest / "actor.json", asdict(ctx))
        _record(root / "actor.json", asdict(ctx))
        report["stages"][stage] = {"sha256": file_sha256(ckpt), "seconds": time.perf_counter() - begin}
        _record(root / "fit.json", report)
        print("complete", stage, report["stages"][stage], flush=True)
        del kw
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
    return root / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--parent", type=Path, help="Override config checkpoint with an intermediate parent")
    parser.add_argument("--rest", type=Path, help="Matching parent rest field")
    parser.add_argument("--actions", type=Path, help="Actor-specific control bank for playback")
    parser.add_argument("--views", type=Path, help="Optional registered dental and chin study bundle")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="Override number of steps in each stage")
    parser.add_argument("--count", action="append", default=[], help="Individual override, e.g. lens=1200")
    parser.add_argument("--start", choices=list(SCHEDULE), default="articulate")
    parser.add_argument("--through", choices=list(SCHEDULE), default="cervical")
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--lens-only", action="store_true",
                        help="Diagnostic physical lens fit without angular illumination calibration")
    args = parser.parse_args()
    ctx = AssetContext.from_json(args.config)
    if args.rest:
        ctx = replace(ctx, rest_field=args.rest.resolve())
    if args.actions:
        if not args.actions.is_file():
            parser.error("Missing action archive")
        ctx = replace(ctx, actions=args.actions.resolve())
    parent = args.parent or ctx.checkpoint
    if parent is None:
        parser.error("Supply --parent or a configured intermediate checkpoint")
    torch.set_num_threads(2)
    counts = {}
    for item in args.count:
        name, _, value = item.partition("=")
        if not value.isdigit():
            parser.error("Expected --count stage=steps")
        counts[name] = int(value)
    capture = RegisteredCapture.from_json(args.capture)
    print(fit_appearance(ctx, capture, parent, args.out, start=args.start, through=args.through,
                         steps=args.steps, counts=counts, rate=args.rate, lens_only=args.lens_only, views=args.views))


if __name__ == "__main__":
    main()

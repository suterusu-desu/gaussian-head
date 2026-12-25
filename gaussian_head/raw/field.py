"""Reconstruct a new free cloud, attach it and fit a parent checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..volumetric.context import AssetContext


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    cloud = actions.add_parser("cloud", help="Fit unconstrained volumetric SH3 Gaussians")
    attach = actions.add_parser("attach", help="Bind the fitted field and resample moving tissue")
    parent = actions.add_parser("parent", help="Fit local geometry and block-diagonal expression charts")
    for p in (cloud, attach, parent):
        p.add_argument("actor", type=Path)
        p.add_argument("--out", type=Path, required=True)
    for p in (cloud, attach):
        p.add_argument("scene", type=Path)
        p.add_argument("neutral", type=Path)
    cloud.add_argument("--matte", type=Path, help="Straight RGBA or RGB over charcoal")
    cloud.add_argument("--steps", type=int, default=4290)
    cloud.add_argument("--fusion-epochs", type=int, default=10)
    cloud.add_argument("--sh-epochs", type=int, default=8)
    cloud.add_argument("--background", type=float, default=0.802)
    cloud.add_argument("--hull", action="store_true",
                       help="Seed and bound the cloud with the visual hull carved from the mattes")
    for p in (cloud, parent):
        p.add_argument("--error-volume", type=int, default=40_000, metavar="ELLIPSOIDS",
                       help="Size of the error volume that places splats. 0 uses image gradients alone")
        p.add_argument("--view-ratio", type=float, default=1.0, metavar="SHARE",
                       help="Largest share of splats that may change color with the view. Below 1 "
                            "colors swing less under expression, but photographs match less closely")
        p.add_argument("--perceptual", type=float, default=0.05, metavar="WEIGHT",
                       help="VGG-19 feature loss over the last quarter, 0 to disable. "
                            "Downloads the torchvision weights once and is skipped without them")
        p.add_argument("--random-backdrop", type=float, default=0.0, metavar="WEIGHT",
                       help="Soft matte loss with a new random backdrop at every step")
    parent.add_argument("--normal-axis", type=float, default=0.0, metavar="WEIGHT",
                        help="Sign-free agreement between the normals of neighboring surface splats")
    parent.add_argument("--splats", type=int, help="Fixed splat count, by default that of the attached field")
    attach.add_argument("--captures", type=Path, help="Calibrated stereo fits and mattes beside scene.npz by default")
    attach.add_argument("--guided-surface", action="store_true", help="Preserve the registered neutral surface")
    attach.add_argument("--surface-contact", action="store_true", help="Store posed lining and globe contact mode")
    parent.add_argument("--supplement-root", type=Path)
    parent.add_argument("captures", type=Path)
    parent.add_argument("--align", type=int, default=400)
    parent.add_argument("--stage1", type=int)
    parent.add_argument("--stage2", type=int)
    parent.add_argument("--resume", action="store_true", help="Resume from completed stage1.pt")
    parent.add_argument("--binding-only", action="store_true", help="Stop after writing stage1.pt")
    parent.add_argument("--predicted", action="store_true", help="Use all matching raw GNM Prediction fits")
    parent.add_argument("--measured-closure", action="store_true", help="Preserve the measured closed lid margins")
    parent.add_argument("--volume", action="store_true", help="Train the parent with volumetric splats")
    export = actions.add_parser("export", help="Write a bound head as glTF for an engine or a ray tracer")
    export.add_argument("actor", type=Path)
    export.add_argument("field", type=Path, help="Attached field.npz the head was trained from")
    export.add_argument("checkpoint", type=Path, help="stage1.pt of the volumetric parent")
    export.add_argument("--out", type=Path, required=True, help="File to write, .glb")
    export.add_argument("--degree", type=int, choices=range(4), default=3, help="Harmonics kept for the baked color")
    export.add_argument("--ply", action="store_true", help="Also write the neutral splats as .ply")
    export.add_argument("--material", type=Path, help="Material fitted to this checkpoint by volumetric.relight")
    args = parser.parse_args(argv)
    ctx = AssetContext.from_json(args.actor)
    torch.set_num_threads(3)
    if args.mode == "export":
        from ..volumetric.splat_export import export_parent

        extra = {"degree": args.degree, "ply": args.ply, "material": args.material}
        print(export_parent(ctx, args.field, args.checkpoint, args.out, **extra))
        return
    if args.mode in ("cloud", "parent"):
        from ..volumetric.train.losses import Refinement

        refinement = Refinement(args.view_ratio, args.perceptual, args.random_backdrop, getattr(args, "normal_axis", 0.0))
    if args.mode == "cloud":
        from .field_cloud import run_cloud

        run_cloud(ctx, args.scene, args.neutral, args.out, matte=args.matte, steps=args.steps,
                  fusion=args.fusion_epochs, sh=args.sh_epochs, background=args.background,
                  error_budget=args.error_volume, refinement=refinement, hull=args.hull)
    elif args.mode == "attach":
        from .field_attach import run_attach

        run_attach(ctx, args.scene, args.neutral, args.out, args.captures, guided_surface=args.guided_surface,
                   surface_contact=args.surface_contact)
    else:
        from .field_train import run_parent

        run_parent(ctx, args.captures, args.out, align=args.align, stage1=args.stage1,
                   stage2=args.stage2, resume=args.resume, binding_only=args.binding_only,
                   predicted=args.predicted, volumetric=args.volume, closure=args.measured_closure,
                   supplement_root=args.supplement_root, error_budget=args.error_volume,
                   splat_budget=args.splats, refinement=refinement)


if __name__ == "__main__":
    main()

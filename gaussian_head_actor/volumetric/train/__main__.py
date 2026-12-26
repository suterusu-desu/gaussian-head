"""Run capture inspection or training with fully external assets."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from ..context import AssetContext
from .capture import RegisteredCapture
from .data import read_motion
from .finetune import fit_surface
from .reconstruct import fit_rest, grow_dense, refine_dense
from .register import register_temporal_tracks
from .registration_calibration import calibrated_registration
from .stages import train_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("inspect", help="Check registered views and splits without a GPU")
    check.add_argument("capture")
    for key, description in {
        "register": "Register GNM Prediction fits to an actor using calibrated views and motion",
        "fit": "Fine-tune a complete volumetric checkpoint on registered RGB and flow",
        "rest": "Fit canonical, detailed and mobile fields from an attached parent and measured hair",
        "response": "Train an initial expression response from the rest field",
        "density": "Measure response coverage and grow the canonical field",
        "refine": "Transfer a response to a dense field and train refined motion",
    }.items():
        cmd = sub.add_parser(key, help=description)
        cmd.add_argument("config")
        cmd.add_argument("capture")
        cmd.add_argument("--out", required=True, help="New or empty private output directory")
        if key == "register":
            cmd.add_argument("--flow", type=Path, required=True, help="Rendered-to-capture flow for the input driver")
            cmd.add_argument(
                "--upper-rim", type=Path, metavar="RAW_JSON",
                help="Check moving upper lip targets against GNM and the original full-head videos",
            )
            cmd.add_argument("--steps", type=int, help="Steps per pass (360 calibrated, 280 preliminary)")
            cmd.add_argument("--render-driver", type=Path, help="Driver used to render the flow reference")
            cmd.add_argument("--preliminary", action="store_true", help="First-pass registration without actor calibration")
            cmd.add_argument(
                "--prediction", action="append", nargs=2, default=[], metavar=("TAKE", "FITS"),
                help="One-based take number and calibrated GNM fits .npz. Repeat for multiple takes.",
            )
        if key == "rest":
            cmd.add_argument("--epochs", type=int, default=9)
            cmd.add_argument("--detail-epochs", type=int, default=9)
            cmd.add_argument("--angular-epochs", type=int, default=0,
                             help="Fit transported SH3 after recombination (zero skips the pass)")
        if key in ("response", "density", "refine"):
            cmd.add_argument("--rest", type=Path, help="Override the input rest field, e.g. mobile/rest.pt")
        if key in ("density", "refine"):
            cmd.add_argument("--parent", required=True, help="Initial response checkpoint on the input field")
        if key in ("fit", "response", "refine"):
            cmd.add_argument("--steps", type=int, default={"response": 4600, "refine": 7200}.get(key))
            cmd.add_argument("--seed", type=int, default=4912 if key == "refine" else 2607)
            cmd.add_argument("--rate", type=float, default=1.0)
        if key == "response":
            cmd.add_argument("--rest-tag", default="dense1")
        if key in ("response", "refine"):
            cmd.add_argument("--supplement-root", type=Path, help="Reconstruction with registered additional views")
        if key == "refine":
            cmd.add_argument("--shared-skin", action="store_true", help="Train a surface-shared skin material")
            cmd.add_argument("--dense-dir", help="Optional output directory from density")
        if key == "density":
            cmd.add_argument("--skip", type=int, default=1, help="Sample every Nth training observation")

    args = parser.parse_args()
    cap = RegisteredCapture.from_json(args.capture)
    if args.command == "inspect":
        motion = cap.sequence.paths.motion_dir / "timing.npy"
        if motion.is_file():
            read_motion(motion, cap.sequence.dyn_size)
        print(json.dumps(dict(cap.summary(), motion=motion.is_file()), indent=2))
        return
    print(json.dumps(cap.summary(), indent=2), flush=True)
    torch.set_num_threads(2)
    ctx = AssetContext.from_json(args.config)
    if getattr(args, "rest", None):
        ctx = replace(ctx, rest_field=args.rest.resolve())
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a new or empty output directory")
    seq = cap.sequence
    if args.command in ("register", "response", "refine", "density"):
        if (len(seq.split.segments), len(seq.ranges), cap.e.shape[1]) != (5, 9, 383):
            parser.error("This stage requires five takes, four holds and 383-D tracks")
    if args.command in ("response", "refine", "fit"):
        if (args.steps is not None and args.steps <= 0) or not 0 < args.rate < float("inf"):
            parser.error("Steps and rate must be positive and finite")
        if not (seq.paths.motion_dir / "timing.npy").is_file():
            parser.error("Temporal supervision requires motion_dir/timing.npy")
        params = dict(steps=args.steps, seed=args.seed, rate=args.rate)
        if args.command in ("response", "refine"):
            params["supplement_root"] = args.supplement_root
    if args.command == "register":
        if args.steps is not None and args.steps <= 0:
            parser.error("Steps must be positive")
        driver = args.render_driver or cap.driver
        if args.upper_rim is not None:
            from ...raw.measured_oral.upper_rim import prepare

            prepare(cap, args.upper_rim, out)
        if args.preliminary:
            e, g = cap.prediction_seeds(args.prediction)
            path = register_temporal_tracks(
                ctx, seq, driver, args.flow, seq.paths.motion_dir / "timing.npy",
                e, g, out, steps=args.steps or 280,
            )
        else:
            path = calibrated_registration(
                ctx, cap, driver, args.flow, args.prediction, out, steps=args.steps or 360,
            )
    elif args.command == "fit":
        path = fit_surface(ctx, cap, out, **params)
    elif args.command == "rest":
        path = fit_rest(ctx, cap, out, epochs=args.epochs, detail_epochs=args.detail_epochs,
                        angular_epochs=args.angular_epochs)
    elif args.command == "response":
        path = train_response(ctx, seq, cap.driver, out, source_tag=args.rest_tag, **params)
    elif args.command == "density":
        path = grow_dense(ctx, cap, args.parent, out, skip=args.skip)
    else:
        path = refine_dense(ctx, cap, args.parent, out, dense_dir=args.dense_dir, shared_skin=args.shared_skin, **params)
    print(path)


if __name__ == "__main__":
    main()

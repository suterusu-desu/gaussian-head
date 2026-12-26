"""Give a trained bound head a material, and light it."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ..raster import make_stage_cam, save_png, u8
from ..train.losses import FeatureLoss
from .actor import Actor, Capture, make_studio
from .fit import fit, separation
from .light import Lamp, lamp_rays
from .material import load, save
from .render import encode, picture, rasterize


def arguments():
    parser = argparse.ArgumentParser(
        prog="python -m gaussian_head_actor.volumetric.relight", description=__doc__
    )
    sub = parser.add_subparsers(dest="command", required=True)
    learn = sub.add_parser("fit", help="Separate the studio light from the material")
    learn.add_argument("capture", type=Path, help="Registered capture folder")
    learn.add_argument("--steps", type=int, default=3000)
    learn.add_argument(
        "--light",
        choices=("camera", "head"),
        default="camera",
        help="What the studio light is fixed to. Turning in front of a fixed camera "
        "and lamp is `camera`. Walking a camera around a lit head is `head`",
    )
    light = sub.add_parser("light", help="Render the head under one lamp")
    light.add_argument(
        "--toward",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Direction from the head to the lamp: X to the actor's left, Y down, "
        "-Z out of the face",
    )
    light.add_argument("--power", type=float, nargs=3, default=(3.0, 3.0, 3.0))
    light.add_argument("--distance", type=float, help="In mm. Far away by default")
    light.add_argument(
        "--radius",
        type=float,
        default=0.0,
        help="Size of the lamp: mm with --distance, otherwise radians",
    )
    light.add_argument("--yaw", type=float, default=0.0)
    light.add_argument("--pitch", type=float, default=0.0)
    light.add_argument("--exposure", type=float, default=1.0)
    light.add_argument("--size", type=int, default=720)
    light.add_argument("--picture", type=Path, required=True)
    for command in (learn, light):
        command.add_argument("--config", type=Path, required=True, help="Actor JSON")
        command.add_argument("--field", type=Path, required=True, help="field.npz")
        command.add_argument("--checkpoint", type=Path, required=True, help="stage1.pt")
        command.add_argument(
            "--material", type=Path, required=True, help="material.npz"
        )
    return parser.parse_args()


def main():
    args = arguments()
    actor = Actor(args.config, args.field, args.checkpoint)
    if args.command == "fit":
        capture, material = Capture(actor, args.capture), actor.material()
        studio = make_studio(actor, args.light)
        poses, features = capture.poses(studio), FeatureLoss.load(actor.device)
        fit(
            material,
            studio,
            poses,
            capture.sample,
            capture.cameras,
            actor.color,
            rasterize,
            actor.background,
            steps=args.steps,
            features=features,
        )
        report = separation(material, studio, *poses[0], capture.cameras, actor.color)
        save(args.material, material, studio, checkpoint=actor.identity, **report)
        print(report)
        return
    material, _, about = load(args.material, actor.device)
    if about["checkpoint"] != actor.identity:
        raise ValueError("This material was fitted to another checkpoint")
    W, K = make_stage_cam(args.yaw, args.pitch, args.size, device=actor.device)
    lamp = Lamp(
        tuple(args.toward),
        tuple(args.power),
        args.radius,
        args.distance,
        16 if args.radius else 1,
    )
    with torch.no_grad():
        pose = actor.resting(W).bent(material.normal)
        rays = lamp_rays(lamp, pose, rasterize)
        black = torch.zeros(3, device=actor.device)
        image, _ = picture(pose, material.channels(), [rays], W, K, black, args.size)
    save_png(args.picture, u8(encode(image, args.exposure)))


if __name__ == "__main__":
    main()

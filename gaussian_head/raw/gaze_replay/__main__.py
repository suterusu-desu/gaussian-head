# SPDX-License-Identifier: MIT
"""Make or render a source-driven gaze replay. Does not replace validation playback."""

from __future__ import annotations

import argparse
from pathlib import Path


def _draw(stage, packet, padding):
    import torch

    from ...volumetric.raster import u8

    e, g, w, k, torso = packet
    size = 720 + 2 * padding
    lens = k.copy()
    lens[:2, 2] += padding
    rgb, alpha = stage.render(e, g, w, lens, n=(size, size), torso=torso, return_alpha=True)
    alpha = alpha.reshape(size, size)
    border = torch.stack([x.max() for x in (alpha[:4], alpha[-4:], alpha[:, :4], alpha[:, -4:])]).max()
    if not (torch.isfinite(rgb).all() & torch.isfinite(alpha).all()):
        raise ValueError("Nonfinite gaze replay")
    if border >= 0.5 / 255.0:
        raise ValueError("Gaze replay touches the frame edge. Increase --padding")
    return u8(rgb)


def render(actor, drive, out, padding, compare):
    from ...volumetric.review import film
    from ...volumetric.stage import VolumetricStage
    from .packet import load

    if padding < 0 or out.suffix.lower() != ".mp4":
        raise ValueError("Expected nonnegative padding and a new .mp4 file")
    replay = load(actor, drive)
    stage = VolumetricStage(actor, base=0, fade=False)
    base = replay.baseline
    names = ["GLR source-driven gaze"]
    if compare:
        names.insert(0, "Registered + interpolated")
    size = 720 + 2 * padding
    with film(out, 24, size * len(names), size) as write:
        for i in range(len(base)):
            active = i in replay.changed
            image = _draw(stage, replay.packet(i), padding)
            images = [image]
            if compare:
                packet = base.e[i], base.g[i], base.W[i], base.K[i], base.torso[i]
                images.insert(0, _draw(stage, packet, padding) if active else image)
            tag = "estimated" if active else "unchanged"
            if base.check[i]:
                tag = "reserved / unchanged"
            write(images, names, f"{i:03d} / {tag}")
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    jobs = cli.add_subparsers(dest="task", required=True)
    measure = jobs.add_parser("observe", help="GNM Prediction environment, CPU")
    measure.add_argument("config", type=Path, help="The raw run's raw.json")
    fit = jobs.add_parser("fit", help="Render environment, CPU")
    fit.add_argument("--capture", type=Path, required=True)
    fit.add_argument("--observations", type=Path, required=True)
    movie = jobs.add_parser("render", help="Render environment, CUDA")
    movie.add_argument("--drive", type=Path, required=True)
    movie.add_argument("--padding", type=int, default=40, help="Add pixels on all four sides at the native lens")
    movie.add_argument("--compare", action="store_true", help="Include the unmodified source clock side by side")
    for job in (fit, movie):
        job.add_argument("actor", type=Path)
    for job in (measure, fit, movie):
        job.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.task == "observe":
        from .observe import observe

        return observe(args.config, args.out)
    if args.task == "fit":
        from .packet import fit as make_drive

        return make_drive(args.actor, args.capture, args.observations, args.out)
    return render(args.actor, args.drive, args.out, args.padding, args.compare)


if __name__ == "__main__":
    print(main())

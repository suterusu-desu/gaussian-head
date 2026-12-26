# SPDX-License-Identifier: MIT
"""Calibrate optional extended laugh effort from one registered actor and a held expression sweep."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from ...volumetric.context import AssetContext
from ...volumetric.joint_effort import identify, peak, validate
from ...volumetric.stage import VolumetricStage
from ..lower_contact import body
from .geometry import T, calibrate
from .observations import observe
from .surface import surface


@torch.no_grad()
def fit(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    ctx = AssetContext.from_json(args.actor)
    if "joint_effort" in ctx.calibration or "oral_field" not in ctx.calibration:
        raise ValueError("Use the fitted actor with oral_field and without joint_effort")
    stage = VolumetricStage(
        ctx, device="cpu", fade=False, base=0, graph=False, reuse=False, accelerate=False, verbose=False
    )
    stage.net.requires_grad_(False)
    if not stage.directional or not hasattr(stage._fitted_oral[0], "profile"):
        raise ValueError("Use a directional actor with measured rigid oral coverage")
    binding = identify(stage)
    neutral = stage.control({})[0]
    base = stage.control(peak())[0]
    ref = body(stage.net, T(np.stack([neutral[:383], base[:383]])))
    obs, raw = observe(args.sweep, args.stop, ref[0].numpy(), stage.A.r.G)
    directions, report = calibrate(stage, args.capture, obs, neutral, base, ref)
    gc.collect()
    material = surface(stage, report, obs, raw, args.landmarks)
    data = {
        "format": "joint-effort-1",
        "stop": len(raw),
        "source": obs["source_signature"],
        **binding,
        **directions,
        **material,
    }
    validate(data, stage.A.part.cpu().numpy(), base, binding)
    with args.output.open("xb") as f:
        np.savez(f, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("actor", "capture", "sweep", "landmarks", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--stop", type=int, help="Maximum development prefix length within the declared split"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv.setNumThreads(1)
    fit(args)


if __name__ == "__main__":
    main()

"""Fit a frame-independent control bank on the final actor and registered RGB takes."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.controls import VolumetricController
from ..volumetric.loader import restore_volumetric_model
from ..volumetric.train.calibrate_controls import calibrate_actor_controls
from ..volumetric.train.capture import RegisteredCapture
from .control_evidence import full_head_evidence
from .eyelids import eyelid_controls
from .lower import lower_controls
from .pipeline import _write
from .pressure import pressure_controls
from .upper import cranial_weights, elevated, quiet_brow, witnesses


def verify(path):
    control = VolumetricController(path, muscles=True)
    if np.any(control()[0]):
        raise ValueError("The controller changed neutral")
    for k, a in control.d.items():
        if a.dtype.kind in "fc" and not np.isfinite(a).all():
            raise ValueError(f"Non-finite control {k}")
    # Test composition and release without relying on any frame index.
    for b in np.linspace(0.0, 1.0, 33):
        for pose in (
            dict(blink=b, brow=1.0, gaze_y=-23.0),
            dict(smile=b, jaw=0.79),
            dict(jaw=1.0 - b, smile=1.0),
            dict(pucker=1.0, gaze_x=32.0, blink=b),
            dict(squint=b, blink_l=1.0, brow_r=-1.0),
            dict(mouth_x=2.0 * b - 1.0, jaw_x=1.0 - 2.0 * b),
        ):
            e, g = control(pose)
            if e.shape != (596,) or g.shape != (2,) or not (np.isfinite(e).all() and np.isfinite(g).all()):
                raise ValueError(f"Malformed pose {pose}")
    for row in np.eye(68, dtype="f"):
        e, g = control.openxr(row)
        if not (np.isfinite(e).all() and np.isfinite(g).all()):
            raise ValueError("Nonfinite OpenXR command")
    return len(control.d)


def calibrate(ctx, cap, folder):
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / "actions.npz"
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    if cap.e.shape[1] != 383:
        raise ValueError("Need a registered GNM performance")
    evidence = full_head_evidence(cap)
    basic = calibrate_actor_controls(ctx, cap.sequence, cap.driver, folder / "base", evidence=evidence)
    with np.load(basic, allow_pickle=False) as data:
        actions = dict(data)
    net = restore_volumetric_model(ctx, device="cpu").eval().requires_grad_(False)
    actions.update(witnesses(cap, evidence=evidence))
    actions.update(quiet_brow=quiet_brow(cap, evidence=evidence), frontalis=True, leverage=True)
    actions.update(elevated(cap, actions, net, evidence=evidence))
    print("measured gaze, canthus and brow", flush=True)
    actions.update(pressure_controls(ctx, cap, actions, net, evidence=evidence))
    print("measured fold pressure", flush=True)
    actions.update(eyelid_controls(ctx, cap, actions, evidence=evidence))
    print("calibrated blink and squint", flush=True)
    actions.update(lower_controls(ctx, cap, actions, net=net, evidence=evidence))
    print("calibrated jaw, purse and lateral actions", flush=True)
    A = net.A
    joints = np.load(ctx.resolve_subject())["joints"]
    center = float(np.mean(joints[-2:, 0]))
    actions.update(cranial_weights(A.x.detach().numpy(), A.c.detach().numpy(), A.part.numpy() == 0, center))
    # Anterior tissue transport distances in millimetres in the metric capture space.
    actions.update(
        brow_family=True,
        signed_effort=True,
        carry_elevation=True,
        brow_transition=np.asarray([3.5, 3.1, 93.3, 95.0, 0.5, 4.55], "f"),
    )
    temp = out.with_suffix(".pending.npz")
    np.savez(temp, **actions)
    total = verify(temp)
    temp.replace(out)
    _write(
        folder / "controls.json",
        dict(
            arrays=total,
            calibration_sha256=file_sha256(out),
            driver_sha256=file_sha256(cap.driver),
            checkpoint_sha256=file_sha256(ctx.checkpoint),
        ),
    )
    if evidence is not None:
        _write(folder / "control_evidence.json", evidence.receipt)
    _write(folder / "actor.json", asdict(replace(ctx, actions=out)))
    return folder / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(calibrate(AssetContext.from_json(args.actor), RegisteredCapture.from_json(args.capture), args.out))


if __name__ == "__main__":
    main()

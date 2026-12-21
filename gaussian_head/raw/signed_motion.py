# SPDX-License-Identifier: MIT
"""Optional CPU calibration of live mouth, cheek and blink controls on a full-head actor.

Run after skin_support. --release fades the semantic frown into the open jaw.
Apply before binding joint effort or a legacy oral package to changed controls.
--grin fits the free hinge to the registered laugh, extending it along the
subject's independent opening direction to retain the authored aperture.
--cheek fits lower-lid and cheek pressure from the moving smile, preserving
the calibrated lip opening. --blink interpolates the learned lid correction
along the subject's own stroke. All modes leave the source files intact.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.controls import (
    VolumetricController,
    _hermite,
    _hinge_amount,
    _signed_smile,
)
from ..volumetric.train.capture import RegisteredCapture
from .actuation_motion import _smooth
from .control_evidence import full_head_evidence
from .controls import verify
from .lower import _controller, solve
from .lower_contact import Bite, Crown, body, measure
from .pipeline import _write


def _donors(cap, actions, evidence):
    """Check the stored laugh against the training-only full-head selection."""
    if evidence is None:
        raise ValueError("Expected registered full-head performances")
    chosen = evidence.pose["laugh"]
    rows = evidence.rows[chosen[evidence.take[chosen] < 5]]
    if cap.sequence.check[rows].any():
        raise ValueError("Held exposure in laugh donors")
    measured = evidence.mean("laugh")[200:382]
    if not np.allclose(measured, actions["laugh"][200:382], atol=1e-6, rtol=0.0):
        raise ValueError("Actor laugh does not match the registered training donors")
    return evidence.receipt["laugh"]


def _bridge(knots):
    """Diffuse only the added hinge motion, with fixed neutral and peak."""
    grid = np.linspace(0.0, 1.0, 81)
    hinge = np.array([_hinge_amount(j, 1.0) for j in grid])
    # Match the support of the regularized jaw surface. The original hinge
    # is already accounted for in that surface and must be left alone.
    extra = _smooth(len(grid), 0.046) @ hinge - hinge
    return np.interp(knots, grid, extra)


def _response(actions, probes):
    """Exact deployed clipping in the forward pass, affine slope in its interior."""
    knots = actions["jaw_knots"]
    extra = _bridge(knots)
    slopes = []
    for j, effort, p in probes:
        s = _signed_smile(j, effort, release=bool(actions.get("signed_release")))
        gain = _hinge_amount(j, s, p) + _hermite(j, knots, extra) * _hinge_amount(1.0, s, p)
        slopes.append(gain * (1.0 - p))
    slope = torch.tensor(slopes, dtype=torch.float32)[:, None]
    limits = torch.tensor([3.5] * 150 + [14.0] * 32)

    def fields(delta):
        axis = delta.detach().numpy()
        return {
            "jaw_companion": actions["jaw_companion"] + axis,
            "grin_bridge": (extra[:, None] * axis).astype("f"),
        }

    def pose(delta):
        c = _controller(dict(actions, **fields(delta)))
        values = [c(jaw=j, smile=s, pucker=p)[0][:383] for j, s, p in probes]
        actual = torch.tensor(np.stack(values), dtype=torch.float32)
        active = actual[:, 200:382].abs() < limits
        return actual + F.pad(slope * active * (delta - delta.detach()), (200, 1))

    return fields, pose


@torch.no_grad()
def fit_grin(net, actions, steps=60):
    """Fit a shared 182-D interaction using measured lip and dental contacts."""
    if "grin_bridge" in actions:
        raise ValueError("Grin correction already installed")
    if not (actions.get("jaw_from_rest") and actions.get("signed_effort") and "jaw_companion" in actions):
        raise ValueError("Expected a calibrated signed mouth and independent jaw")
    probes = [
        (j, s, p)
        for j in (0.84, 0.88, 0.92, 0.96, 1.0)
        for s, p in ((0.5, 0.0), (0.75, 0.0), (1.0, 0.25), (1.0, 0.0))
    ]
    fields, pose = _response(actions, probes)
    initial = pose(torch.zeros(182))
    base = body(net, initial)
    old = measure(net, base)
    opening = torch.tensor(actions["jaw_full"], dtype=torch.float32)
    laugh = initial[-1].clone()
    laugh[200:382] = torch.tensor(actions["laugh"][200:382])
    rest, wide, donor = measure(net, body(net, torch.stack([torch.zeros_like(opening), opening, laugh])))
    if min(wide[2], donor[2]) - rest[2] <= 4.0:
        raise ValueError("Insufficient measured jaw and laugh aperture")
    extension = (old[-1, 2] - donor[2]).clamp_min(0.0) / (wide[2] - rest[2])
    if not 0.0 <= extension <= 0.5:
        raise ValueError("Requested opening is too far outside the measured laugh")

    # At full effort the free hinge has unit weight. Recover the unclipped
    # sum before computing the correction, including any saturated channels.
    target = laugh[200:382] + extension * opening[200:382]
    limits = torch.tensor([3.5] * 150 + [14.0] * 32)
    previous = actions["jaw_surface"][-1, -1] + actions["jaw_companion"]
    prior = target.clamp(-limits, limits) - opening[200:382] - torch.tensor(previous)
    reference = body(net, pose(prior))
    goal = measure(net, reference)
    goal[:, 2] = old[:, 2]
    weights = torch.tensor([1.4, 0.16, 2.1, 0.6, 0.55, 0.34, 0.24, 0.19, 0.19])
    x, y, z = net.A.r.V_rest_np.T
    skin = net.A.r.G["skin_exterior"]
    side = abs(x - x[net.A.r.G["lower_lip"]].mean())
    chin = skin & (side < 15) & (y > 97) & (z < -60)
    cheek = skin & (side > 22) & (side < 50) & (y > 12) & (y < 62) & (z < -43)
    face = skin & (y < 110)
    tongue = net.A.r.G["tongue"]
    if not all(mask.any() for mask in (chin, cheek, face, tongue)):
        raise ValueError("Incomplete anatomical support for the jaw interaction")
    crown = Crown(net)
    bite = Bite(net, crown)
    pressure = crown.violation(base)
    occlusion = bite.cost(base)

    def objective(residual):
        v = body(net, pose(prior + residual))
        shift = v - reference
        fit = ((measure(net, v) - goal).square() * weights).sum()
        tissue = 1.3 * shift[:, face].square().mean((1, 2)).sum()
        tissue += 0.2 * shift[:, tongue].square().mean((1, 2)).sum()
        tissue += 2.1 * shift[:, chin, 1].mean(1).square().sum()
        tissue += 1.4 * shift[:, cheek, 1].mean(1).square().sum()
        contact = 2.0 * (crown.violation(v) - pressure).relu().sum()
        contact += 2.2 * (bite.cost(v) - occlusion).relu().sum()
        return 0.36 * residual.square().sum() + fit + tissue + contact

    correction = prior + solve(objective, (182,), steps, tol=1e-9)
    final = measure(net, body(net, pose(correction)))
    if not torch.isfinite(final).all() or (final[:, 2] - old[:, 2]).abs().max() > 0.5:
        raise ValueError("Failed to preserve the calibrated wet lip aperture")
    receipt = {
        "extension": float(extension),
        "landmarks_mm": ["incisor_y", "incisor_z", "opening", "width", "corner_y"],
        "before": old[-1, :5].tolist(),
        "captured": donor[:5].tolist(),
        "after": final[-1, :5].tolist(),
        "peak_aperture_change_mm": float((final[:, 2] - old[:, 2]).abs().max()),
    }
    return fields(correction), receipt


def _relative(path, base):
    try:
        return Path(os.path.relpath(path, base)).as_posix()
    except ValueError:  # Assets on another Windows drive.
        return path.as_posix()


def _check_bindings(ctx, *, grin, cheek):
    """Do not emit a new action bank that invalidates an installed calibration."""
    if "joint_effort" in ctx.calibration:
        raise ValueError("Calibrate signed motion before joint_effort, which binds the entire actions file")
    if (grin or cheek) and "oral_field" in ctx.calibration:
        with np.load(ctx.resolve_calibration("oral_field"), allow_pickle=False) as package:
            # v1 always binds jaw_surface and optionally jaw_companion.
            # v2 is material-only and leaves the controller independent.
            if int(package["version"]) == 1 and (cheek or (grin and "jaw_companion" in package)):
                raise ValueError("Calibrate these mouth controls before the legacy oral_field jaw correction")


def calibrate(actor, capture, out, *, grin=False, release=False, blink=False, cheek=False):
    if not (grin or release or blink or cheek):
        raise ValueError("Select at least one of --grin, --release, --blink and --cheek")
    if out.exists():
        raise FileExistsError(out)
    settings = json.loads(actor.read_text(encoding="utf-8"))
    if "asset_hashes" in settings:
        raise ValueError("Calibrate the raw actor before packaging it")
    ctx = AssetContext.from_json(actor)
    _check_bindings(ctx, grin=grin, cheek=cheek)
    cap = RegisteredCapture.from_json(capture)
    if not ctx.actions or not ctx.checkpoint or not ctx.asset_root:
        raise ValueError("Missing calibrated actor files")
    if Path(cap.sequence.paths.scene_npz).resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    actions = VolumetricController(ctx.actions).d
    if release and actions.get("signed_release"):
        raise ValueError("Signed release already installed")
    if blink:
        from ..volumetric.blink_response import stroke

        if actions.get("blink_response"):
            raise ValueError("Blink response already installed")
        if "quiet_brow" not in actions or "blink_contact" in actions:
            raise ValueError("Need independent lid controls without a second contact curve")
        stroke(actions)
    evidence = full_head_evidence(cap)
    receipt = {
        "source": file_sha256(ctx.actions),
        "checkpoint": file_sha256(ctx.checkpoint),
        "capture": file_sha256(capture),
        "driver": file_sha256(cap.driver),
        "donors": _donors(cap, actions, evidence),
    }
    if grin or cheek:
        from ..volumetric.loader import restore_volumetric_model

        net = restore_volumetric_model(ctx, device="cpu").eval().requires_grad_(False)
    if grin:
        changes, receipt["grin"] = fit_grin(net, actions)
        actions.update(changes)
    if release:
        actions["signed_release"] = np.bool_(True)
        receipt["signed_release"] = True
    if blink:
        actions["blink_response"] = np.bool_(True)
        receipt["blink_response"] = True
    if cheek:
        from .cheek_motion import fit_cheek

        changes, receipt["cheek"] = fit_cheek(net, cap, actions, evidence)
        actions.update(changes)

    out.mkdir(parents=True, exist_ok=False)
    bank = out / "actions.npz"
    np.savez(bank, **actions)
    receipt.update(arrays=verify(bank), actions=file_sha256(bank))
    settings.update(asset_root=_relative(ctx.asset_root, out), actions=_relative(bank, ctx.asset_root))
    _write(out / "fit.json", receipt)
    _write(out / "actor.json", settings)
    return out / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--grin", action="store_true", help="Fit the open grin to the measured laugh")
    parser.add_argument("--release", action="store_true", help="Fade manual frown into full jaw opening")
    parser.add_argument("--blink", action="store_true", help="Move the learned lid correction along the blink stroke")
    parser.add_argument("--cheek", action="store_true", help="Fit cheek lift and lower-lid pressure to the moving grin")
    args = parser.parse_args()
    if not (args.grin or args.release or args.blink or args.cheek):
        parser.error("select at least one of --grin, --release, --blink and --cheek")
    torch.set_num_threads(2)
    print(calibrate(
        args.actor.resolve(), args.capture.resolve(), args.out.resolve(),
        grin=args.grin, release=args.release, blink=args.blink, cheek=args.cheek,
    ))


if __name__ == "__main__":
    main()

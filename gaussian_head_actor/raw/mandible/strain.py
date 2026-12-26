# SPDX-License-Identifier: MIT
"""Optional CPU fit for actors whose performance tracks already contain the chin lift.

Use after the whole-sensor mandible fit, only if matched raw motion shows
that extending the static correction to performances double-counts the lift.
The fitted direction depends on the subject's geometry and controller.
It makes no inference about this prerequisite from camera or file names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ...volumetric.context import AssetContext, file_sha256
from ...volumetric.mandible import Mandible
from ...volumetric.sourceclock import clock
from ...volumetric.stage import VolumetricStage
from ...volumetric.train.capture import RegisteredCapture
from ..lower_contact import body
from ..signed_motion import _relative
from .observations import training
from .surface import SCANS


def fit_strain(anchors, performances, controls):
    """Fit a signed displacement normal perpendicular to the four scan poses.

    Each performance is (native frame numbers, directly measured training
    shapes). Each control path is an ordered series of posed probe positions.
    A unit response releases the correction. Penalize changes in that response
    on adjacent frames and the complete hand-driven paths. Velocity and
    acceleration penalties never cross a take, a reserve or a sampling gap.
    """
    a = np.asarray(anchors, dtype=np.float64)
    if (a.ndim != 3 or a.shape[0] != 4 or not a.shape[1] or a.shape[2] != 3
            or not np.isfinite(a).all()):
        raise ValueError("Expected four finite chin scans")
    scale = np.sqrt(a.shape[1])

    def delta(poses):
        v = np.asarray(poses, dtype=np.float64)
        if (v.ndim != 3 or v.shape[1:] != a.shape[1:] or not len(v) or not np.isfinite(v).all()):
            raise ValueError("Invalid chin trajectory")
        return (v - a[0]).reshape(len(v), -1) / scale

    measured = delta(a[1:]).T
    if np.linalg.matrix_rank(measured) != 3:
        raise ValueError("Need three independent motions from the neutral scan")
    span = np.linalg.qr(measured)[0]

    def rows(paths):
        values, velocity, acceleration = [], [], []
        for frames, positions in paths:
            x = delta(positions)
            f = np.asarray(frames)
            if (f.shape != (len(x),) or f.dtype.kind not in "iu" or f.min() < 0
                    or np.any(f[1:] <= f[:-1])):
                raise ValueError("Expected ordered, directly observed frame numbers")
            x -= (x @ span) @ span.T
            adjacent = np.diff(f) == 1
            values.append(x)
            velocity.append(np.diff(x, axis=0)[adjacent])
            acceleration.append(np.diff(x, n=2, axis=0)[adjacent[1:] & adjacent[:-1]])
        if not values:
            raise ValueError("Missing chin trajectories")
        return np.vstack(values), np.vstack(velocity), np.vstack(acceleration)

    x, v, acc = rows(performances)
    p, dp, ddp = rows((np.arange(len(path)), path) for path in controls)
    # Least squares in RMS millimetres. Control sweeps have 40 equal
    # intervals, while performance derivatives use native frame intervals.
    gram = np.eye(x.shape[1])
    for z, weight in ((x, 1.), (p, .8), (v, 200.), (acc, 300.), (dp, 1800.), (ddp, 3500.)):
        gram += weight * (z.T @ z)
    normal = np.linalg.solve(gram, x.sum(axis=0))
    normal -= span @ (span.T @ normal)
    if not np.isfinite(normal).all() or np.median(x @ normal) <= .30:
        raise ValueError("Insufficient strain distinct from the four scans")
    return (normal / scale).reshape(a.shape[1:]).astype(np.float32)


def control_paths():
    """Probe single actions, held grins and coupled aperture sweeps."""
    paths = (
        lambda t: {"jaw": t},
        lambda t: {"smile": t},
        lambda t: {"smile": -t},
        lambda t: {"pucker": t},
        lambda t: {"smile": .77, "jaw": t},
        lambda t: {"smile": t, "jaw": t},
        lambda t: {"smile": 1., "jaw": t},
        lambda t: {"jaw": t, "pucker": t},
    )
    return [[path(t) for t in np.linspace(0., 1., 41)] for path in paths]


@torch.no_grad()
def calibrate(stage, capture):
    """Use registered geometry only. No validation or interpolated pose enters the solve."""
    model = stage.net.mandible
    anchors = model.anchors.cpu().numpy()

    def posed(expressions):
        e, inverse = np.unique(np.asarray(expressions, dtype=np.float32)[:, :383],
                               axis=0, return_inverse=True)
        batches = torch.from_numpy(e).split(10)
        vertices = torch.cat([body(stage.net, block)[:, model.probe] for block in batches])
        return vertices.numpy()[inverse.reshape(-1)]

    performances, counts = [], {}
    shots = {shot.name: shot for shot in clock(capture)}
    for index, name in enumerate(SCANS):
        shot = shots[name]
        rows = training(shot, 1)
        if not np.allclose(posed(shot.e[rows[:1]])[0], anchors[index], atol=.001, rtol=0.):
            raise ValueError("Capture does not reproduce the mandible scans")
    for name, shot in shots.items():
        if name in SCANS or name == "vertical":
            continue
        frames = training(shot, 1)
        performances.append((frames, posed(shot.e[frames])))
        counts[name] = len(frames)
    controls = [posed([stage.control(q)[0] for q in path]) for path in control_paths()]
    strain = fit_strain(anchors, performances, controls)
    return strain, {"training_rows": counts, "authored_rows": sum(map(len, controls))}


def run(actor: Path, capture: Path, out: Path):
    """Write a new raw actor and extend only its mandible archive."""
    if out.exists():
        raise FileExistsError(out)
    settings = json.loads(actor.read_text(encoding="utf-8-sig"))
    ctx = AssetContext.from_json(actor)
    if "asset_hashes" in settings or "mandible" not in ctx.calibration or ctx.asset_root is None:
        raise ValueError("Expected an unpackaged actor with a mandible calibration")
    source = ctx.calibration["mandible"]
    with np.load(source, allow_pickle=False) as data:
        if "strain" in data:
            raise ValueError("Chin strain already installed")
        bundle = dict(data)
    cap = RegisteredCapture.from_json(capture)
    if cap.sequence.paths.scene_npz.resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    stage = VolumetricStage(ctx, graph=False, base=0, fade=False, device="cpu",
                            accelerate=False, reuse=False, verbose=False)
    bundle["strain"], receipt = calibrate(stage, cap)
    Mandible(bundle, "cpu")
    receipt.update(source=file_sha256(source), capture=file_sha256(capture),
                   driver=file_sha256(cap.driver), actions=file_sha256(ctx.actions))
    out.mkdir(parents=True, exist_ok=False)
    target = out / "mandible.npz"
    np.savez(target, **bundle)
    receipt["mandible"] = file_sha256(target)
    settings["asset_root"] = _relative(ctx.asset_root, out)
    settings["calibration"]["mandible"] = _relative(target, ctx.asset_root)
    (out / "fit.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    (out / "actor.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return out / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(run(args.actor.resolve(), args.capture.resolve(), args.out.resolve()))


if __name__ == "__main__":
    main()

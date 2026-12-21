# SPDX-License-Identifier: MIT
"""Optional offline GLR capture of chin travel, independent of neck tracking.

Install adds an actor-bound capability. It never changes default motion.
Extract consumes a single continuous shot with matched pinhole cameras,
GLR ViT-L observations and the actual expression coefficients being driven.
The resulting millimetre packet can be replayed from any camera. No images,
driver updates, training or changes to the capture's frame split are involved.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.mandible import basis
from ..volumetric.sagittal import CHANNELS, LIMITS, signature
from ..volumetric.stage import VolumetricStage
from .lower_contact import body
from .precision import check_glr, sensor_sigmas
from .signed_motion import _relative


def _projection(x, w, k):
    rotation = w[:, :3, :3]
    v = x @ rotation.swapaxes(-1, -2) + w[:, None, :3, 3]
    if np.any(v[:, :, 2] <= 1.):
        raise ValueError("Chin landmarks are outside camera support")
    normalized = v[:, :, :2] / v[:, :, 2:]
    focal = k.diagonal(axis1=1, axis2=2)[:, None, :2]
    uv = focal * normalized + k[:, None, :2, 2] - .5
    jac = (rotation[:, None, :2, :] - normalized[..., None] * rotation[:, None, 2:3, :])
    jac *= (focal / v[:, :, 2:])[..., None]
    return uv, jac


def _gate(t):
    s = np.clip(t, 0., 1.)
    return s*s*(3. - 2.*s)


def chin_drive(predicted, xy, sigma, W, K, neutral, smoothing=0.):
    """Estimate unmodelled down/back travel (mm) from chin measurements alone.

    predicted is the articulated actor's corresponding set of GNM skin vertices
    in millimetres, including the calibrated mandibular change. xy and sigma share the
    sensor and frame order of K and W. neutral is a mask of reference poses for
    registration bias. Do not cross cuts. smoothing is in samples, offline only.
    The posterior channel fades to zero when the image cannot constrain depth.
    """
    x, p, s, w, k = (np.asarray(a, dtype=np.float64) for a in (predicted, xy, sigma, W, K))
    ref = np.asarray(neutral)
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[1] < 6 or x.shape[0] < 3:
        raise ValueError("Expected a sequence of at least six chin landmarks")
    n, m = x.shape[:2]
    if (p.shape != (n, m, 2) or s.shape != (n, m) or w.shape != (n, 4, 4)
            or k.shape != (n, 3, 3) or ref.dtype.kind != "b" or ref.shape != (n,)
            or ref.sum() < 3 or not 0. <= smoothing <= n):
        raise ValueError("Inconsistent chin observation or neutral rows")
    rotation = w[:, :3, :3]
    if (not all(np.isfinite(a).all() for a in (x, p, s, w, k)) or np.any(s < 0.)
            or np.any(k[:, (0, 1), (0, 1)] < 1.)
            or not np.allclose(w[:, 3], (0., 0., 0., 1.), atol=1.e-5)
            or not np.allclose(k[:, 2], (0., 0., 1.), atol=1.e-5)
            or not np.allclose(k[:, (0, 1), (1, 0)], 0., atol=1.e-5)
            or not np.allclose(rotation @ rotation.swapaxes(1, 2), np.eye(3), atol=1.e-3)
            or np.any(np.linalg.det(rotation) < 0.)):
        raise ValueError("Invalid GLR observations or pinhole camera")
    # Lift static registration bias to the minimum-length correction in the
    # tangent plane of each measured ray. Reproject it under the current W.
    uv, jac = _projection(x, w, k)
    lift = np.linalg.pinv(jac[ref]) @ (p[ref]-uv[ref])[..., None]
    prior = np.median(lift[..., 0], axis=0)
    base = x + prior
    # Pixel scale from the two nonzero singular values of the projection.
    px = np.sqrt((jac*jac).sum((2, 3))*.5)
    confidence = 1. / (1. + (s / (1.4*px))**2 + (np.linalg.norm(prior, axis=1)/6.)**2)
    confidence[s > 8.*px] = 0.
    if np.any(np.sum(confidence > .08, axis=1) < 6):
        raise ValueError("Too few reliable chin observations")
    delta = np.zeros((n, 2))
    for _ in range(5):
        moving = base.copy()
        moving[:, :, 1:] += delta[:, None, :]
        pred, j = _projection(moving, w, k)
        j = j[..., 1:] / px[..., None, None]
        err = (p - pred) / px[..., None]
        weight = confidence / np.sqrt(1. + (err*err).sum(2)/4.)
        weight /= weight.sum(1, keepdims=True)
        # Solve for absolute displacement at the current linearization.
        target = err + np.einsum("nmij,nj->nmi", j, delta)
        h = np.einsum("nmij,nmik,nm->njk", j, j, weight)
        b = np.einsum("nmij,nmi,nm->nj", j, target, weight)
        if np.any(h[:, 0, 0] < .25):
            raise ValueError("Downward travel is not observable")
        # Eliminate the downward component before measuring independent
        # depth information. A frontal ray must not invent jaw retraction.
        y = h[:, 0, 0] + .005
        a = h[:, 1, 0]
        depth = np.maximum(h[:, 1, 1]-a*a/h[:, 0, 0], 0.)
        confidence_z = _gate((np.sqrt(depth)-.05)/.33)
        delta[:, 1] = confidence_z*(b[:, 1]-b[:, 0]*a/y)/(h[:, 1, 1] - a*a/y + .005)
        delta[:, 0] = (b[:, 0]-a*delta[:, 1])/y
    if smoothing:
        delta = gaussian_filter1d(delta, smoothing, axis=0)
    delta -= np.median(delta[ref], axis=0)
    delta[:, 1] *= confidence_z
    return delta.astype(np.float32)


def prepare(chin, neck=None):
    """Convert raw displacement residuals to bounded authored millimetres.

    Dampen small residuals monotonically about zero. The lower neck may
    be tracked independently (down/back in skull-relative millimetres).
    Its displacement compresses rather than translating the full throat.
    """
    c = np.asarray(chin, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != 2 or not len(c) or not np.isfinite(c).all():
        raise ValueError("Invalid chin motion")
    commands = np.zeros((len(c), 4))
    commands[:, :2] = c * _gate(np.abs(c)/.8)
    if neck is not None:
        n = np.asarray(neck, dtype=np.float64)
        if n.shape != c.shape or not np.isfinite(n).all():
            raise ValueError("Expected two finite lower-neck tracking channels")
        ny, nz = (n * _gate(np.abs(n)/.7)).T
        commands[:, 2] = .39*np.maximum(nz, 0.) + .82*np.maximum(ny, 0.)
        commands[:, 3] = .87*nz
    low, high = np.asarray(LIMITS).T
    limited = np.clip(commands, low, high)
    return limited.astype(np.float32), limited != commands


def install(actor, out):
    """Make a distinct, opt-in raw actor. Existing assets remain in place."""
    if out.exists():
        raise FileExistsError(out)
    ctx = AssetContext.from_json(actor)
    settings = json.loads(actor.read_text(encoding="utf-8-sig"))
    if ("asset_hashes" in settings or "sagittal" in ctx.calibration or "mandible" not in ctx.calibration
            or ctx.asset_root is None or ctx.checkpoint is None):
        raise ValueError("Expected an unpackaged mandible actor without a sagittal drive")
    binding = signature(ctx, ctx.checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    target = out / "sagittal.npz"
    np.savez(target, **binding)
    settings["asset_root"] = _relative(ctx.asset_root, out)
    settings["calibration"]["sagittal"] = _relative(target, ctx.asset_root)
    (out / "actor.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return out / "actor.json"


@torch.no_grad()
def probes(stage, e, lm):
    """Observe the actor's own skin vertices under each supplied performance."""
    if (e.ndim != 2 or e.shape[1] < 383 or not np.isfinite(e).all() or lm.shape != (729,)
            or lm.dtype.kind not in "iu" or lm.min() < 0 or lm.max() >= len(stage.A.r.V_rest)
            or len(np.unique(lm)) != 729):
        raise ValueError("Expected GNM expressions and 729 distinct GLR vertex indices")
    with np.load(stage.ctx.resolve_gnm_model(), allow_pickle=False) as g:
        skin = g["vertex_groups"][list(g["vertex_group_names"]).index("skin_exterior")][lm] > .5
    neutral = body(stage.net, torch.zeros((1, 383)))[0]
    rest = neutral[lm].numpy()
    x, y, z = rest.T
    chin = skin & (y > 95.) & (np.abs(x-4.) < 25.) & (z < -55.)
    if chin.sum() < 6:
        raise ValueError("Missing exterior chin landmarks")
    model = stage.net.mandible
    # The splats already move relative to the rig. Evaluate that change at
    # the landmarks before solving the residual, including any strain guard.
    def shape(v):
        return model.estimate(v) * model.confidence(v)

    anchor = shape(neutral.index_copy(0, model.probe, model.anchors[0]))
    chart = torch.as_tensor(basis(rest[chin]), dtype=neutral.dtype)
    points, surface = [], []
    for batch in torch.as_tensor(e[:, :383], dtype=torch.float32).split(8):
        v = body(stage.net, batch)
        delta = (torch.stack([shape(p) for p in v]) - anchor) @ chart.T
        predicted = v[:, lm[chin]]
        predicted[:, :, 1] += delta
        points.append(predicted.numpy())
        surface.append(delta.numpy())
    return chin, np.concatenate(points), np.concatenate(surface)


def extract(actor, glr, poses, out, *, size=(720, 720), smoothing=0.):
    """Extract a per-performance command packet. Never alter the actor or inputs."""
    if out.exists():
        raise FileExistsError(out)
    if len(size) != 2 or min(size) < 1 or out.suffix != ".npz":
        raise ValueError("Expected positive sensor dimensions and a .npz output path")
    with np.load(glr, allow_pickle=False) as a:
        check_glr(a)
        lm, xy, sigma = a["lm"], a["xy"], a["sigma"]
    with np.load(poses, allow_pickle=False) as a:
        e, w, k, ref = a["e"], a["W"], a["K"], a["neutral"]
        neck = a.get("neck_tracking")
    if (e.ndim != 2 or len(e) < 3 or xy.shape != (len(e), 729, 2) or sigma.shape != xy.shape[:2]
            or not np.isfinite(sigma).all() or (sigma < 0.).any() or not np.isfinite(xy).all()):
        raise ValueError("Expected one matched set of GLR observations per pose")
    stage = VolumetricStage(actor, graph=False, base=0, fade=False, device="cpu",
                            accelerate=False, reuse=False, verbose=False)
    if not hasattr(stage.net, "sagittal"):
        raise ValueError("Install the optional sagittal drive first")
    mask, predicted, surface = probes(stage, e, lm)
    uncertainty = sensor_sigmas(xy[:, mask], sigma[:, mask], size=size)
    chin = chin_drive(predicted, xy[:, mask], uncertainty, w, k, ref, smoothing)
    values, clipped = prepare(chin, neck)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as stream:
        np.savez(stream, sagittal=values, channels=CHANNELS, clipped=clipped, chin=chin, surface=surface,
                 tracked_neck=neck is not None, smoothing=smoothing, size=size, glr=file_sha256(glr),
                 poses=file_sha256(poses), actor=file_sha256(actor))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    setup = commands.add_parser("install", help="Enable explicit controls on a new raw actor.")
    motion = commands.add_parser("extract", help="Estimate motion from a registered GLR shot.")
    for command in (setup, motion):
        command.add_argument("actor", type=Path)
        command.add_argument("--out", type=Path, required=True)
    motion.add_argument("--glr", type=Path, required=True,
                        help="NPZ with lm (729 GNM indices), xy (N,729,2), sigma (N,729), preset, refinement_steps.")
    motion.add_argument("--poses", type=Path, required=True,
                        help="NPZ with e, W, K, neutral (N bool), optional neck_tracking (N,2 mm down/back).")
    motion.add_argument("--size", type=int, nargs=2, default=(720, 720), metavar=("WIDTH", "HEIGHT"))
    motion.add_argument("--smoothing", type=float, default=0., help="Offline Gaussian sigma in samples.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "install":
        print(install(args.actor.resolve(), args.out.resolve()))
    else:
        print(extract(args.actor.resolve(), args.glr, args.poses, args.out.resolve(),
                      size=tuple(args.size), smoothing=args.smoothing))


if __name__ == "__main__":
    main()

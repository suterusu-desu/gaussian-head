# SPDX-License-Identifier: MIT
"""Fit a co-moving profile and its appearance from the complete neutral turn."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from ...volumetric.anterior import Anterior, features, incidence
from ...volumetric.context import AssetContext
from ...volumetric.raster import T, project, smooth
from ...volumetric.stage import VolumetricStage
from ..signed_motion import _relative
from .envelope import coverage, intersection, layout, surface
from .observations import SHOTS, plan
from .projection import _field, exposures


def orbit(root):
    p = plan(root, "horizontal")
    if (len(np.unique(p["row"])) != len(p["row"])
            or any(np.ptp(p[k], axis=0).max() > 1.e-5 for k in ("e", "g", "torso"))
            or any((sign*p["W"][:, 2, 0] > .86).sum() < 4 for sign in (-1, 1))):
        raise ValueError("Expected one fixed neutral performance with both profiles visible")
    return p


def neighbourhood(points):
    distance, nb = cKDTree(points).query(points, k=10, workers=2)
    w = np.exp(-.5*(distance/.75)**2)
    w[:, 0] = 0.
    return nb, (w/w.sum(1, keepdims=True).clip(1.e-12)).astype(np.float32)


@torch.no_grad()
def shape(ctx, root, out, assets):
    p = orbit(root)
    stage = VolumetricStage(ctx, device="cpu", graph=False, accelerate=False, reuse=False,
                            base=0, fade=False, verbose=False)
    stage.load(*(p[k][0] for k in ("e", "g", "W", "torso")))
    X = stage.net.field(stage.e, stage.g, stage.W, fade=False)[0][0].numpy()
    part = stage.A.part.numpy()
    exterior = (coverage(X) > .0001) & np.isin(part, [0, 4, 5])
    points = X[exterior]

    def cameras():
        for i, W, K in zip(p["frame"], p["W"], p["K"]):
            if abs(W[2, 0]) > .39:
                mask = np.load(root / "horizontal" / f"{i}.npy", allow_pickle=False)[:, :, 5] > 127
                yield mask, W, K

    depth = intersection(points, cameras())
    graph = surface(points, depth)
    bundle = layout(X, stage.A.x.numpy(), part, graph)
    Anterior(bundle, stage.A)
    neutral = X[bundle["ids"]]
    nb, w = neighbourhood(neutral)
    out.mkdir(exist_ok=False, parents=True)
    np.savez(out / "shape.npz", **bundle)
    np.savez(out / "adjacent.npz", nb=nb, w=w, neutral=neutral)
    (out / "inputs.json").write_text(json.dumps(assets, indent=2), encoding="utf-8")
    print("Active sites", len(nb), "mm p50/95/max", np.percentile(bundle["shift"], [50, 95, 100]))


def solve(moments, rhs, nb, weights, *, moving=False):
    def local(t):
        result = torch.empty_like(t)
        for i in range(0, len(t), 2560):
            h = slice(i, i+2560)
            mean = (weights[h, None] @ t[nb[h]].flatten(2)).reshape_as(t[h])
            result[h] = t[h] + (.29 if moving else .32)*mean
        return result

    H = local(moments)
    if moving:
        prior = H.new_tensor([.004, .004, .01, .01, .013, .013, .013,
                              .015, .005, .008, .008, .008, .009, .01])
        strength = H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True)
        penalty = (strength + .25)*prior + .022
    else:
        prior = H.new_tensor([.01, .013, .017, .028, .04, .04, .034, .033, .049, .033, .028])
        penalty = (H[:, 0, :1] + .5)*prior[None, :] + .04
    return torch.linalg.solve(H + torch.diag_embed(penalty), local(rhs))


def signal(raw, a, old, now):
    """Use the raw backing for comparison. Preserve existing accurate detail."""
    truth = raw[:, :, :3]
    foreground = smooth((a[:, :, 0]-.56)/.39) * smooth((.44-raw[:, :, 3])/.38)
    error = (truth-old).abs().mean(2)
    authority = 1./(1.+(error/.071)**2)
    activity = (now-old).abs().mean(2)
    degrade = (now-truth).abs().mean(2)-error
    w = (.23+.77*smooth(activity/.023)+.28*smooth(degrade/.041))*raw[:, :, 4]*foreground
    residual = torch.lerp(truth, old, .94*authority[:, :, None])-now
    w *= 1./(1.+(residual.abs().mean(2)/.23)**2)
    return torch.cat((w[:, :, None], w[:, :, None]*residual), 2)


def light(ctx, root, out):
    """Alternate native visibility and a regularized inverse radiance solve."""
    stage = VolumetricStage(ctx, graph=True, base=0, fade=False, verbose=False)
    A = stage.A
    with np.load(out / "shape.npz", allow_pickle=False) as data:
        shape_data = dict(data)
    with np.load(out / "adjacent.npz", allow_pickle=False) as data:
        nb = torch.as_tensor(data["nb"], dtype=torch.long, device=stage.device)
        weights = T(data["w"])
        neutral = data["neutral"]
    tag = torch.zeros((len(A.x), 4), device=stage.device, requires_grad=True)
    level = {k: v[::2] for k, v in orbit(root).items()}
    moving = {}
    for name in SHOTS[1:]:
        sweep = plan(root, name)
        step = 1 if name == "vertical" else 3
        moving[name] = {k: v[::step] for k, v in sweep.items()}
    for dynamic, plans in ((False, {"horizontal": level}), (True, moving)):
        m = Anterior(shape_data, A)
        idx = m.ids
        coefficients = m.cross if dynamic else m.coeff
        n = coefficients.shape[1]
        for iteration in range(3):
            H = torch.zeros((len(idx), n, n), device=stage.device)
            b = torch.zeros_like(coefficients)
            for name, p in plans.items():
                for j, image in exposures(root, p, name):
                    field = _field(stage, p, j)
                    W, K, plate = stage.W, T(p["K"][j]), T(p["color"][j])
                    size = image.shape[1], image.shape[0]
                    x, C, o, c = field
                    old = project(x, None, None, o, c, W, K, plate, size, A.eps, cov=C)[0]
                    x, C, o, c = m.apply(field, W)
                    now, alpha, probes, _ = project(x, None, None, o, c, W, K, plate, size, A.eps, tag, cov=C)
                    with torch.no_grad():
                        target = signal(T(image)/255., alpha, old, now)
                    measure = torch.autograd.grad(probes, tag, target.contiguous())[0][idx]
                    if dynamic:
                        weight, motion = m.confidence(field[0])
                        phi = incidence(W, field[3][idx], weight, motion)*weight[:, None]
                    else:
                        phi = features(W, field[3][idx])
                    H.addcmul_(phi[:, :, None], measure[:, None, :1]*phi[:, None, :])
                    b.addcmul_(phi[:, :, None], measure[:, None, 1:])
            if H.diagonal(dim1=1, dim2=2).sum() <= 0.:
                raise ValueError("No visible profile")
            coefficients += (1.6 if dynamic else 1.38)*solve(H, b, nb, weights, moving=dynamic)
            if not torch.isfinite(coefficients).all():
                raise ValueError("Invalid profile radiance")
            print("Moving" if dynamic else "Level", iteration+1, float(coefficients.abs().max()), flush=True)
        if not dynamic:
            shape_data.update(neutral=neutral, coeff=m.coeff.cpu().numpy(),
                              cross=np.zeros((len(idx), 14, 3), dtype=np.float32))
    np.savez(out / "light.npz", coeff=m.coeff.cpu().numpy(), cross=m.cross.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("shape", "light", "finish"))
    parser.add_argument("actor", type=Path)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv.setNumThreads(1)
    torch.set_num_threads(2)
    actor, root, out = args.actor.resolve(), args.observations.resolve(), args.out.resolve()
    config = json.loads(actor.read_text(encoding="utf-8-sig"))
    ctx = AssetContext.from_json(actor)
    assets = ctx.actor_hashes()
    prior = json.loads((root / "observations.json").read_text(encoding="utf-8"))["assets"]
    if (ctx.asset_root is None or "asset_hashes" in config or "profile" in ctx.calibration
            or any(assets.get(k) != v for k, v in prior.items())):
        raise ValueError("Expected the same unpackaged actor used for the jaw exposures")
    if args.step == "shape":
        shape(ctx, root, out, assets)
        return
    if json.loads((out / "inputs.json").read_text(encoding="utf-8")) != assets:
        raise ValueError("Profile actor changed since the shape fit")
    if args.step == "light":
        light(ctx, root, out)
        return
    target = out / "profile.npz"
    with np.load(out / "shape.npz", allow_pickle=False) as data:
        bundle = dict(data)
    with np.load(out / "adjacent.npz", allow_pickle=False) as data:
        bundle["neutral"] = data["neutral"]
    with np.load(out / "light.npz", allow_pickle=False) as data:
        for name, count, limit in (("coeff", 11, 4.), ("cross", 14, 8.)):
            coeff = data[name]
            if (coeff.shape != (len(bundle["ids"]), count, 3) or coeff.dtype != np.float32
                    or not np.isfinite(coeff).all() or np.abs(coeff).max() > limit):
                raise ValueError("Missing or invalid profile radiance")
            bundle[name] = coeff
    np.savez(target, version=2, checkpoint=assets["checkpoint"], field=assets["rest"], **bundle)
    config["asset_root"] = _relative(ctx.asset_root, out)
    config.setdefault("calibration", {})["profile"] = _relative(target, ctx.asset_root)
    (out / "actor.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(out / "actor.json", flush=True)


if __name__ == "__main__":
    main()

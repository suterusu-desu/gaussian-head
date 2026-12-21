# SPDX-License-Identifier: MIT
"""Fit a normal optical-depth field to the visible neck without changing layout."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.spatial import cKDTree

from ...volumetric.anterior import elevation
from ...volumetric.context import AssetContext
from ...volumetric.raster import T, project, smooth
from ...volumetric.stage import VolumetricStage
from ...volumetric.throat import Throat, features, transport
from ..signed_motion import _relative
from .observations import plan
from .polar import cast, hull, layout, observations
from .profile import orbit, signal
from .projection import _field, exposures


@torch.no_grad()
def prepare(ctx, root, out, assets):
    p = orbit(root)
    stage = VolumetricStage(ctx, device="cpu", graph=False, accelerate=False, reuse=False,
                            base=0, fade=False, verbose=False)
    stage.load(*(p[k][0] for k in ("e", "g", "W", "torso")))
    state = stage.net.field(stage.e, stage.g, stage.W, fade=False)[0]
    X, C = (q.numpy() for q in state[:2])

    def raw(j):
        return np.load(root / "horizontal" / f'{p["frame"][j]}.npy', allow_pickle=False)

    def sample(j):
        return cast(raw(j), p["W"][j], p["K"][j])

    with ThreadPoolExecutor(max_workers=4) as pool:
        radius, confidence = hull(np.stack(list(pool.map(sample, range(len(p["frame"]))))))
    data = layout(X, C, stage.A.part.numpy(), stage.A.x.numpy(), radius, confidence)
    points = X[data["ids"]]
    n = len(points)
    data.update(delta=np.zeros((n, 9), np.float32), light=np.zeros((n, 11, 3), np.float32),
                cross=np.zeros((n, 8, 3), np.float32))
    Throat(data, stage.A)
    dist, nb = cKDTree(points).query(points, k=12, workers=2)
    weights = np.exp(-.5*dist**2)
    weights[:, 0] = 0.
    weights /= weights.sum(1, keepdims=True).clip(1.e-9)
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "layout.npz", **data)
    np.savez(out / "adjacent.npz", nb=nb, weights=weights.astype(np.float32))

    def record(j):
        image = raw(j)
        idx, alpha, budget = observations(points, data["weight"], image, p["W"][j], p["K"][j])
        if len(idx) < 60 or budget.sum() < 65.:
            return 0
        np.savez(out / f"rays-{j}.npz", idx=idx, alpha=alpha, budget=budget, size=image.shape[1::-1])
        return len(idx)

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(record, range(len(p["frame"]))))
    if np.count_nonzero(counts) < 8:
        raise ValueError("Too few measured throat boundaries")
    (out / "inputs.json").write_text(json.dumps(assets, indent=2), encoding="utf-8")
    print("Throat sites", n, "views", np.count_nonzero(counts), "rays", sum(counts), flush=True)


def silhouette_loss(alpha, target, prior, weight):
    """Prefer a sharp single boundary and retain known opaque skin."""
    residual = alpha-target
    error = torch.sqrt(residual.square()+.0002)
    blur = alpha*(1.-alpha)
    damage = (residual.abs()-(prior-target).abs()-.01).relu()
    solid = (target > .985) & (prior > .988)
    erosion = (alpha-prior).abs()*solid
    return ((error+.10*blur+.48*damage+1.25*erosion)*weight).sum()/weight.sum().clamp_min(1400.)


def composite(background, layer):
    """Background here means all *unchanged* splats, including occluders.

    Only for alpha. The product of transmittances commutes. RGB uses the
    complete sorted field in the subsequent appearance fit.
    """
    return background + (1.-background)*layer


@torch.no_grad()
def rays(stage, m, p, out):
    """Cache only the exposed points and rays needed by the opacity optimizer."""
    records = []
    for j in range(len(p["frame"])):
        path = out / f"rays-{j}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            size = tuple(map(int, data["size"]))
            q = torch.as_tensor(data["idx"], device=stage.device)
            target, budget = T(data["alpha"]), T(data["budget"])
        X, C, o, c = _field(stage, p, j)
        W, K = T(p["W"][j]), T(p["K"][j])
        i = m.ids

        def alpha(x, cov, opacity, rgb, *, view=W, lens=K, shape=size, pixels=q):
            result = project(x, None, None, opacity, rgb, view, lens, stage.A.bg,
                             shape, stage.A.eps, cov=cov)
            return result[1].reshape(-1)[pixels]

        fixed = alpha(X, C, o.index_fill(0, i, 0.), c)
        cloud = (X[i], C[i], o[i])
        prior = composite(fixed, alpha(*cloud, c[i]))
        records.append((W, K, q, target, budget, fixed, prior, cloud, size))
    if len(records) < 8:
        raise ValueError("Insufficient measured views")
    return records


def fit(ctx, root, out):
    stage = VolumetricStage(ctx, graph=True, base=0, fade=False, verbose=False)
    with np.load(out / "layout.npz", allow_pickle=False) as data:
        m = Throat(data, stage.A)
    records = rays(stage, m, orbit(root), out)
    delta = m.delta.requires_grad_()
    opt = torch.optim.Adam([delta], lr=.042, eps=1.e-9, betas=(.86, .988))
    cost = delta.new_tensor([.016, .003, .002, .001, .001, .001, .001, .001, .001])
    rng = np.random.default_rng(455)
    for epoch in range(12):
        rng.shuffle(records)
        losses = []
        opt.param_groups[0]["lr"] = .042*(.10+.90*(1.+np.cos(np.pi*epoch/12.))*.5)
        for W, K, q, target, budget, fixed, prior, cloud, size in records:
            opt.zero_grad(set_to_none=True)
            x, C, o = transport(*cloud, W, m.normal, m.weight, delta)
            layer = project(x, None, None, o, m.normal, W, K, stage.A.bg, size, stage.A.eps, cov=C)[1]
            alpha = composite(fixed, layer.reshape(-1)[q])
            loss = silhouette_loss(alpha, target, prior, budget) + (delta.square()*cost).mean(0).sum()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite optical depth")
        print("Optical depth", epoch+1, len(losses), float(torch.stack(losses).mean()), flush=True)
    np.save(out / "depth.npy", delta.detach().cpu().numpy(), allow_pickle=False)


def tissue(raw, alpha, old, now):
    """Backproject true skin rays. Hold fine material that already fits."""
    truth = raw[:, :, :3]
    clear = smooth((.24-raw[:, :, 3])/.21)*raw[:, :, 4]
    clear *= smooth((truth[:, :, 0]-truth[:, :, 2]-.027)/.07)
    visible = smooth((alpha[:, :, 0]-.38)/.54)
    prior = (old-truth).abs().mean(2)
    need = smooth(((now-old).abs().mean(2)-.0035)/.085)
    trust = smooth((alpha[:, :, 0]-.95)/.045)/(1.+(prior/.062)**2)
    damage = (now-truth).abs().mean(2)-prior
    weight = (.15+.85*need+.36*smooth(damage/.13))*visible*clear
    residual = truth+.84*trust[:, :, None]*(old-truth)-now
    return torch.cat((weight[:, :, None], weight[:, :, None]*residual), 2)


def solve(H, b, nb, weights, vertical):
    def pool(t):
        result = torch.empty_like(t)
        for i in range(0, len(t), 2048):
            h = slice(i, i+2048)
            mean = (weights[h, None] @ t[nb[h]].flatten(2)).reshape_as(t[h])
            result[h] = t[h] + .28*mean
        return result

    H = pool(H)
    if vertical:
        freq = H.new_tensor([.004, .004, .01, .01, .013, .013, .013, .015])
        strength = H.diagonal(dim1=1, dim2=2).amax(1, keepdim=True)
        penalty = (strength+.25)*freq + .022
    else:
        freq = H.new_tensor([.008, .012, .012, .04, .035, .06, .06, .045, .06, .045, .045])
        penalty = (H[:, 0, :1]+1.)*freq + .052
    return torch.linalg.solve(H+torch.diag_embed(penalty), pool(b))


def light(ctx, root, out):
    stage = VolumetricStage(ctx, graph=True, base=0, fade=False, verbose=False)
    A = stage.A
    with np.load(out / "layout.npz", allow_pickle=False) as data:
        layout_data = dict(data)
    layout_data.update(delta=np.load(out / "depth.npy", allow_pickle=False))
    m = Throat(layout_data, A)
    with np.load(out / "adjacent.npz", allow_pickle=False) as data:
        nb = torch.as_tensor(data["nb"], device=stage.device)
        weights = T(data["weights"])
    tag = torch.zeros((len(A.x), 4), device=stage.device, requires_grad=True)
    for name, iterations in (("horizontal", 5), ("vertical", 4)):
        vertical = name == "vertical"
        p = plan(root, name)
        if vertical:
            p = {k: v[::2] for k, v in p.items()}
        coef = m.cross if vertical else m.light
        for epoch in range(iterations):
            H = torch.zeros((len(m.ids), coef.shape[1], coef.shape[1]), device=stage.device)
            b = torch.zeros_like(coef)
            for j, raw in exposures(root, p, name):
                field = _field(stage, p, j)
                x, C, o, c = field
                W, K, plate = stage.W, T(p["K"][j]), T(p["color"][j])
                size = raw.shape[1], raw.shape[0]
                old = project(x, None, None, o, c, W, K, plate, size, A.eps, cov=C)[0]
                y, cov, opacity, rgb = m.apply(field, W)
                now, alpha, probes, _ = project(y, None, None, opacity, rgb, W, K,
                                                 plate, size, A.eps, tag, cov=cov)
                with torch.no_grad():
                    target = (signal if vertical else tissue)(T(raw)/255., alpha, old, now)
                measure = torch.autograd.grad(probes, tag, target.contiguous())[0][m.ids]
                phi = (elevation if vertical else features)(W, c[m.ids])
                H.addcmul_(phi[:, :, None], measure[:, None, :1]*phi[:, None, :])
                b.addcmul_(phi[:, :, None], measure[:, None, 1:])
            if H.diagonal(dim1=1, dim2=2).sum() <= 0.:
                raise ValueError("No visible throat")
            coef += (1.6 if vertical else 1.2)*solve(H, b, nb, weights, vertical)
            if not torch.isfinite(coef).all():
                raise ValueError("Invalid neck radiance")
            print(name, epoch+1, float(coef.abs().max()), flush=True)
    np.savez(out / "light.npz", light=m.light.cpu().numpy(), cross=m.cross.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "fit", "light", "finish"))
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
    if (ctx.asset_root is None or "asset_hashes" in config or "throat" in ctx.calibration
            or any(assets.get(k) != v for k, v in prior.items())):
        raise ValueError("Expected the same unpackaged actor used for the jaw exposures")
    if args.step == "prepare":
        prepare(ctx, root, out, assets)
        return
    if json.loads((out / "inputs.json").read_text(encoding="utf-8")) != assets:
        raise ValueError("Actor changed during the throat fit")
    if args.step == "fit":
        fit(ctx, root, out)
    elif args.step == "light":
        light(ctx, root, out)
    else:
        with np.load(out / "layout.npz", allow_pickle=False) as data:
            bundle = dict(data)
        bundle["delta"] = np.load(out / "depth.npy", allow_pickle=False)
        with np.load(out / "light.npz", allow_pickle=False) as data:
            bundle.update(light=data["light"], cross=data["cross"])
        for key, size, limit in (("delta", (9,), 10.), ("light", (11, 3), 6.), ("cross", (8, 3), 6.)):
            a = bundle[key]
            if (a.shape != (len(bundle["ids"]), *size) or a.dtype != np.float32
                    or not np.isfinite(a).all() or np.max(np.abs(a)) > limit):
                raise ValueError("Bad throat calibration " + key)
        target = out / "throat.npz"
        np.savez(target, version=1, checkpoint=assets["checkpoint"], field=assets["rest"], **bundle)
        config["asset_root"] = _relative(ctx.asset_root, out)
        config.setdefault("calibration", {})["throat"] = _relative(target, ctx.asset_root)
        (out / "actor.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(out / "actor.json", flush=True)


if __name__ == "__main__":
    main()

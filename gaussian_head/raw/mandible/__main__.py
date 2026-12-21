# SPDX-License-Identifier: MIT
"""Fit the underside of the chin from the registered raw full-head project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from ...volumetric.context import AssetContext
from ...volumetric.mandible import Mandible
from ..signed_motion import _relative
from .observations import prepare


def radiance(points, moments, rhs):
    """Regularize angular responses by well observed neighbours in material space."""
    n = len(points)
    if n < 2 or moments.shape != (n, 13, 13) or rhs.shape != (n, 13, 3):
        raise ValueError("Incomplete skin observations")
    dist, nb = cKDTree(points).query(points, k=min(n, 20), workers=2)
    weights = np.exp(-.5*(dist/1.25)**2)
    weights[:, 0] = 0.
    weights = torch.as_tensor(weights / weights.sum(1, keepdims=True).clip(1.e-9), dtype=torch.float32)
    neighbours = torch.as_tensor(nb, dtype=torch.long)

    def regularize(v):
        t = torch.as_tensor(v)
        result = torch.empty_like(t)
        for i in range(0, n, 4096):
            h = slice(i, i + 4096)
            nearby = t[neighbours[h]].flatten(2)
            result[h] = t[h] + .7 * (weights[h, None] @ nearby).reshape_as(t[h])
        return result

    h, b = regularize(moments), regularize(rhs)
    prior = torch.tensor([.012, .027, .053, .047, .034, .052, .054, .039, .045, .061, .057, .053, .045])
    penalty = (h[:, :1, 0] + 2.) * prior[None, :] + .09
    coeff = torch.linalg.solve(h + torch.diag_embed(penalty), b)
    if not torch.isfinite(coeff).all():
        raise ValueError("Nonfinite skin response")
    return coeff.numpy()


def finish(actor, out, ctx, receipt):
    with np.load(out / "surface.npz") as data:
        bundle = dict(data)
    with np.load(out / "evidence.npz") as data:
        bundle["coef"] = radiance(bundle["neutral"], data["moments"], data["rhs"])
    Mandible(bundle, "cpu")
    config = json.loads(actor.read_text(encoding="utf-8-sig"))
    target = out / "mandible.npz"
    np.savez(target, version=1, checkpoint=receipt["assets"]["checkpoint"],
             rest=receipt["assets"]["rest"], **bundle)
    config["asset_root"] = _relative(ctx.asset_root, out)
    config.setdefault("calibration", {})["mandible"] = _relative(target, ctx.asset_root)
    (out / "actor.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(out / "actor.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "contours", "fit", "evidence", "finish"))
    parser.add_argument("actor", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--footage", type=Path)
    args = parser.parse_args()
    actor, out = args.actor.resolve(), args.out.resolve()
    torch.set_num_threads(2)
    if args.step == "prepare":
        if args.capture is None or args.footage is None:
            parser.error("prepare needs --capture and --footage")
        prepare(actor, args.capture.resolve(), args.footage.resolve(), out)
        return
    receipt = json.loads((out / "observations.json").read_text(encoding="utf-8"))
    ctx = AssetContext.from_json(actor)
    if ctx.actor_hashes() != receipt["assets"]:
        raise ValueError("Actor changed during calibration")
    if args.step == "fit":
        from .surface import fit

        result = fit(out)
        (out / "fit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(result)
    elif args.step == "finish":
        finish(actor, out, ctx, receipt)
    else:
        from .projection import contours, evidence

        (contours if args.step == "contours" else evidence)(ctx, out)


if __name__ == "__main__":
    main()

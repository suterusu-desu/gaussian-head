# SPDX-License-Identifier: MIT
"""Cache observable rays; generate the local crown chart from this actor's own field."""

import numpy as np
import torch
from scipy import ndimage

from gaussian_head_actor.model import SH_C0, eval_sh_degree3
from gaussian_head_actor.volumetric import hooks, material, raster
from gaussian_head_actor.volumetric.stage import VolumetricStage

from . import jaw
from .optical import project
from .sources import observation, sensor, smooth


def _cpu_sh(c, h, d):
    return eval_sh_degree3(c / SH_C0, h, d)


def open_stage(actor):
    # CPU SH is confined to the isolated preparation process. No shader assignment is
    # performed by importing this module or installing a fitted actor.
    from gaussian_head_actor.volumetric.context import AssetContext

    context = AssetContext.from_json(actor)
    if "oral_field" in context.calibration:
        raise ValueError("A fitted actor cannot supervise its own oral correction")
    material.shade = hooks.shade = raster.shade = _cpu_sh
    return VolumetricStage(
        context, fade=False, base=0, graph=False, reuse=False, accelerate=False, device="cpu", verbose=False
    )


def cloud(n, origin=None):
    a = n.A
    x0 = (n.inc0 if origin is None else origin).detach().cpu().numpy()
    tag = a.part.detach().cpu().numpy().astype("i")
    xyz = a.x.detach().cpu().numpy().astype("f")
    x, y, z = (xyz - x0).T
    # Broad 3D support in millimetres from the actor's incisor reference. The fit uses
    # actual visible dose to choose carriers inside this volume.
    hard = np.isin(tag, (9, 10)) & (np.abs(x) < 29.0) & (z < 25.0) & (y > -17.0) & (y < 12.0)
    soft = np.isin(tag, (4, 5, 8, 11)) & (np.abs(x) < 29.0) & (z < 22.0) & (y > -14.0) & (y < 14.0)
    use = hard | soft
    if np.count_nonzero(hard) < 100 or np.count_nonzero(soft) < 100:
        raise ValueError("Insufficient calibrated oral support")
    return {
        "use": use,
        "tag": tag[use],
        "coord": xyz[use],
        "inc0": x0,
        "arch_c": n.arch_c.detach().cpu().numpy(),
    }


def lookup(layout):
    active = layout["use"]
    lut = np.full(len(active), -1, "i")
    lut[active] = np.arange(int(active.sum()))
    return lut


def chart(layout):
    # Recover a smooth outer depth and edge-height envelope separately for both arches.
    t = layout["tag"]
    x, y, z = (layout["coord"] - layout["inc0"]).T
    grid = np.arange(-26.0, 26.01, 0.5, dtype="f")
    data = []
    for side in (9, 10):
        tooth = (t == side) & (np.abs(y) < 8.0)
        depth = []
        height = []
        for u in grid:
            select = (np.abs(x - u) < 1.0) & tooth
            if select.sum() < 8:
                depth.append(np.nan)
                height.append(np.nan)
                continue
            depth.append(np.percentile(z[select], 8))
            height.append(np.percentile(y[select], 98.0 if side == 9 else 2.0))
        curves = []
        for a in (depth, height):
            ok = np.isfinite(a)
            if ok.sum() < 12:
                raise ValueError("Insufficient arch coverage")
            curves.append(ndimage.gaussian_filter1d(np.interp(grid, grid[ok], np.asarray(a)[ok]), 1.6))
        data.extend(curves)
    return np.asarray([grid, *data], dtype="f")


def tooth_probability(rgb):
    r, g, b = np.moveaxis(rgb, 2, 0)
    return (
        smooth((r - 0.39) / 0.20)
        * smooth((g - 0.32) / 0.22)
        * smooth((b - 0.23) / 0.22)
        * smooth((0.25 - (r - g)) / 0.15)
        * smooth((0.24 - (g - b)) / 0.16)
        * smooth((g - b + 0.125) / 0.10)
    )


def lower_image(geometry, metric, image, evidence):
    """Backproject source rays to the jaw's own outer tooth surface. No frame or view classes."""
    W = geometry["W"]
    K = geometry["K"]
    tx, ty = geometry["box"]
    R = geometry["R"]
    anchor = geometry["inc0"]
    centroid = geometry["ctr"]
    center = geometry["arch_c"]
    graph = geometry["chart"]
    h, w = image.shape[:2]
    x = np.arange(w, dtype="f") + tx + 0.5
    y = np.arange(h, dtype="f") + ty + 0.5
    points = np.stack(np.meshgrid((x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1]), axis=2)
    directions = np.concatenate((points, np.ones((h, w, 1), "f")), axis=2) @ W[:3, :3] @ R.T
    origin = (-W[:3, 3] @ W[:3, :3] - centroid) @ R.T + center - anchor
    valid = directions[:, :, 2] > 0.28
    d = directions[:, :, :2] / np.maximum(0.28, directions[:, :, 2:])
    p = origin[:2] - origin[2] * d
    for _ in range(4):
        z = np.interp(p[:, :, 0], graph[0], graph[3]).astype("f")
        p = origin[:2] + (z - origin[2])[:, :, None] * d
    local_x, local_y = np.moveaxis(p, 2, 0)
    footprint = (valid & (np.abs(local_x) < 25.0) & (np.abs(local_y) < 8.0)).astype("f")
    score = tooth_probability(image) * footprint * evidence
    # Record source support only, before pooling across views. The reconstruction
    # does not condition its live model on any image-space observation.
    u = np.rint((local_x - graph[0, 0]) / 0.5).astype("i")
    v = np.rint((local_y + 8.0) / 0.2).astype("i")
    select = (score > 0.0) & (u >= 0) & (u < graph.shape[1]) & (v >= 0) & (v < 81)
    profile = np.zeros((graph.shape[1], 81), "f")
    np.add.at(profile, (u[select], v[select]), score[select])
    return score.astype("f"), profile


@torch.no_grad()
def sample(stage, row, raw, seq, i, layout, lut, engine):
    n = stage.net
    e, g, W, K, torso = row
    K = sensor(K, raw)
    stage.load(e, g, W, torso)
    (x, cov, o, c), _, _, V, _ = n.field(stage.e, stage.g, stage.W, fade=False)
    metric = jaw.descriptors(n, V[None], torch.from_numpy(layout["inc0"]))[0].numpy()
    scale = float(K[0, 0] / (W[2, :3] @ (0.5 * (metric[15:18] + metric[18:21])) + W[2, 3]))
    observed = observation(seq, i, raw, scale)
    tag = n.A.part.numpy()
    target = observed["goal"]
    mask = observed["mask"]
    height, width = mask.shape
    eps = float(n.A.eps)
    # Project all 3D supports including background and exterior occluders, in batches.
    packed = []
    take = []
    for start in range(0, len(x), 65536):
        s = slice(start, start + 65536)
        G = project(x[s].numpy(), cov[s].numpy(), o[s].numpy(), c[s].numpy(), W, K, observed["box"], eps)
        d = 4.6 * scale * np.isin(tag[s], (9, 10))
        rx = np.sqrt(np.maximum(0.05, G[:, 2])) * 3.4 + d
        ry = np.sqrt(np.maximum(0.05, G[:, 4])) * 3.4 + d
        use = (
            (G[:, 6] > 0.00020)
            & (G[:, 0] + rx > 0)
            & (G[:, 1] + ry > 0)
            & (G[:, 0] - rx < width)
            & (G[:, 1] - ry < height)
        )
        packed.append(G[use])
        take.append(np.flatnonzero(use) + start)
    G = np.vstack(packed)
    select = np.concatenate(take)
    tags = tag[select].astype("i")
    bg = n.A.bg.numpy().astype("f")
    ix = lut[select]
    classify = np.where(tags == 9, 0, np.where(tags == 10, 1, np.where(np.isin(tags, (8, 11)), 2, 3))).astype(
        "i"
    )
    img, weights, ledger = engine.integrate(G, bg, (height, width), classify, 4, True)
    upper, lower, lining = np.moveaxis(weights[:, :, :3, 0], 2, 0)
    pressure = upper + lower + lining
    rotation = metric[22:31].reshape(3, 3).copy()
    ctr = V[n.arch].mean(0).numpy()
    support = {
        "W": W,
        "K": K,
        "R": rotation,
        "box": observed["box"],
        "ctr": ctr,
        "inc0": layout["inc0"],
        "arch_c": layout["arch_c"],
        "chart": layout["chart"],
    }
    gate = smooth((pressure - 0.02) / 0.32) * (1.0 - smooth((upper - 0.04) / 0.34))
    source, profile = lower_image(support, metric, target, gate * mask)
    profile *= float(smooth((metric[21] - 12.0) / 7.0)) * (3.0 / scale) ** 2
    # Per-carrier optical dose to constrain the assignment of lip and tooth appearance.
    hit, pixel = ledger[:, :2].view("i").T
    slots = ix[hit]
    ok = slots >= 0
    slots = slots[ok]
    site = pixel[ok]
    dose = ledger[ok, 3] * mask.ravel()[site] * (3.0 / scale) ** 1.6
    ref = target.reshape(-1, 3)[site]
    emitted = G[hit[ok], 7:]
    predicted = tooth_probability(emitted[None])[0]
    white = tooth_probability(target).ravel()[site]
    lo = source.ravel()[site]
    red = smooth((ref[:, 0] - ref[:, 1] - 0.10) / 0.15) * (1.0 - white)

    def total(v):
        return np.bincount(slots, weights=dose * v, minlength=len(layout["tag"]))

    stats = np.stack(
        [
            total(q)
            for q in (
                1.0,
                white * predicted,
                white,
                predicted,
                red,
                lo,
                lo * predicted,
                *emitted.T,
                *(emitted * emitted).T,
                *ref.T,
            )
        ],
        1,
    ).astype("f")
    delta = float(metric[12 + 1] - layout["inc0"][1])
    # Input signals and scales must be reproduced by the deployment module.
    out = dict(
        G=G,
        index=ix,
        tag=tags,
        W=W,
        K=K,
        R=rotation,
        metric=metric,
        bg=bg,
        scale=scale,
        eps=eps,
        pressure=pressure,
        hard=upper + lower,
        lower_target=source,
        contact=float(smooth((9.5 - delta) / 7.5)),
        opening=float(smooth((metric[21] - 22.0) / 8.0)),
        baseline=float(np.mean(abs(img - target)) * 255.0),
        **observed,
    )
    return out, stats, profile

"""Unconstrained 3D Gaussian reconstruction in the calibrated neutral cameras."""
from __future__ import annotations

from pathlib import Path
import re
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from ..volumetric.base_rig import quat_to_rotmat
from ..volumetric.raster import T, ensure_gsplat
from ..volumetric.train.data import DEFAULT_NEUTRAL_CHECK
from ..volumetric.train.freespace import train_freespace_3dgs, upgrade_freespace_sh3, usable_points
from ..volumetric.train.losses import PLAIN, freespace_crit
from .carve import carve, matte_coverage, seed

BG = np.array([38, 41, 46], np.float32) / 255.0
GROWTH = {300: 88500, 575: 117000, 850: 152000, 1150: 184000,
          1430: 211000, 1760: 235000, 2110: 247000, 2460: 253000}
SLACK = 3.0  # mm a splat may lie outside the visual hull. Loose strands wander this far between frames


def write_npz(path: Path, **data):
    """Commit a fitted stage only after validating and closing its archive."""
    for key, value in data.items():
        x = np.asarray(value)
        if x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError(f"Invalid array {key} for {path}")
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def read_scene(scene_file, neutral_file):
    with np.load(scene_file, allow_pickle=False) as data:
        W, K = data["W"].astype("f"), data["K"].astype("f")
        x = data["p" if "p" in data else "xyz"].astype("f")
        rgb = data["rgb"]
    # Copy-on-write permits tensor views without granting writes to the photographs.
    im = np.load(neutral_file, mmap_mode="c")
    n = len(im)
    if K.shape == (3, 3):
        K = np.tile(K, (n, 1, 1))
    if W.shape != (n, 4, 4) or K.shape != (n, 3, 3) or not n:
        raise ValueError("Expected W and K for every neutral camera")
    if im.shape != (n, 720, 720, 3) or im.dtype != np.uint8:
        raise ValueError("Expected 720px RGB uint8 neutral video frames")
    if x.ndim != 2 or x.shape[1] != 3 or rgb.shape != x.shape or len(x) < 5 or rgb.dtype != np.uint8:
        raise ValueError("Expected xyz in millimetres and matching uint8 RGB")
    if not all(np.isfinite(a).all() for a in (W, K, x)):
        raise ValueError("Non-finite calibration")
    return W, K, x, rgb, im


def read_takes(scene_file, count):
    """The take of every camera, from the letters that start its frame name."""
    with np.load(scene_file, allow_pickle=False) as data:
        names = data["names"] if "names" in data else [""] * count
    return np.array([re.match(r"\D*", str(name)).group() for name in names])


def _activate(params):
    x, q, s, o, c = params
    return [x, F.normalize(q, dim=1), s.exp(), o.sigmoid(), c.sigmoid()]


@torch.no_grad()
def _grow(params, optimizer, scores, target, outside=None):
    """Split both sides of the longest axis. Keep parent Adam history for one child."""
    x, q, s, o, _ = _activate(params)
    hits = scores[:, 1]
    major = s.amax(1)
    keep = (o > 0.027) & (hits > 0) & (major < 0.015)
    if int(keep.sum()) < 0.60 * len(x):
        keep = (o > 0.018) & (major < 0.016)
    if outside is not None:
        keep &= ~outside(1000 * x)
    parents = torch.where(keep)[0]
    if not len(parents):
        raise RuntimeError("No surviving points, verify cameras and input units")
    merit = scores[:, 0] / hits.clamp_min(1) * (hits.clamp(0, 32) / 32).sqrt()
    merit *= (major / 0.001).clamp(0.48, 1.7).sqrt()
    n = max(0, min(len(parents) // 2, target - len(parents)))
    ids = torch.topk(merit.masked_fill(~keep, -1), n).indices
    joint = torch.cat((parents, ids))
    largest = s[ids].argmax(1)
    offset = quat_to_rotmat(q[ids])[torch.arange(n, device=x.device), :, largest]
    offset *= major[ids, None] * 0.46
    delta = torch.zeros_like(x)
    delta[ids] = offset
    shrink = torch.zeros_like(s)
    shrink[ids] = (0.91 - 0.22 * F.one_hot(largest, num_classes=3)).log()
    split = torch.zeros_like(keep)
    split[ids] = True
    for j, old in enumerate(params):
        new = old[joint].detach()
        if n:
            if j == 0:
                new -= delta[joint]
                new[-n:] += 2 * offset
            elif j == 2:
                new += shrink[joint]
            elif j == 3:
                mask = split[joint]
                new[mask] = torch.logit((1 - (1 - new[mask].sigmoid()) ** 0.70).clamp(0.025, 0.96))
        state = optimizer.state.pop(old)
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = state[key][joint]
            if n:
                state[key][-n:] = 0
        params[j] = new.requires_grad_()
        optimizer.state[params[j]] = state
        optimizer.param_groups[j]["params"] = [params[j]]


def reconstruct(W, K, points, colors, images, *, steps=4290, bg=0.802, holdout=DEFAULT_NEUTRAL_CHECK,
                outside=None, device="cuda"):
    """Initial SfM fit. This stage alone operates in metres, including its camera translations."""
    rasterize, _ = ensure_gsplat()
    rng = np.random.RandomState(1818)
    torch.manual_seed(1818)
    height, width = images.shape[1:3]
    w = T(W, device).clone()
    w[:, :3, 3] /= 1000
    k = T(K, device)
    keep = (np.linalg.norm(points, axis=1) < 249) & (cKDTree(points).query(points, 5)[0][:, 4] < 19)
    p = points[keep]
    if len(p) < 64:
        raise ValueError("Insufficient triangulation inside the head, check SfM world frame")
    radius = cKDTree(p).query(p, 4)[0][:, 1:].mean(1).clip(0.48, 4.0)
    params = [
        T(p / 1000, device),
        F.normalize(torch.randn(len(p), 4, device=device), dim=1),
        (T(radius / 1000, device)[:, None] * T([0.84, 0.87, 0.65], device)).log(),
        torch.full((len(p),), -1.25, device=device),
        torch.logit((T(colors[keep], device) / 255).clamp(0.022, 0.968)),
    ]
    opt = torch.optim.Adam(
        [dict(params=[x.requires_grad_()], lr=lr)
         for x, lr in zip(params, (0.00016, 0.003, 0.013, 0.04, 0.044))], eps=1e-10, fused=True)
    # Never use withheld views, even during final polish.
    source = torch.as_tensor(np.array(images), dtype=torch.uint8, device=device)
    ids = [i for i in range(len(images)) if i not in holdout]
    if not ids or steps <= 0:
        raise ValueError("No training views or steps")
    scores = params[0].new_zeros((len(p), 2))
    start = time.monotonic()
    print("Initial free cloud", len(p), "points", len(ids), "views", flush=True)
    for step in range(1, steps + 1):
        if (step - 1) % len(ids) == 0:
            rng.shuffle(ids)
        j = ids[(step - 1) % len(ids)]
        opt.zero_grad(set_to_none=True)
        field = _activate(params)
        col, alpha, info = rasterize(*field, w[j:j+1], k[j:j+1], width, height,
                                     packed=False, eps2d=0.14, absgrad=step <= max(GROWTH))
        pred = col[0] + (1.0 - alpha[0]) * bg
        alpha = alpha[0, ..., 0]
        target = source[j].float() / 255
        skin = target[..., 0] - target[..., 2]
        gray = target.mean(-1)
        mask = (skin > 0.058) | (gray < bg - 0.087)
        inside = (gray < bg - 0.182) | (skin > 0.09)
        empty = (gray > bg - 0.014) & (skin.abs() < 0.021)
        rgb = (pred - target).abs().mean(-1)
        # Reuse the half-resolution SSIM moments, replacing its unweighted L1 term.
        loss = (rgb * (0.67 + 0.95 * mask)).mean() + 0.85 * (freespace_crit(pred, target) - 0.8 * rgb.mean())
        loss += 0.021 * ((1 - alpha) * inside + alpha * empty).mean() + 0.00034 * field[3].mean()
        loss += 0.00022 * (field[2].amin(1) / 0.001).mean() + 0.001 * (field[2].amax(1) / 0.004).clamp_min(1).mean()
        loss.backward()
        with torch.no_grad():
            if step <= max(GROWTH):
                scores[:, 0] += info["means2d"].absgrad[0].norm(dim=-1)
                radii = info["radii"][0]
                scores[:, 1] += (radii > 0).all(-1) if radii.ndim > 1 else (radii > 0)
            t = step / steps
            opt.param_groups[0]["lr"] = 0.00019 * 0.030**t
            for group, rate in zip(opt.param_groups[1:], (0.004, 0.013, 0.046, 0.043)):
                group["lr"] = rate * (1 - 0.79 * t)
            opt.step()
            params[2].clamp_(-10.85, -4.16)
            params[3].clamp_(-8, 7)
            if step in GROWTH:
                _grow(params, opt, scores, GROWTH[step], outside)
                scores = scores.new_zeros((len(params[0]), 2))
            if step == 1 or step % 300 == 0 or step == steps:
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite cloud loss")
                print("cloud", step, "count", len(params[0]), "loss", round(loss.item(), 6),
                      "seconds", round(time.monotonic() - start, 1), flush=True)
    with torch.no_grad():
        result = {name: value.cpu().numpy() for name, value in zip("xqsoc", _activate(params))}
        result["x"] *= 1000
        result["s"] *= 1000
        return result


def run_cloud(ctx, scene, neutral, out, *, matte=None, steps=4290, fusion=10, sh=8, background=0.802,
              error_budget=40_000, refinement=PLAIN, hull=False):
    ensure_gsplat(ctx.gsplat_cuda_dir)
    W, K, x, rgb, frames = read_scene(scene, neutral)
    if not 0.5 <= background <= 1.0 or min(sh, fusion, steps) < 1:
        raise ValueError("Use a light backdrop, positive iteration counts and fresh output")
    if hull and not matte:
        raise ValueError("Carving the visual hull needs mattes")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    hold = DEFAULT_NEUTRAL_CHECK
    if (out / "cloud.npz").exists():
        raise FileExistsError(out / "cloud.npz")
    targets = np.load(matte, mmap_mode="c") if matte else frames
    # The combined training array ends with both neutral orbits in camera order.
    if len(targets) == 1152 + len(frames):
        targets = targets[1152:]
    if targets.shape[:3] != frames.shape[:3] or targets.shape[3:] not in ((3,), (4,)) or targets.dtype != np.uint8:
        raise ValueError("Expected RGB or straight RGBA matte frames with neutral dimensions")
    outside = room = None
    if hull:
        room = int(usable_points(x)[1].sum())  # the same number of splats as without the hull
        ids = [i for i in range(len(W)) if i not in hold]
        coverage = matte_coverage(targets, frames, ids, BG)
        solid = carve(coverage, W[ids], K[ids], read_takes(scene, len(W))[ids])
        x, rgb = seed(solid, x, rgb, [frames[i] for i in ids], coverage, W[ids], K[ids])
        outside = lambda points: solid.distance(points) > SLACK
        del coverage
    first = reconstruct(W, K, x, rgb, frames, steps=steps, bg=background, holdout=hold, outside=outside)
    write_npz(out / "grown.npz", **first)
    print("Fusing additional views", flush=True)
    fit = train_freespace_3dgs(W, K, frames, x, rgb, init_cloud=first, holdout=hold, epochs=fusion,
                               bg_value=background, error_budget=error_budget, room=room, outside=outside)
    write_npz(out / "fused.npz", **fit)
    print("Fitting SH3", len(fit["x"]), flush=True)
    full = upgrade_freespace_sh3(fit, W, K, targets, bg_rgb=BG if matte else (background,) * 3,
                                  holdout=hold, epochs=sh, original_u8=frames if matte else None,
                                  refinement=refinement)
    write_npz(out / "cloud.npz", **full)
    print("Trained free SH3 field", len(full["x"]), flush=True)

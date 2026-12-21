# SPDX-License-Identifier: MIT
"""CPU calibration of actor-bound upper-face motion from a separate study."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
import torch

from . import upper_basis as basis
from . import upper_cheek as cheek
from . import upper_tracks as tracks
from .precision import check_glr
from .upper_motion import digest, frames, photos, pixels, read_neutral


def spans(n, lift, press):
    if not (12 <= lift[0] < lift[1] <= press[0] < press[1] <= n - 12):
        raise ValueError("Use neutral holds at both ends, a lift, then a separate brow press")
    if min(lift[1] - lift[0], press[1] - press[0]) < 16:
        raise ValueError("Supply at least 16 stable frames per hold")


def observe(actor, root, clip, history, focal, n):
    from ..volumetric.context import AssetContext

    ctx = AssetContext.from_json(actor)
    if "upper_motion" in ctx.calibration:
        raise ValueError("Use the original calibrated actor as input")
    if not 1200 <= focal <= 6500:
        raise ValueError("Use a calibrated focal length in pixels at 720 x 720")
    scene = digest(root / "scene.npz")
    if ctx.capture_scene_sha256 is not None:
        if scene != ctx.capture_scene_sha256:
            raise ValueError("The actor has a different neutral camera registration")
    elif ctx.landmarks is None or ctx.landmarks.parent.resolve() != root.resolve():
        raise ValueError("Use the registered capture belonging to this actor")
    with np.load(history, allow_pickle=False) as archive:
        check_glr(archive)
        data = dict(archive)
    if (
        str(data["scene"]) != scene
        or str(data["source"]) != digest(clip)
        or str(data["reference"]) != pixels(read_neutral(root))
    ):
        raise ValueError("Different neutral, camera or performance in GLR observations")
    lm = data["landmark_indices"]
    with np.load(ctx.landmarks, allow_pickle=False) as ref:
        if not np.array_equal(lm, ref["landmark_indices"]):
            raise ValueError("GLR landmark ordering does not match the actor")
    xy, sigma = data["xy"], data["sigma"]
    if (
        xy.shape != (n + 1, 729, 2)
        or sigma.shape != xy.shape[:2]
        or lm.shape != (729,)
        or lm.dtype.kind not in "iu"
        or lm.min() < 0
        or lm.max() >= 17821
        or np.any(sigma < 0.0)
        or not np.isfinite(xy).all()
        or not np.isfinite(sigma).all()
    ):
        raise ValueError("Invalid landmark tracks")
    with np.load(root / "scene.npz", allow_pickle=False) as cam:
        w, k = cam["W"][0].astype(float), cam["K"][0].astype(float)
    if (
        w.shape != (4, 4)
        or k.shape != (3, 3)
        or not np.isfinite(w).all()
        or not np.isfinite(k).all()
        or not np.allclose(w[:3, :3] @ w[:3, :3].T, np.eye(3), atol=1.0e-4)
    ):
        raise ValueError("Invalid reference pinhole")
    return ctx, lm, xy.astype(float), sigma, w, k


@torch.no_grad()
def rest(stage):
    from ..volumetric.base_rig import SCLERA_SIDE_INDICES
    from ..volumetric.raster import make_stage_cam

    w = make_stage_cam(0.0, 0.0, device=None)[0]
    stage.load(*stage.control(), w)
    result = stage.net.field(stage.e, stage.g, stage.W, fade=False)
    x = result[0][0].cpu().numpy()
    v = result[3].cpu().numpy()
    part = stage.A.part.cpu().numpy()
    eyes = np.stack([v[list(SCLERA_SIDE_INDICES[side])].mean(0) for side in ("left", "right")])
    if not 48.0 < eyes[0, 0] - eyes[1, 0] < 78.0 or np.max(np.abs(eyes[0, 1:] - eyes[1, 1:])) > 6.0:
        raise ValueError("Check neutral GNM globe alignment and metric units")
    anchor = eyes.mean(0)
    u, y, z = (x - anchor).T
    skin = x[(part == 0) & (z < 37.0) & (y < 44.0) & (y > -75.0) & (abs(u) < 66.0)]
    if len(skin) < 1500:
        raise ValueError("Insufficient registered frontal surface")
    return v, skin, eyes


def movement(measured, trust, pixel, bottom, lift, press):
    """Reject missing or reversed holds on both independent sides."""
    x = pixel[:, 0] - np.median(pixel[:, 0])
    band = (abs(pixel[:, 1] - bottom) < 8) & (abs(x) > 20) & (abs(x) < 95)
    rows = []
    for part in (band & (x < 0), band & (x > 0)):
        values = []
        for a, b in [(0, 12), tuple(lift), tuple(press), (len(trust) - 12, len(trust))]:
            good = part & (trust[a:b] > 0.16)
            if np.median(good.sum(1)) < 24:
                raise ValueError("Insufficient consistent optical support on a brow")
            values.append(float(np.median(measured[a:b, :, 1][good])))
        first, up, down, end = values
        if max(abs(first), abs(end)) > 4.0 or not -33 < up < -6 or not 2.0 < down < 23.0:
            raise ValueError(f"Expected neutral, upward lift, downward press, neutral. Observed {values} px")
        rows.append(values)
    return rows


def lid_travel(lids, eyes, pose, lens, lift, press):
    """Estimate each margin separately from the central half of the observed GLR arc."""
    xyz, uv, delta = lids
    result = np.empty((2, 2, 2), "f")
    for side, eye in enumerate(eyes):
        pick = np.argmin(np.linalg.norm(xyz[:, None] - eyes, axis=-1), axis=1) == side
        if pick.sum() < 12:
            raise ValueError("Missing an eyelid arc")
        x, y = uv[pick].T
        central = abs(x - 0.5 * (x.min() + x.max())) < 0.29 * np.ptp(x)
        lower = y > np.median(y)
        mm = (eye @ pose[2, :3] + pose[2, 3]) / lens[1, 1]
        for margin in (0, 1):
            sample = central & (lower == margin)
            if sample.sum() < 4:
                raise ValueError("Insufficient central eyelid support")
            measured = np.median(delta[:, pick, 1][:, sample], axis=1) * mm
            for action, (start, stop) in enumerate((lift, press)):
                result[action, side, margin] = np.median(measured[start:stop])
    if not np.isfinite(result).all() or abs(result).max() > 3.0:
        raise ValueError("Use steady open-eye holds without blinks or gaze shifts")
    return result


def solve(movie, camera, skin, eyes, lift, press):
    pose, lens, states, brow, motion, error, lids = camera
    margin_mm = lid_travel(lids, eyes, pose, lens, lift, press)
    origin = eyes.mean(0)
    upper = skin[skin[:, 1] < origin[1] - 1.0]
    lower = skin[(skin[:, 1] > origin[1] - 30.0) & (skin[:, 2] < origin[2] + 34.0)]
    if min(len(upper), len(lower)) < 1500:
        raise ValueError("Missing support around the orbital margin")
    anchor, pixel, base, guess, shape, bottom = tracks.seed(movie, upper, pose, lens, states, brow, motion)
    path, confidence, cycle = tracks.integrate(movie, pixel, guess, shape)
    relative = path - base
    rows = movement(relative, confidence, pixel, bottom, lift, press)
    print("Brow motion in sensor pixels", np.round(rows, 2).tolist(), flush=True)
    photo = basis.photometry(movie, path, confidence, anchor - origin, shape)
    motion, light, corr = [], [], []
    for i, (a, b) in enumerate((lift, press)):
        margin = (b - a) // 6
        band = slice(a + margin, b - margin)
        motion.append(basis.velocity(anchor, origin, pose, lens, relative[band], confidence[band]))
        irradiance, score = basis.irradiance(*photo, a, b, i == 0)
        light.append(irradiance)
        corr.append(score)
    actions, maps, cheek_cycle = cheek.solve(movie, camera, lower, eyes, (lift, press), photo, motion, light)
    data = {
        "eyes": eyes.astype("f"),
        "motion": actions,
        "irradiance": maps,
        "lids": margin_mm,
    }
    receipt = {
        "frames": len(movie),
        "vertical_px": rows,
        "repeat_agreement": corr,
        "rigid_median_px": np.percentile(error, [50, 90, 100]).tolist(),
        "flow_disagreement_px": np.percentile(cycle, [10, 50, 90]).tolist(),
        "cheek_disagreement_px": cheek_cycle,
        "lift": lift,
        "press": press,
        "focal": float(lens[0, 0]),
        "margins_mm": margin_mm.tolist(),
    }
    return data, receipt


def publish(ctx, actor, target, data, receipt):
    from ..volumetric.context import AssetContext
    from .pipeline import _write

    original = json.loads(Path(actor).read_text(encoding="utf-8-sig"))
    doc = asdict(ctx)
    directory = target.resolve()
    directory.parent.mkdir(exist_ok=True, parents=True)
    name = "upper-motion.npz"
    with TemporaryDirectory(dir=directory.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        np.savez(folder / name, **data)
        receipt["calibration"] = digest(folder / name)
        doc["calibration"]["upper_motion"] = directory / name
        # A sealed package verifies that *all* archived data lives in one
        # directory. Keep the original package immutable, copy into a fresh
        # package and verify it before publishing the new manifest.
        if "asset_hashes" in original:
            doc.update(
                {
                    k: original[k]
                    for k in ("asset_hashes", "asset_roles", "gnm_hash", "vertex_group_hashes")
                    if k in original
                }
            )
            if name in doc["asset_hashes"]:
                raise ValueError("Upper calibration filename already in the input actor")
            doc["asset_root"] = "."
            for key in (
                "checkpoint",
                "actions",
                "stage2",
                "rest_field",
                "subject",
                "rest_mesh",
                "landmarks",
                "openxr_map",
            ):
                if doc[key] is not None:
                    doc[key] = doc[key].name
            doc["calibration"] = {k: v.name for k, v in doc["calibration"].items()}
            for asset in doc["asset_hashes"]:
                shutil.copyfile(ctx.asset_root / asset, folder / asset)
            doc["asset_hashes"][name] = receipt["calibration"]
            if "asset_roles" in doc:
                doc["asset_roles"]["calibration/upper_motion"] = name
        _write(folder / "fit.json", receipt)
        _write(folder / "actor.json", doc)
        if "asset_hashes" in original:
            AssetContext.from_json(folder / "actor.json")
        folder.rename(directory)
    return directory / "actor.json"


def fit(actor, root, clip, history, out, focal, lift, press):
    from ..volumetric.stage import VolumetricStage
    from ..volumetric.upper_motion import identity, validate

    if out.exists():
        raise FileExistsError(out)
    n = frames(clip)
    spans(n, lift, press)
    torch.set_num_threads(2)
    cv.setNumThreads(2)
    ctx, lm, xy, sigma, w, k = observe(actor, root, clip, history, focal, n)
    stage = VolumetricStage(
        ctx, device="cpu", graph=False, accelerate=False, reuse=False, fade=False, base=0, verbose=False
    )
    verts, skin, eyes = rest(stage)
    with np.load(ctx.resolve_subject(), allow_pickle=False) as subject:
        ref = tracks.reference(verts, lm, subject["basis"], stage.A.r.G)
    camera = tracks.cameras(ref, xy, sigma, w, k, focal)
    source = digest(clip)
    movie = list(photos(clip, n))
    if digest(clip) != source:
        raise ValueError("Capture changed during calibration")
    data, receipt = solve(movie, camera, skin, eyes, lift, press)
    stamp = identity(ctx)
    data.update(version=np.array(2), subject=np.array(stamp), source=np.array(source))
    validate(data, stamp)
    receipt.update(
        input_actor=digest(actor),
        source=source,
        observations=digest(history),
        scene=digest(root / "scene.npz"),
        subject=stamp,
    )
    return publish(ctx, actor, out, data, receipt)

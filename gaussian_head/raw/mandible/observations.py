# SPDX-License-Identifier: MIT
"""Capture-only measurements at the edge of a head against a neutral backing."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

from ...volumetric.context import AssetContext, file_sha256
from ...volumetric.sourceclock import clock
from ...volumetric.train.backing import plate_color
from ...volumetric.train.capture import RegisteredCapture
from ..framing import sensor_intrinsics
from ..prepare import decode_video, matte

SHOTS = ("horizontal", "vertical", *(f"take-{i}" for i in range(1, 6)), *(f"held-{i}" for i in range(1, 5)))
# Dense neutral and expression sweeps, sparser performances. Only directly
# registered exposures are ever available to the optimizer.
STRIDES = (1, 1, 16, 8, 6, 5, 14, 1, 1, 2, 5)


def training(shot, stride):
    good = np.flatnonzero((shot.row >= 0) & ~shot.check)
    if not len(good) or stride < 1:
        raise ValueError("Empty training sweep or invalid stride")
    return good[::stride]


def boundary(rgb):
    """Recover subpixel coverage only near confidently observed skin/backing transitions."""
    x = rgb.astype(np.float32)
    gray = x.mean(-1)
    hi, lo = x.max(-1), x.min(-1)
    sample = (hi-lo < 10) & (lo > 140) & (lo < 240)
    if sample.sum() < 2000:
        raise ValueError("Expected a light neutral background")
    level = np.bincount(gray[sample].astype(int)).argmax()
    seed = (hi-lo > 24) | (gray < level-31) | (gray > level+29)
    count, labels, stats, _ = cv.connectedComponentsWithStats(seed.astype(np.uint8))
    if count < 2:
        raise ValueError("No visible foreground")
    mask = (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8)
    fill = cv.copyMakeBorder(mask, 1, 1, 1, 1, cv.BORDER_CONSTANT)
    cv.floodFill(fill, None, (0, 0), 2)
    core = (fill[1:-1, 1:-1] != 2).astype(np.uint8)
    field = cv.GaussianBlur(core.astype(np.float32), (13, 13), 2.3)
    row, col = np.where((field > .08) & (field < .92))
    grad = np.stack([cv.Sobel(field, cv.CV_32F, dx, 1-dx)[row, col] for dx in (1, 0)], 1)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True).clip(1.e-4)
    uv = np.stack((col, row), 1).astype(np.float32)

    def sampled(h):
        loc = uv + grad*h
        return cv.remap(x, loc.reshape(-1, 1, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)[:, 0]

    bg = (sampled(-5) + sampled(-6)) * .5
    fg = (sampled(4) + sampled(5)) * .5
    ray = fg - bg
    mix = (((x[row, col] - bg) * ray).sum(1) / (ray**2).sum(1).clip(10)).clip(0., 1.)
    ok = ((np.ptp(bg, axis=1) < 20) & (bg.mean(1) > 135) & (np.linalg.norm(ray, axis=1) > 37)
          & (fg[:, 0] - fg[:, 2] > 13))
    alpha = core.astype(np.float32)
    alpha[row[ok], col[ok]] = mix[ok]
    valid = np.zeros_like(core)
    valid[row[ok], col[ok]] = 1
    return alpha, cv.dilate(valid, cv.getStructuringElement(cv.MORPH_ELLIPSE, (27, 27))).astype(bool)


def measurements(raw):
    """Do not fit the old studio background as foreground paint."""
    plate = plate_color(raw)
    diff = raw.astype(np.float32) - matte(raw)
    shift = plate * 255. - np.float32([38, 41, 46])
    trans = ((diff*shift).sum(-1) / (shift @ shift)).clip(0., 1.)
    trust = 1. / (1. + (np.abs(diff - trans[:, :, None]*shift).max(-1)/10.)**2)
    alpha, valid = boundary(raw)
    agree = valid & (np.abs(trans + alpha - 1.) < .28)
    trans[agree] = 1. - alpha[agree]
    trust[agree] = 1.
    bands = np.stack([trans, trust, alpha, valid], -1)
    return np.concatenate([raw, np.rint(255.*bands).astype(np.uint8)], -1), plate


def sources(footage, capture):
    config = json.loads(footage.read_text(encoding="utf-8-sig"))
    paths = [config["horizontal"], config["vertical"], *config["dynamic_raw"], *config["held_raw"]]
    registry = capture.sequence.paths.training_frames.parent / "sources.json"
    expected = json.loads(registry.read_text(encoding="utf-8-sig"))
    root = footage.parent / config.get("asset_root", ".")
    videos = [(root / f).resolve() for f in paths]
    if (len(config["dynamic_raw"]) != 5 or len(config["held_raw"]) != 4
            or [file_sha256(f) for f in videos] != [q["sha256"] for q in expected]):
        raise ValueError("Original video order or content differs from the registered whole-head capture")
    return videos, expected


def prepare(actor: Path, capture: Path, footage: Path, out: Path):
    """CPU only. Retain the original pinhole at every native sensor resolution."""
    ctx = AssetContext.from_json(actor)
    cap = RegisteredCapture.from_json(capture)
    if ("mandible" in ctx.calibration or ctx.asset_root is None or ctx.checkpoint is None
            or "asset_hashes" in json.loads(actor.read_text(encoding="utf-8-sig"))):
        raise ValueError("Expected a complete, unpackaged actor without a jaw calibration")
    if cap.sequence.paths.scene_npz.resolve() != (ctx.asset_root / "capture/scene.npz").resolve():
        raise ValueError("Actor and capture belong to different runs")
    videos, expected = sources(footage, cap)
    plans = {q.name: q for q in clock(cap)}
    out.mkdir(exist_ok=False, parents=True)
    cv.setNumThreads(1)

    def extract(k):
        shot = plans[SHOTS[k]]
        sel = training(shot, STRIDES[k])
        keep = set(sel)
        dst = out / shot.name
        dst.mkdir()
        samples = []
        for i, rgb in enumerate(decode_video(videos[k], len(shot), portrait=True)):
            if i not in keep:
                continue
            bands, plate = measurements(rgb)
            np.save(dst / f"{i}.npy", bands, allow_pickle=False)
            samples.append((i, sensor_intrinsics(shot.K[i], rgb.shape[:2]), plate))
        if not np.array_equal(sel, [r[0] for r in samples]):
            raise ValueError("Missing registered exposure")
        torso = np.zeros((len(sel), 6), np.float32) if shot.torso is None else shot.torso[sel]
        np.savez(dst / "plan.npz", frame=sel, row=shot.row[sel], check=shot.check[sel], W=shot.W[sel],
                 e=shot.e[sel], g=shot.g[sel], torso=torso, K=np.stack([r[1] for r in samples]),
                 color=np.stack([r[2] for r in samples]).astype(np.float32))
        print(shot.name, len(sel), flush=True)
        return len(sel)

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(extract, range(len(SHOTS))))
    receipt = {"assets": ctx.actor_hashes(), "sources": expected, "driver": file_sha256(cap.driver),
                   "capture": file_sha256(capture), "rows": dict(zip(SHOTS, counts))}
    (out / "observations.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def plan(out, name):
    with np.load(out / name / "plan.npz", allow_pickle=False) as data:
        if data["check"].any() or (data["row"] < 0).any():
            raise ValueError("Refusing a reserved or interpolated exposure")
        return dict(data)

# SPDX-License-Identifier: MIT
"""Fit closed vermilion banks on a displaced v4 head from registered portrait tracks.

This adult mm authoring preset expects paired calibrated portrait views and
volumetric observations. Fit the observed crease in the upright rest frame,
then bend each closed pair together in the local depth direction. Topology,
dental motion, camera registration and the original release stay unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .deform import digest
from .nares import decompose, guard
from .projection import project, ramp, sample
from .rig import TAKES, Registration
from .rig_contact import cycle, graph, rings
from .surface import Refinement, Surface

VIEWS = {"front": 0, "front-left": 23, "front-right": 22}


def tracks(cage, frame):
    """Retained Catmull-Clark vertex indices of the first lip support loop."""
    xyz = frame.upright(cage.vertices)
    adj = graph(cage.quads, len(xyz))
    sock = cage.group("mouth_sock") > 0.5
    cut = cycle(adj, xyz, (adj @ sock > 0) & ~sock)
    lip = (cage.group("upper_lip") > 0.5) | (cage.group("lower_lip") > 0.5)
    lip[cut] = False
    row = next(rings(adj, cut, lip, 1))
    return tuple(
        row[cage.group(group)[row] > 0.5] for group in ("upper_lip", "lower_lip")
    )


def profile(points, pair, x):
    values = []
    for ids in pair:
        idx = ids[np.argsort(points[ids, 0])]
        values.append(
            np.column_stack(
                [np.interp(x, points[idx, 0], points[idx, k]) for k in (1, 2)]
            )
        )
    upper, lower = values
    return np.column_stack((x, (upper + lower) / 2)), lower[:, 0] - upper[:, 0]


def sample_tracks(folder, oracle, frame, center, t):
    """Subpixel native portrait and independent pinhole samples near the rim."""
    files = json.loads((folder / "registration.json").read_text(encoding="utf8"))
    points = frame.from_upright(
        (center[None, :, :] + t[:, None, None] * [0, 1, 0]).reshape(-1, 3)
    )
    profiles = []
    confidence = []
    inputs = {}
    for name, index in VIEWS.items():
        photo = Path(files[name]["source"])
        key = folder / (name + ".npz")
        observation = oracle / f"{index:03d}.npz"
        inputs[name] = {
            k: digest(p)
            for k, p in [("portrait", photo), ("mapping", key), ("oracle", observation)]
        }
        native = cv2.imread(str(photo))
        with np.load(key, allow_pickle=False) as r:
            xy, depth, _ = project(points, r["W"], r["K"])
            grid = r["xy"]
            if (
                native is None
                or len(native) * grid.shape[1] != native.shape[1] * len(grid)
                or np.any(depth <= 0)
            ):
                raise ValueError("Invalid native lip camera")
            mapped = sample(grid, xy) * (len(native) / len(grid))
            score = sample(r["confidence"], xy)
            if (
                not np.isfinite(score).all()
                or (mapped < 0.5).any()
                or (mapped > np.array(native.shape[1::-1]) - 0.5).any()
            ):
                raise ValueError("Unregistered lip pixels")
            confidence.append(score.reshape(len(t), len(center)))
            profiles.append(
                sample(native, mapped)
                .reshape(len(t), len(center), 3)[:, :, ::-1]
                .mean(2)
                / 255.0
            )
        del native
        with np.load(observation, allow_pickle=False) as d:
            uv, z, _ = project(points, d["W"], d["K"])
            rgb = d["rgb"].astype(np.float32)
            if (
                (z <= 0).any()
                or (uv < 0.5).any()
                or (uv > np.array(rgb.shape[1::-1]) - 0.5).any()
            ):
                raise ValueError("Unsupported volumetric lip camera")
            profiles.append(sample(rgb, uv).reshape(len(t), len(center), 3).mean(2))
    return np.array(profiles), np.array(confidence), inputs


def fit_track(profiles, confidence, t):
    """One sample per column and view. Reject weak or truncated correspondences."""
    if (
        profiles.shape[0] != 6
        or profiles.shape[1] != len(t)
        or confidence.shape != (3, *profiles.shape[1:])
        or not np.isfinite(profiles).all()
    ):
        raise ValueError("Expected three registered lip pairs")
    tracks = []
    for row, image in enumerate(profiles):
        light = gaussian_filter(image, (2.5, 2))
        pos = light.argmin(0)
        active = (pos > 1) & (pos < len(t) - 2) & (np.ptp(light, axis=0) > 0.025)
        if row % 2 == 0:
            active &= confidence[row // 2, pos, np.arange(len(pos))] > 0.5
        tracks.append(np.where(active, t[pos], np.nan))
    tracks = np.asarray(tracks)
    valid = np.isfinite(tracks)
    if (valid.sum(0) < 3).any() or (valid[::2].sum(0) < 1).any():
        raise ValueError("Insufficient agreement at lip crease")
    median = np.nanmedian(tracks, axis=0)
    deviation = np.nanmedian(np.abs(tracks - median), axis=0)
    if np.percentile(deviation, 95) > 0.6 or np.max(np.abs(median)) > 1.8:
        raise ValueError("Inconsistent lip observations")
    return gaussian_filter1d(median, 3.1), tracks


def lower_lead(points, pair):
    """Blend to lower-lip overlap where the mandibular bank leads in depth."""
    depth = []
    for ids in pair:
        index = ids[np.argsort(points[ids, 0])]
        depth.append(
            np.interp(np.linspace(-14, 14, 81), points[index, 0], points[index, 2])
        )
    return float(ramp((np.median(depth[0] - depth[1]) - 1.25) / 0.65))


def correct(points, skin, profile_xyz, x, track, strength, lead=0.0):
    """Warp both banks with one smooth depth shear and no welded vertices.

    The lift follows the measured landmark track. The fold is tuned to cover
    the previous narrow slit at frontal and oblique angles. Compress the lower
    roll slightly toward the measured depth on the more prominent side.
    """
    if not 0 <= strength <= 1 or not 0 <= lead <= 1 or not np.isfinite(track).all():
        raise ValueError("Invalid lip shift")
    xx = points[:, 0]
    y = points[:, 1] - profile_xyz[:, 1]
    z = points[:, 2] - profile_xyz[:, 2]
    curve = np.interp(xx, x, track)
    fall = (
        ramp((22 + 0.12 * lead - abs(xx - (0.5 - 0.1 * lead))) / 2.45)
        * ramp((5.8 - abs(y)) / 4)
        * ramp((4.5 - z) / 3)
        * ramp((8 + z) / 3)
        * skin
        * strength
    )
    slope = 0.32 + 0.19 * np.exp(-(((abs(xx - 0.5) - 11.7) / 3.7) ** 2))
    edge = ramp((abs(xx - 0.5) - 15) / 4)
    upper_roll = -slope * 1.7 * np.tanh((z + 0.9) / 1.7) - 0.12 * y
    lower_roll = (
        0.36 + 0.14 * np.exp(-(((abs(xx - 0.5) - 10) / 5) ** 2)) + 0.24 * edge
    ) * 1.7 * np.tanh((z - 0.30) / 1.7) - (0.12 + 0.22 * edge) * y
    fold = (
        ((1 - lead) * upper_roll + lead * lower_roll)
        * ramp((4.5 - abs(y)) / 3)
        * ramp((4.8 - abs(z)) / 2.4)
    )
    dz = (
        0.30
        * ramp((y + 0.5) / 2)
        * ramp((6 - abs(y - 1.5)) / 3)
        * ramp((16 - abs(xx - 0.5)) / 5)
        * (0.75 + 0.35 * np.tanh(xx / 4))
    )
    result = points.copy()
    result[:, 1] += fall * (curve + fold)
    result[:, 2] += fall * dz
    return result


def closure_weight(gap):
    if not np.isfinite(gap).all() or not len(gap):
        raise ValueError("Invalid mouth aperture")
    return float(ramp((2.0 - np.median(gap)) / 1.7))


def build(subject, cage, source, registration, oracle, destination, *, takes=TAKES):
    with np.load(subject, allow_pickle=False) as f:
        frame = Registration(f["R"], f["t"])
    coarse = Surface.load(cage)
    base = Surface.load(source / "neutral.npz")
    if not np.array_equal(Refinement(coarse).quads, base.quads):
        raise ValueError("Invalid lip correspondence")
    tri = base.tri
    pair = tracks(coarse, frame)
    x = np.linspace(-21, 22, 216)
    t = np.linspace(-4, 4, 161)
    center, _ = profile(frame.upright(base.vertices), pair, x)
    observations, confidence, inputs = sample_tracks(
        registration, oracle, frame, center, t
    )
    track, candidates = fit_track(observations, confidence, t)
    (destination / "poses").mkdir(parents=True, exist_ok=False)
    (destination / "residuals").mkdir()
    (destination / "combined").mkdir()
    fit = destination / "lip-track.npz"
    np.savez(
        fit,
        x=x,
        t=t,
        center=center,
        track=track,
        candidates=candidates,
        confidence=confidence,
    )
    summary = {"inputs": inputs, "track": digest(fit), "poses": {}}
    skin = base.group("skin") > 0.5
    for take in takes:
        path = source / "poses" / (take.name + ".npz")
        target = destination / "poses" / path.name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if meta["sha256"] != digest(path):
            raise ValueError("Source pose changed")
        with np.load(path, allow_pickle=False) as data:
            before = data["vertices"]
        upright = frame.upright(before)
        _, gap = profile(upright, pair, x[np.abs(x) < 15])
        strength = closure_weight(gap)
        after = before.copy()
        count = 0
        if strength:
            local, _ = profile(upright, pair, upright[:, 0])
            final = correct(
                upright, skin, local, x, track, strength, lower_lead(upright, pair)
            )
            changed = (final != upright).any(1)
            after[changed] = frame.from_upright(final[changed])
            count = guard(before, after, tri)
            np.savez(target, vertices=after)
        else:
            shutil.copyfile(path, target)
        if take.name == "neutral":
            if not np.array_equal(before, base.vertices):
                raise ValueError("Neutral pose mismatch")
            replace(base, vertices=after).save(destination / "neutral.npz")
        delta = after - before
        peak = float(np.linalg.norm(delta, axis=1).max())
        if np.any(delta[~skin]) or peak > 2:
            raise ValueError("Out-of-bounds lip correction")
        residual = destination / "residuals" / path.name
        np.savez(residual, **decompose(before, delta, tri))
        previous = source / "residuals" / path.name
        with np.load(previous, allow_pickle=False) as r:
            combined = delta + r["delta"]
            direction = r["normals"]
        signed = np.einsum("ij,ij->i", combined, direction)
        tangent = combined - signed[:, None] * direction
        full = destination / "combined" / path.name
        np.savez(
            full, delta=combined, signed=signed, tangent=tangent, normals=direction
        )
        record = {
            "weight": strength,
            "initial_median_gap_mm": float(np.median(gap)),
            "peak_mm": peak,
            "changed": int((delta != 0).any(1).sum()),
            "local_faces": count,
        }
        meta["vermilion"] = record
        meta["inputs"].update(
            {
                str(p.resolve()): digest(p)
                for p in [path, source / "neutral.npz", previous, fit, residual, full]
            }
        )
        meta["sha256"] = digest(target)
        target.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        summary["poses"][take.name] = record
        print(take.name, record, flush=True)
    (destination / "vermilion.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subject", "cage", "source", "registration", "oracle", "destination"):
        parser.add_argument(name, type=Path)
    cv2.setNumThreads(2)
    build(**vars(parser.parse_args()))

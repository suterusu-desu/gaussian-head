# SPDX-License-Identifier: MIT
"""Final wetline fold and sampled corneal visibility on the displaced proof."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .deform import digest
from .rig import TAKES, Registration
from .rig_contact import eye_frame
from .rig_scalp import orientation_check
from .surface import Surface, cornea_axis, wet_markers


def closed_fold(xyz):
    """Shear both banks together as a function of depth, preserving their order.

    Bow the contact centerline around the corneal apex. The front of the
    upper lid occludes the inner lower lid in projection without welding.
    """
    x, y, z = xyz.T

    seam = 4.75 - 0.012 * x * x
    depth = -12.65 + 0.039 * x * x - z
    fade = (
        np.clip((3 - np.abs(y - seam)) / 1.8, 0, 1)
        * np.clip((4 - np.abs(depth)) / 2, 0, 1)
        * np.clip((13 - np.abs(x)) / 2, 0, 1)
    )
    return (-0.55 * (y - seam) + 0.36 * depth) * fade


def lid_adjustment(skin, blink):
    """Upright coordinates in mm, evaluated on the four discrete blink samples."""
    # Retreat the external support as the lid slides around the cornea.
    # Fall off towards the inner shell so the socket can never translate as
    # one block with the lash support. Always recheck the complete mesh.
    travel = {0.25: 0.67, 0.5: 0.90, 0.75: 0.92, 1.0: 0.72}
    result = skin.copy()
    if blink == 1:
        result[:, 1] += closed_fold(skin)
    x, y, z = result.T
    focus = (
        np.clip((10 - np.abs(y)) / 3, 0, 1)
        * np.clip((12 - np.abs(x)) / 4, 0, 1)
        * np.clip((-z) / 5, 0, 1)
    )
    radius = np.linalg.norm(result, axis=1)
    result[:, 2] += travel[blink] * focus * np.clip((radius - 13.6) / 1.45, 0, 1)
    return result


def limit_retreat(skin, proposed, shell, triangles, *, margin=0.16):
    """Bound the posterior motion by the actual wet surface at the new x/y.

    The incoming skin and shell are in the same scale-normalized skull
    frame. Project from outside the eye towards the skull. Allow for chords
    between samples by leaving a small reserve on the inner lid. This vertex
    constraint does not replace the final triangle-pair tests.
    """
    from .projection import Rays

    if not np.isfinite(margin) or margin <= 0 or skin.shape != proposed.shape:
        raise ValueError("Invalid lid motion bound")
    wanted = proposed[:, 2] - skin[:, 2]
    ids = np.flatnonzero((wanted > 0) & (skin[:, 2] < 0))
    if not len(ids):
        return proposed
    origins = proposed[ids].copy()
    origins[:, 2] = np.min(shell[:, 2]) - 1
    rays = Rays(shell, triangles)
    hits, _, length = rays.cast(origins, np.broadcast_to([0, 0, 1], origins.shape))
    mask = hits >= 0
    ids = ids[mask]
    available = origins[mask, 2] + length[mask] - skin[ids, 2] - margin
    # Keep the withdrawal monotone in available depth. The short transition
    # band avoids a crease where a free surface meets the constrained one.
    allowed = wanted[ids] * np.clip(available / (wanted[ids] + 0.5 * margin), 0, 1)
    result = proposed.copy()
    result[ids, 2] = skin[ids, 2] + allowed
    return result


def local_eye(upright, geometry, side):
    mask = geometry.group("left" if side > 0 else "right") > 0.5
    sclera = upright[mask & (geometry.group("sclera_exteriors") > 0.99)]
    pupils = upright[mask & (geometry.group("pupils") > 0.99)]
    center, _, radius = eye_frame(sclera, pupils)
    axis = cornea_axis(wet_markers(upright, geometry.tile, 1003 if side > 0 else 1005))
    return mask, center, axis, radius


def exposed(rays, tile, side, degrees, step_mm, center):
    """Opaque geometry, orthographic first hits in a 28 x 22 mm window."""
    theta = np.deg2rad(side * degrees)
    horizontal = np.array([np.cos(theta), 0, np.sin(theta)])
    direction = np.array([-np.sin(theta), 0, np.cos(theta)])

    shell = [1002, 1003] if side > 0 else [1004, 1005]
    yy, xx = np.mgrid[-11:11:step_mm, -14:14:step_mm]
    count = 0
    for offset in range(0, xx.size, 65536):
        block = slice(offset, offset + 65536)
        origins = (
            center
            + xx.ravel()[block, None] * horizontal
            + yy.ravel()[block, None] * [0, 1, 0]
            - 250 * direction
        )
        hits, _, _ = rays.cast(origins, np.broadcast_to(direction, origins.shape))
        count += int(np.isin(tile[hits[hits >= 0]], shell).sum())
    return count


def build(subject, source, destination, *, takes=TAKES):
    with np.load(subject, allow_pickle=False) as fit:
        frame = Registration(fit["R"], fit["t"])
    geometry = Surface.load(source / "neutral.npz")
    tri = geometry.tri
    skin = geometry.group("skin") > 0.5
    (destination / "poses").mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "neutral.npz", destination / "neutral.npz")
    shutil.copyfile(source / "scalp-lock.json", destination / "scalp-lock.json")
    tiles = geometry.tile
    shells = {}
    for side, tile in ((1, 1003), (-1, 1005)):
        selection = tri[tiles[tri[:, 0]] == tile]
        ids, local = np.unique(selection, return_inverse=True)
        shells[side] = (ids, local.reshape(-1, 3))
    for take in takes:
        path = source / "poses" / (take.name + ".npz")
        target = destination / "poses" / path.name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["sha256"] != digest(path):
            raise ValueError(f"Input hash mismatch for {take.name}")
        if not take.blink:
            shutil.copyfile(path, target)
            shutil.copyfile(path.with_suffix(".json"), target.with_suffix(".json"))
            continue
        with np.load(path, allow_pickle=False) as data:
            vertices = data["vertices"]
        upright = frame.upright(vertices)
        points = vertices.copy()
        constrained = 0
        for side in (1, -1):
            mask, center, _, radius = local_eye(upright, geometry, side)
            region = skin & mask
            # Work in per-eye normalized units. The carrier is in the upright
            # skull frame; only the globe and cornea rotate with the optical axis.
            scale = radius / 12.45
            current = (upright[region] - center) / scale
            proposed = lid_adjustment(current, take.blink)
            shell, faces = shells[side]
            result = limit_retreat(
                current, proposed, (upright[shell] - center) / scale, faces
            )
            constrained += int((result[:, 2] < proposed[:, 2] - 1e-9).sum())
            changed = np.any(current != result, axis=1)
            ids = np.flatnonzero(region)[changed]
            points[ids] = frame.from_upright(result[changed] * scale + center)
        ids = np.flatnonzero(np.any(points != vertices, axis=1))
        orientation_check(vertices, points, tri)
        np.savez(target, vertices=points)
        meta["sha256"] = digest(target)
        meta["inputs"].update({str(p.resolve()): digest(p) for p in [path, subject]})
        meta["lid_adjustment"] = {
            "changed_vertices": len(ids),
            "dome_limited_vertices": constrained,
            "peak_mm": float(np.linalg.norm(points - vertices, axis=1).max()),
        }
        target.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(take.name, meta["lid_adjustment"], flush=True)


def exposure_report(subject, directory, *, takes=TAKES):
    from .projection import Rays

    with np.load(subject, allow_pickle=False) as fit:
        frame = Registration(fit["R"], fit["t"])
    geometry = Surface.load(directory / "neutral.npz")
    tri = geometry.tri
    tile = np.tile(geometry.quad_udim_tiles, 2)
    measurements = {}
    for take in takes:
        if not take.blink and take.name != "neutral":
            continue
        with np.load(
            directory / "poses" / (take.name + ".npz"), allow_pickle=False
        ) as data:
            upright = frame.upright(data["vertices"])
            rays = Rays(upright, tri)
        step = 0.025 if take.blink == 1 else 0.05
        angles = range(0, 91, 15) if take.blink == 1 else [0, 45, 90]
        counts = {}
        for side, sign in (("left", 1), ("right", -1)):
            _, center, axis, radius = local_eye(upright, geometry, sign)
            counts[side] = {
                angle: exposed(rays, tile, sign, angle, step, center + axis * radius)
                for angle in angles
            }
        measurements[take.name] = {"step_mm": step, "hits": counts}
        print(take.name, counts, flush=True)
    (directory / "eye-exposure.json").write_text(
        json.dumps(measurements, indent=2), encoding="utf-8"
    )
    for side in ("left", "right"):
        for take in takes:
            if take.blink == 1 and any(measurements[take.name]["hits"][side].values()):
                raise ValueError(f"Exposed eye on full closure in {take.name}, {side}")
        if not all(measurements["neutral"]["hits"][side].values()):
            raise ValueError("Neutral visibility control failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("subject", "source", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(**vars(args))
    exposure_report(args.subject, args.destination)

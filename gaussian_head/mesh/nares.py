# SPDX-License-Identifier: MIT
"""Conservative multiview alar rim adjustment for registered GNM v4 heads in mm."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ._support.untangle import find_self_intersections
from .deform import digest
from .projection import Rays, project, ramp
from .rig import TAKES
from .rig_scalp import orientation_check
from .surface import Surface, normals


def observe(mesh, camera, tip, axes):
    """Use calibrated camera pixels near the nasal base and first hits only."""
    with np.load(camera, allow_pickle=False) as d:
        W, K = d["W"].astype(float), d["K"].astype(float)
        center = tip + np.array([0, 4, 11]) @ axes
        pixel, depth, _ = project(center[None], W, K)
        if depth[0] <= 0 or not 1 <= K[0, 0] / depth[0] <= 40:
            raise ValueError("Unsupported nasal camera scale")
        pixel_scale = K[0, 0] / depth[0]
        w, h = np.rint(np.array([17, 9]) * pixel_scale).astype(int)
        y, x = np.mgrid[-h:h, -w:w]
        xy = np.floor(np.c_[x.ravel(), y.ravel()] + pixel).astype(int)

        def crop(name):
            image = d[name]
            if xy.min() < 0 or np.any(xy.max(0) >= image.shape[:2][::-1]):
                raise ValueError("Nasal observation falls outside image")
            return image[xy[:, 1], xy[:, 0]].astype(float)

        result = {k: crop(k) for k in ("rgb", "depth", "sigma", "skin")}
    origin = -W[:3, :3].T @ W[:3, 3]
    rays = (np.c_[xy + 0.5, np.ones(len(xy))] @ np.linalg.inv(K).T) @ W[:3, :3]
    result.update(origin=origin, rays=rays, W=W, K=K, pixels_per_mm=float(pixel_scale))
    fi, hit, z = trace(mesh, result)
    result.update(fi=fi, local=(hit - tip) @ axes.T, z=z)
    return result


def trace(mesh, view):
    rays = view["rays"]
    W = view["W"]
    tri = mesh.tri
    fi, bary, _ = Rays(mesh.vertices, tri).cast(
        np.broadcast_to(view["origin"], rays.shape), rays
    )
    if (fi < 0).any():
        raise ValueError("Unexpected missing facial hit")
    hit = np.einsum("ni,nij->nj", bary, mesh.vertices[tri[fi]])
    return fi, hit, hit @ W[2, :3] + W[2, 3]


def rim_field(local, skin, center, anterior, posterior, lift, advance):
    """Lift the anterior alar rim while leaving the posterior sill and septum fixed."""
    if not (anterior + 2 < posterior and 0 < lift <= 1.45 and 0 <= advance <= 1.10):
        raise ValueError("Unsupported nasal profile")
    x, y, z = local.T
    weight = ramp((6.5 - abs(x - center[0])) / 4) * ramp((6.2 - abs(y - center[1])) / 4)
    weight *= ramp((z - anterior + 6) / 4) * ramp(
        (posterior + 0.25 - z) / (posterior - anterior - 1)
    )
    weight *= skin
    return weight[:, None] * np.array([0.0, -lift, -lift * advance])


def stable(view, side):
    x, y, _ = view["local"].T
    return (
        (view["sigma"] < 1)
        & (view["skin"] > 0.60)
        & (abs(view["z"] - view["depth"]) < 2)
        & (abs(y - 4) < 5)
        & (abs(x * side - 8) < 5)
    )


def estimate(mesh, views, local):
    """Estimate nasal vestibule labels from several calibrated inferior views.

    Dark first hits on at least two underside cameras label the nasal bed.
    Compare its posterior projected half with the frontal shadow. Bound the
    superior motion and compensate for local signed camera-depth bias.
    """
    tri = mesh.tri
    votes = np.zeros(len(local), int)
    front = views[0]
    for k, view in views.items():
        if k:
            dark = view["rgb"].mean(1) < 0.055
            votes[np.unique(tri[view["fi"][dark]])] += 1
    delta = np.zeros_like(local)
    report = {}
    markers = {}
    for side in (-1, 1):
        seeds = (votes >= 2) & (local[:, 0] * side > 0)
        target = (front["rgb"].mean(1) < 0.055) & (front["local"][:, 0] * side > 0)
        if seeds.sum() < 50 or target.sum() < 20:
            raise ValueError("Insufficient nasal evidence")
        center = np.median(front["local"][target], axis=0)
        if not 7 < abs(center[0]) < 12:
            raise ValueError("Ambiguous nasal center")
        near, far = np.percentile(local[seeds, 2], [5, 95])
        deep = seeds & (local[:, 2] > (near + far) / 2)
        actual = deep[tri[front["fi"]]].mean(1) > 0.5
        reliable = stable(front, side)
        if actual.sum() < 20 or reliable.sum() < 50:
            raise ValueError("No frontal nasal correspondence")
        gap = np.median(front["local"][actual, 1]) - center[1]
        bias = np.median((front["z"] - front["depth"])[reliable])
        advance = float(np.clip(0.30 + 0.90 * bias, 0, 1.05))
        lift = min(float(gap), 1.42, 1.75 / np.hypot(1, advance))
        delta += rim_field(
            local, mesh.group("skin") > 0.5, center, near, far, lift, advance
        )
        report[side] = {
            "center_from_tip_mm": center.tolist(),
            "bed_depth_bounds_mm": [near, far],
            "bed_vertices": int(seeds.sum()),
            "vertical_gap_mm": gap,
            "reliable_depth_bias_mm": bias,
            "superior_mm": lift,
            "anterior_mm": lift * advance,
        }
        markers[side] = deep
    return delta, report, markers


def guard(before, after, tri):
    """Test changed faces against every part intersecting the full changed region."""
    orientation_check(before, after, tri)
    touched = (before != after).any(1)[tri].any(1)
    if not touched.any() or not np.isfinite(after).all():
        raise ValueError("Missing or nonfinite nasal shift")
    xyz = after[tri[touched]].reshape(-1, 3)
    candidates = np.ones(len(tri), bool)
    for axis in range(3):
        x = after[:, axis][tri]
        candidates &= (x.max(1) >= xyz[:, axis].min() - 0.05) & (
            x.min(1) <= xyz[:, axis].max() + 0.05
        )
    hits = find_self_intersections(after, tri[candidates])
    if hits["count"]:
        raise ValueError("Nasal intersection")
    return int(candidates.sum())


def registration(base, target, views, markers):
    """Report actual first-hit counts, pixel overlap and reliable depth residuals.

    A projected nasal bed is a visibility proxy. A dark source pixel alone
    does not determine the depth, or the dimensions of an airway.
    """
    tri = base.tri
    stats = {}
    for k, view in views.items():
        fi, _, z = trace(target, view)
        stats[k] = {}
        for side, deep in markers.items():
            target_pixel = (view["rgb"].mean(1) < 0.105) & (
                view["local"][:, 0] * side > 0
            )
            good = stable(view, side)
            if not good.any() or not target_pixel.any():
                raise ValueError("Missing depth or colour support")
            record = {
                "target_pixels": int(target_pixel.sum()),
                "stable_pixels": int(good.sum()),
            }
            for name, indices, depth in (
                ("before", view["fi"], view["z"]),
                ("after", fi, z),
            ):
                bed = deep[tri[indices]].mean(1) > 0.5
                overlap = int((bed & target_pixel).sum())
                record[name] = {
                    "bed_pixels": int(bed.sum()),
                    "dark_hit_pixels": overlap,
                    "iou": overlap / float((bed | target_pixel).sum()),
                    "projected_bed_mm2": float(bed.sum() / view["pixels_per_mm"] ** 2),
                    "median_absolute_camera_error_mm": float(
                        np.median(np.abs(depth - view["depth"])[good])
                    ),
                }
            stats[k][side] = record
    if any(v["after"]["iou"] <= v["before"]["iou"] for v in stats[0].values()):
        raise ValueError("Nasal bed lost agreement with frontal shadow")
    return stats


def decompose(before, delta, tri):
    """Project the full world-mm change onto the undeformed pose normals."""
    direction = normals(before, tri)
    signed = np.einsum("ij,ij->i", direction, delta)
    tangent = delta - direction * signed[:, None]
    if not np.allclose(
        signed[:, None] * direction + tangent, delta, atol=1.0e-10, rtol=0
    ):
        raise ValueError("Non-finite nasal correction")
    return {"delta": delta, "signed": signed, "tangent": tangent, "normals": direction}


def build(source, oracle, destination, *, takes=TAKES):
    base = Surface.load(source / "neutral.npz")
    tri = base.tri
    with np.load(oracle / "000.npz", allow_pickle=False) as front:
        axes = front["W"][:3, :3].astype(float)
    nose = base.vertices[base.group("nose_region") > 0.5]
    tip = nose[np.argmin(nose @ axes[2])]
    local = (base.vertices - tip) @ axes.T
    views = {
        i: observe(base, oracle / f"{i:03d}.npz", tip, axes)
        for i in (0, 12, 25, 27, 29)
    }
    delta, report, markers = estimate(base, views, local)
    delta = delta @ axes
    print(report, flush=True)
    changed = (delta != 0).any(1)
    if np.linalg.norm(delta, axis=1).max() > 1.750001:
        raise ValueError("Excessive rim shift")
    target = replace(base, vertices=base.vertices + delta)
    guard(base.vertices, target.vertices, tri)
    alignment = registration(base, target, views, markers)
    (destination / "poses").mkdir(parents=True, exist_ok=False)
    target.save(destination / "neutral.npz")
    (destination / "registration.json").write_text(
        json.dumps(alignment, indent=2), encoding="utf8"
    )
    (destination / "residuals").mkdir()
    for take in takes:
        path = source / "poses" / (take.name + ".npz")
        dest = destination / "poses" / path.name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if digest(path) != meta["sha256"]:
            raise ValueError("Source hash mismatch")
        with np.load(path, allow_pickle=False) as f:
            before = f["vertices"]
        if before.shape != delta.shape or not np.isfinite(before).all():
            raise ValueError("Invalid source pose")
        if take.name == "neutral" and not np.array_equal(before, base.vertices):
            raise ValueError("Neutral does not match template")
        after = before + delta
        count = guard(before, after, tri)
        values = decompose(before, delta, tri)
        signed, tangent = values["signed"], values["tangent"]
        residual = destination / "residuals" / path.name
        np.savez(residual, **values)
        np.savez(dest, vertices=after)
        meta["inputs"].update(
            {
                str(p.resolve()): digest(p)
                for p in [path, source / "neutral.npz", residual]
            }
        )
        meta["sha256"] = digest(dest)
        meta["nares"] = {
            "changed": int(changed.sum()),
            "local_faces": count,
            "signed_mm": [float(signed.min()), float(signed.max())],
            "tangential_max_mm": float(np.linalg.norm(tangent, axis=1).max()),
        }
        dest.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        print(take.name, meta["nares"], flush=True)
    (destination / "nares.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "oracle", "destination"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))

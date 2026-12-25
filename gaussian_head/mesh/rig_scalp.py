# SPDX-License-Identifier: MIT
"""Clamp the final displaced head to an authored scalp domain without altering source assets."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .deform import digest
from .rig import TAKES
from .rig_contact import graph
from .surface import Surface


def scalp_weights(surface, ids, width_mm):
    """Cubic falloff across metric quad edges. Zero on roots, one off scalp."""
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= len(surface.quads) * 2
    ):
        raise ValueError("Expected eligible triangle indices")
    if not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("Invalid geodesic width")
    vertices = surface.vertices
    roots = np.unique(surface.tri[ids])
    if not (surface.group("skin_exterior")[roots] > 0.5).all():
        raise ValueError("Roots must lie on the skin exterior")
    edges = graph(surface.quads, len(vertices))
    a, b = edges.nonzero()
    edges.data[:] = np.linalg.norm(vertices[a] - vertices[b], axis=1)
    distance = dijkstra(edges, indices=roots, min_only=True, limit=width_mm)
    u = np.minimum(distance / width_mm, 1)
    return roots, u * u * (3 - 2 * u)


def lock(vertices, posed, roots, weights):
    """Keep exact correspondence on the final carrier, including stationary poses."""
    result = posed.copy()
    if not np.array_equal(vertices[roots], posed[roots]):
        region = weights < 1
        delta = posed[region] - vertices[region]
        result[region] = vertices[region] + delta * weights[region, None]
    if not np.array_equal(vertices[roots], result[roots]):
        raise ValueError("Non-rigid scalp")
    return result


def orientation_check(before, after, triangles):
    moving = np.any(before != after, axis=1)
    subset = triangles[moving[triangles].any(1)]

    def cross(points):
        a, b, c = points[subset].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    if np.any((cross(before) * cross(after)).sum(1) <= 0):
        raise ValueError("Scalp transition inverted a triangle")


def build(source, scalp, destination, width_mm=6.0, *, takes=TAKES):
    base = Surface.load(source / "neutral.npz")
    with np.load(scalp, allow_pickle=False) as data:
        roots, weights = scalp_weights(base, data["triangles"], width_mm)
    (destination / "poses").mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "neutral.npz", destination / "neutral.npz")
    summary = {
        "root_vertices": len(roots),
        "taper_vertices": int(np.sum((weights > 0) & (weights < 1))),
        "width_mm": width_mm,
        "poses": {},
    }
    triangles = base.tri
    for take in takes:
        path = source / "poses" / (take.name + ".npz")
        target = destination / "poses" / path.name
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["sha256"] != digest(path):
            raise ValueError(f"Stale surface receipt for {take.name}")
        with np.load(path, allow_pickle=False) as data:
            points = data["vertices"]
        if points.shape != base.vertices.shape or not np.isfinite(points).all():
            raise ValueError("Invalid pose")
        final = lock(base.vertices, points, roots, weights)
        orientation_check(points, final, triangles)
        delta = np.linalg.norm(final - points, axis=1)
        stats = {
            "max_correction_mm": float(delta.max()),
            "changed_vertices": int(np.count_nonzero(delta)),
            "max_root_motion_mm": float(
                np.linalg.norm(final[roots] - base.vertices[roots], axis=1).max()
            ),
        }
        if np.any(delta):
            np.savez(target, vertices=final)
        else:
            shutil.copyfile(path, target)
        meta["sha256"] = digest(target)
        meta["inputs"].update(
            {str(p.resolve()): digest(p) for p in [source / "neutral.npz", scalp, path]}
        )
        meta["scalp_lock"] = {**stats, "width_mm": width_mm}
        # The old cage distance predates this second geometric adjustment.
        meta["source_max_mm"] = meta.pop("max_mm")
        target.with_suffix(".json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        summary["poses"][take.name] = stats
        print(take.name, stats, flush=True)
    (destination / "scalp-lock.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scalp", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--width-mm", type=float, default=6.0)
    build(**vars(parser.parse_args()))

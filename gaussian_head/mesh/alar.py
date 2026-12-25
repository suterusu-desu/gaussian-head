# SPDX-License-Identifier: MIT
"""Source-guided alar and nasal sill refinement of displaced GNM geometry.

All units are capture millimetres. Oriented camera depth samples constrain
a compact fairing of both alar rims, while the centerline is kept separate
from the sill shear. Export vertex offsets for the final assembly. Always
recheck the combined assembly after any other modifiers.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import diags

from .deform import digest
from .nares import guard, observe
from .projection import ramp
from .rig import TAKES
from .rig_contact import graph
from .surface import Surface, normals, unit


def domain(base, v, tip):
    """Quad graph and local support weights relative to the most anterior point."""
    local = v - tip
    x, y, z = local.T
    later = abs(x)
    skin = base.group("skin") > 0.5
    active = (later < 19) & (y > -12) & (y < 13) & (z < 23) & skin
    ids = np.flatnonzero(active)
    if not len(ids):
        raise ValueError("Missing nasal geometry")
    edges = graph(base.quads, len(v))[ids, :][:, ids]
    avg = diags(1 / np.maximum(edges.sum(axis=1).A.ravel(), 1)) @ edges
    interior = (
        active
        * ramp((16 - later) / 3)
        * ramp((y + 9) / 5)
        * ramp((10.4 - y) / 2.4)
        * ramp((22 - z) / 3)
    )
    sill = (
        ramp((y - 3.5) / 2)
        * ramp((10.9 - y) / 2)
        * ramp((later - 1.2) / 2)
        * ramp((13 - later) / 3)
        * ramp((z - 8) / 3)
        * ramp((20 - z) / 3)
    )
    roof = (
        ramp((y + 1) / 2)
        * ramp((6.5 - y) / 2)
        * ramp((later - 1.5) / 2)
        * ramp((13 - later) / 3)
        * ramp((14 - z) / 4)
    )
    column = ramp((y - 3) / 2) * ramp((7 - later) / 3) * ramp((16 - z) / 4)
    return ids, avg, interior[ids], sill[ids], roof[ids], column[ids]


def support(local, v, tri, views):
    """Confidence-weighted normal displacement from first-hit depth residuals."""
    ids, avg, *_ = local
    n = normals(v, tri)
    weighted = np.zeros(len(v))
    weight = np.zeros(len(v))
    for view in views.values():
        rays = unit(view["rays"])
        idx = tri[view["fi"]]
        dot = -np.sum(rays * n[idx].mean(1), axis=1)
        residual = (view["z"] - view["depth"]) * dot
        w = (
            ramp((view["skin"] - 0.20) / 0.60)
            * ramp((1.6 - view["sigma"]) / 0.9)
            * ramp((dot - 0.17) / 0.55)
            * ramp((2.3 - abs(residual)) / 1.4)
        )
        for corners in idx.T:
            np.add.at(weight, corners, w)
            np.add.at(weighted, corners, w * residual)
    w = weight[ids]
    num = weighted[ids]
    for _ in range(25):
        w = 0.4 * w + 0.6 * (avg @ w)
        num = 0.4 * num + 0.6 * (avg @ num)
    return num / (w + 2)


def volume(local, v, delta, sigma=0.75):
    """Blur the measured vector field in 3D to protect very narrow folds."""
    ids, _, active, *_ = local
    points = v[ids]
    q = (points - points.min(0)) / 0.25 + 1
    shape = np.ceil(q.max(0)).astype(int) + 2
    if np.any(shape > 200):
        raise ValueError("Oversized nasal support")
    weight = np.zeros(shape)
    total = np.zeros((*shape, 3))
    lower = np.floor(q).astype(int)
    for off in np.ndindex(2, 2, 2):
        idx = lower + off
        w = np.prod(1 - abs(idx - q), axis=1)
        np.add.at(weight, tuple(idx.T), w)
        np.add.at(total, tuple(idx.T), delta[ids] * w[:, None])
    sm = gaussian_filter(weight, sigma / 0.25)
    w = map_coordinates(sm, q.T, order=1)
    result = np.zeros_like(v)
    for axis in range(3):
        f = gaussian_filter(total[..., axis], sigma / 0.25)
        result[ids, axis] = map_coordinates(f, q.T, order=1) / (w + 0.0001) * active
    return v + result


def fair(local, v, tri, r, loops=60, sigma=0.75, amount=0.68, ridge=0.32):
    """Relax only the compact patch, then add the low-pass measured relief."""
    ids, avg, active, sill, roof, col = local
    points = v[ids].copy()
    mix = active * np.maximum(amount * sill, ridge * roof)
    for _ in range(loops):
        points += (avg @ points - points) * mix[:, None]
    p = v.copy()
    p[ids] = points
    w = active * (0.25 + 0.47 * col + 0.12 * roof)
    disp = np.zeros_like(v)
    disp[ids] = w[:, None] * np.clip(r[:, None], -0.4, 0.86) * normals(p, tri)[ids]
    q = volume(local, v, disp, sigma)
    return p + (q - v)


def shear(base, p, tip, amplitude=0.23):
    """Roll the protruding inner sill back into the shadow of the nostril."""
    x, y, z = (p - tip).T
    xx = abs(x)
    k = (
        ramp((xx - 1.75) / 1.6)
        * ramp((8.3 - xx) / 3.75)
        * ramp((3.2 - abs(y - 6.5)) / 2.2)
        * ramp((5 - abs(z - 12.1)) / 3)
    )
    k *= base.group("skin") > 0.5
    pp = p.copy()
    pp[:, 1] += k * amplitude * 1.55 * np.tanh((z - 12.1) / 1.55)
    return pp


def solve(base, oracle):
    with np.load(oracle / "000.npz", allow_pickle=False) as f:
        axes = f["W"][:3, :3].astype(float)
    if np.allclose(axes, np.eye(3), atol=1e-14):
        axes = np.eye(3)
    nose = base.vertices[base.group("nose_region") > 0.5]
    if not len(nose):
        raise ValueError("Missing nasal region")
    apex = nose[np.argmin(nose @ axes[2])]
    camera_files = [oracle / f"{n:03d}.npz" for n in (0, 12, 25, 27, 29)]
    views = {p.stem: observe(base, p, apex, axes) for p in camera_files}
    v = base.vertices @ axes.T
    tip = apex @ axes.T
    region = domain(base, v, tip)
    residual = support(region, base.vertices, base.tri, views)
    posed = shear(base, fair(region, v, base.tri, residual), tip)
    delta = (posed - v) @ axes
    if not np.isfinite(delta).all() or np.max(np.linalg.norm(delta, axis=1)) > 1.0:
        raise ValueError("Unsupported alar correction")
    return delta, {str(p.resolve()): digest(p) for p in camera_files}


def orient(before, after, faces):
    def cross(x):
        a, b, c = x[faces].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    old, new = cross(before), cross(after)
    cosine = np.sum(unit(old) * unit(new), axis=1)
    area = np.sum(old * new, axis=1) / np.maximum(np.sum(old * old, axis=1), 1e-20)
    return float(cosine.min()), float(area.min())


def limit(points, delta, faces):
    """Limit the field if a deformed alar bank would fold through itself."""
    subset = faces[np.any(delta != 0, axis=1)[faces].any(1)]
    if not len(subset):
        raise ValueError("Empty alar field")
    for amount in (1.0, 0.60, 0.40):
        target = points + amount * delta
        cosine, ratio = orient(points, target, subset)
        if cosine > 0.08 and ratio > 0.04:
            return amount, cosine, ratio
    raise ValueError("Unsupported local distortion")


def build(source, oracle, destination, articulation=None):
    neutral = source / "neutral.npz"
    base = Surface.load(neutral)
    delta, cameras = solve(base, oracle)
    folder = destination / "deltas"
    folder.mkdir(parents=True, exist_ok=False)
    paths = [source / "poses" / (take.name + ".npz") for take in TAKES]
    if articulation:
        if digest(articulation / "neutral.npz") != digest(neutral):
            raise ValueError("Articulation neutral differs")
        paths.extend(
            articulation / "poses" / (name + ".npz")
            for name in ["gaze", "gaze_blink", "jaw_only", "tongue_out", "tongue_blink"]
        )
        paths.extend(sorted((articulation / "poses").glob("steer_*.npz")))
    report = {"oracle": cameras, "neutral": digest(neutral), "poses": {}}
    tri = base.tri
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            origin = data["vertices"]
        if origin.shape != base.vertices.shape or not np.isfinite(origin).all():
            raise ValueError("Invalid nasal source")
        amount, cosine, ratio = limit(origin, delta, tri)
        change = amount * delta
        end = origin + change
        checked = guard(origin, end, tri)
        file = folder / path.name
        np.savez(file, delta=change)
        if path.stem == "neutral":
            if not np.array_equal(origin, base.vertices) or amount != 1:
                raise ValueError("Mismatched nasal neutral")
            replace(base, vertices=end).save(destination / "neutral.npz")
        report["poses"][path.stem] = {
            "input": str(path.resolve()),
            "source_sha256": digest(path),
            "delta_sha256": digest(file),
            "weight": amount,
            "local_faces": checked,
            "min_cosine": cosine,
            "min_signed_area_ratio": ratio,
            "peak_mm": float(np.linalg.norm(change, axis=1).max()),
        }
        print(path.stem, amount, checked, flush=True)
    (destination / "local.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "oracle", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--articulation", type=Path)
    build(**vars(parser.parse_args()))

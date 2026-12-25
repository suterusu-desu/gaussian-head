"""Triangulate compact pigment marks. Reject single-view shadows and hairs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .projection import Rays, interpolate, sample
from .surface import Surface, normals, unit


def components(light, pitch):
    """Negative contrast at the scale of freckles and nevi, in native pixels."""
    if not (np.isfinite(pitch) and pitch > 0) or light.ndim != 2:
        raise ValueError("Invalid luminance or projected scale")
    # Threshold on display-relative luminance. All measurements below use
    # pixels inside the component and an independent surrounding annulus.
    field = cv2.GaussianBlur(light, (0, 0), max(0.5, 0.075 * pitch))
    base = cv2.GaussianBlur(field, (0, 0), max(1, 1.15 * pitch))
    binary = ((field < base * 0.76) & (base > 75)).astype("u1")
    _, _, boxes, centers = cv2.connectedComponentsWithStats(binary)
    for i, (x, y, w, h, area) in enumerate(boxes[1:], 1):
        if not 0.085 < area / pitch**2 < 5.5:
            continue
        if max(w, h) > 2.9 * min(w, h) or area < 0.34 * w * h:
            continue
        radius = float(np.sqrt(area / np.pi))
        pad = int(np.ceil(radius * 3))
        u, v = np.rint(centers[i]).astype(int)
        if min(u, v, light.shape[1] - u - 1, light.shape[0] - v - 1) < pad:
            continue
        block = field[v - pad : v + pad + 1, u - pad : u + pad + 1]
        rows, cols = np.mgrid[-pad : pad + 1, -pad : pad + 1]
        d = np.hypot(cols, rows)
        outer = block[(d > 1.7 * radius) & (d <= 2.6 * radius)]
        if not len(outer) or np.std(outer) > 0.165 * np.mean(outer):
            continue
        inner = block[d <= 0.60 * radius]
        ratio = (float(inner.mean()) + 3) / (float(np.median(outer)) + 3)
        if ratio > 0.64:
            continue
        yield (*centers[i] + 0.5, radius / pitch, -2.1 * np.log(ratio))


def unproject(points, flow, confidence, scale):
    """Invert smooth capture-to-still flow locally, discarding folds and ambiguity."""
    grid = flow.reshape(-1, 2)
    tree = cKDTree(grid)
    target = points / scale
    distance, index = tree.query(target, k=9)
    y, x = np.divmod(index, flow.shape[1])
    samples = np.stack((x, y), axis=-1) + 0.5
    local = grid[index] - target[:, None]
    design = np.concatenate((local, np.ones_like(local[:, :, :1])), axis=2)
    fit = np.linalg.pinv(design) @ samples
    err = np.linalg.norm(design @ fit - samples, axis=-1).max(1)
    supported = (
        (distance[:, -1] < 4) & (err < 0.40) & (np.linalg.det(fit[:, :2]) > 0.45)
    )
    quality = sample(confidence, fit[:, 2])
    return fit[:, 2], quality * supported


def candidates(surface, folder, name, rays, normal, metadata):
    reg = metadata[name]
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        W, K, flow, confidence = (f[k] for k in ("W", "K", "xy", "confidence"))
    image = cv2.imread(reg["source"], cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError("Missing native portrait")
    scale = len(image) / len(flow)
    center = np.mean(surface.vertices[surface.group("pupils") > 0.5], axis=0)
    depth = center @ W[2, :3] + W[2, 3]
    pitch = K[0, 0] * scale / depth
    marks = np.asarray(list(components(image, pitch)))
    if not len(marks):
        return []
    xy, conf = unproject(marks[:, :2], flow, confidence, scale)
    origin = -W[:3, :3].T @ W[:3, 3]
    direction = unit((np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(K).T) @ W[:3, :3])
    ids, bc, _ = rays.cast(np.broadcast_to(origin, direction.shape), direction)
    tri = surface.tri[ids]
    facing = -np.sum(interpolate(normal, tri, bc) * direction, axis=1)
    xyz = interpolate(surface.vertices, tri, bc)
    allowed = np.maximum.reduce(
        [
            surface.group(k)
            for k in (
                "left_zygomatic_region",
                "right_zygomatic_region",
                "left_cheek_region",
                "right_cheek_region",
                "right_infraorbital_region",
                "left_infraorbital_region",
                "chin_region",
                "forehead_region",
                "left_orbital_region",
                "right_orbital_region",
                "left_temple_region",
                "right_temple_region",
            )
        ]
    )
    eligible = (ids >= 0) & (facing > 0.40) & (conf > 0.24)
    eligible &= interpolate(allowed, tri, bc) > 0.7
    rim = surface.vertices[surface.group("eyelid_shrinkwrap") > 0.5]
    if not len(rim):
        raise ValueError("Missing lid markers for pigment exclusion")
    eligible &= cKDTree(rim).query(xyz)[0] > 4.0
    return [
        {
            "camera": name,
            "xyz": xyz[i].tolist(),
            "pixel": marks[i, :2].tolist(),
            "radius_mm": float(marks[i, 2] / np.sqrt(facing[i])),
            "absorbance": float(marks[i, 3]),
            "confidence": float(conf[i] * facing[i]),
        }
        for i in np.flatnonzero(eligible)
    ]


def consensus(rows, tolerance_mm=1.7):
    result = []
    if len(rows) < 2:
        return result
    xyz = np.array([r["xyz"] for r in rows])
    tree = cKDTree(xyz)
    assigned = set()
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["confidence"])
    for i in order:
        if i in assigned:
            continue
        by_view = {rows[i]["camera"]: i}
        near = tree.query_ball_point(xyz[i], tolerance_mm)
        for j in sorted(near, key=lambda j: np.linalg.norm(xyz[j] - xyz[i])):
            if (
                j not in assigned
                and 0.52 < rows[j]["radius_mm"] / rows[i]["radius_mm"] < 1.95
            ):
                by_view.setdefault(rows[j]["camera"], j)
        if len(by_view) < 2:
            continue
        indices = list(by_view.values())
        assigned.update(indices)
        w = np.array([rows[j]["confidence"] for j in indices]) ** 2
        result.append(
            {
                "xyz": np.average(xyz[indices], weights=w, axis=0).tolist(),
                "radius_mm": float(np.median([rows[j]["radius_mm"] for j in indices])),
                "absorbance": float(
                    np.median([rows[j]["absorbance"] for j in indices])
                ),
                "observations": [rows[j] for j in indices],
            }
        )
    return result


def absorption(points, marks):
    """Bounded Beer-Lambert thickness, with smooth finite support."""
    amount = np.zeros(len(points), "f4")
    for mark in marks:
        r = float(mark["radius_mm"])
        if not 0 < r < 2.5 or not 0 < mark["absorbance"] < 12:
            raise ValueError("Invalid pigment measurement")
        d2 = np.sum((points - mark["xyz"]) ** 2, axis=1) / r**2
        dose = min(2.9, 0.80 * mark["absorbance"])
        amount = np.maximum(amount, dose * np.maximum(0, 1 - d2 / 2.1) ** 2)
    return amount


def detect(surface, registration, output):
    meta = json.loads((registration / "registration.json").read_text(encoding="utf8"))
    s = Surface.load(surface)
    rays = Rays(s.vertices, s.tri)
    n = normals(s.vertices, s.tri)
    obs = []
    for view in ("front", "front-left", "front-right", "left", "right"):
        if view in meta:
            obs.extend(candidates(s, registration, view, rays, n, meta))
    result = {"candidates": obs, "marks": consensus(obs)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(len(obs), "candidates", len(result["marks"]), "supported marks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("surface", "registration", "output"):
        parser.add_argument(key, type=Path)
    cv2.setNumThreads(3)
    detect(**vars(parser.parse_args()))

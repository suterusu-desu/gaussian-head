"""Project real multi-view depth moments onto a correspondingly posed limit cage.

A measurement is made on the original actor geometry, never on the corrected
oral or orbital surfaces. Only the signed residual travels to the new rig.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .projection import Rays, project, ramp, sample
from .surface import Refinement, Surface, normals, unit


def normal_residual(z, depth, toward, normal, W):
    """Convert an axial depth discrepancy to mm on the surface normal."""
    incidence = (normal * toward).sum(1)
    axial = -(toward @ W[2, :3])
    return (z - depth) * incidence / np.maximum(axial, 1e-6)


def _profile(alpha, hair, xy, points, normal, W, K, dot):
    """Signed subject contour residual in projected surface-normal direction.

    Only unoccluded silhouettes with no intervening hair can constrain skin.
    A distant background edge should never pull an interior fold outwards.
    """
    mask = (alpha > 0.5).astype("u1")
    field = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(
        1 - mask, cv2.DIST_L2, 5
    )
    gradient = np.dstack(
        [cv2.Sobel(field, cv2.CV_32F, 1, 0), cv2.Sobel(field, cv2.CV_32F, 0, 1)]
    )
    outward = -unit(sample(gradient, xy))
    trial, _, _ = project(points + normal, W, K)
    speed = ((trial - xy) * outward).sum(1)
    error = sample(field, xy) / np.maximum(speed, 0.01)
    free = 1 - sample(cv2.dilate(hair, np.ones((13, 13), "u1")), xy)
    usable = (
        ramp((0.44 - dot) / 0.26)
        * ramp((speed - 1) / 1.5)
        * ramp((3.5 - abs(error)) / 2)
        * ramp((free - 0.80) / 0.18)
    )
    return error, usable


def observe(file, vertices, normal, rays, exterior, *, color=True):
    with np.load(file, allow_pickle=False) as frame:
        W, K = frame["W"], frame["K"]
        xy, z, toward = project(vertices, W, K)
        cosine = (normal * toward).sum(1)
        alpha = frame["alpha"].astype("f4")
        h, w = alpha.shape
        visible = (
            exterior
            & (cosine > 0.005)
            & (z > 0)
            & ((xy > 2) & (xy < [w - 2, h - 2])).all(1)
        )
        ids = np.flatnonzero(visible)
        ids = ids[rays.exposed(vertices[ids], toward[ids])]
        xy = xy[ids]
        dot = cosine[ids]

        def pick(name):
            image = frame[name].astype("f4")
            if image.shape[:2] != alpha.shape:
                raise ValueError(f"Mismatched image extent for {name}")
            return sample(image, xy)

        d = pick("depth")
        spread = pick("sigma")
        hair = frame["hair"].astype("f4")
        skin = pick("skin")
        facing = (pick("normal") * normal[ids]).sum(1)
        distance = normal_residual(z[ids], d, toward[ids], normal[ids], W)
        # Do not let high-variance volume tails, shoulders, hair, the globe or
        # the opposite lip dominate the mean at an occluding boundary.
        coherence = (
            ramp((sample(alpha, xy) - 0.80) / 0.19)
            * ramp((skin - 0.56) / 0.38)
            * ramp((0.23 - sample(hair, xy)) / 0.20)
            * ramp((6.0 - abs(distance)) / 3.4)
        )
        view = coherence * dot**2 / (1 + (spread / 2.1) ** 2)
        weight = view * ramp((facing - 0.20) / 0.65) * ramp((dot - 0.12) / 0.35)
        edge, edge_w = _profile(alpha, hair, xy, vertices[ids], normal[ids], W, K, dot)
        result = {
            "index": ids.astype("i4"),
            "offset": distance,
            "weight": weight,
            "edge": edge,
            "edge_w": edge_w,
            "view": view,
            "spread": spread,
            "alignment": facing,
        }
        if color:
            for key in ("dc", "diffuse", "rgb", "brow", "lash", "lip", "lid"):
                result[key] = pick(key)
        if not all(np.isfinite(x).all() for x in result.values()):
            raise ValueError(f"Invalid samples from {file.name}")
        return result


def gather(cage, surface, source, out, limit=None):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source / "mesh.npz", allow_pickle=False) as data:
        posed = Refinement(cage).evaluate(data["vertices"]).astype("f4")
    if posed.shape != surface.vertices.shape:
        raise ValueError("Mismatched pose topology")
    tri = surface.tri
    normal = normals(posed, tri)
    rays = Rays(posed, tri)
    exterior = (surface.tile == 1001) & (surface.group("skin_exterior") > 0.1)
    np.savez(out / "pose.npz", vertices=posed, normals=normal)
    meta = {"pose": manifest["pose"], "sha256": manifest["sha256"], "views": []}
    for i, view in enumerate(manifest["views"][:limit]):
        name = f"{i:03}.npz"
        if view["file"] != name:
            raise ValueError("Nonsequential probe archive")
        result = observe(
            source / name,
            posed,
            normal,
            rays,
            exterior,
            color=manifest["pose"] == "neutral",
        )
        np.savez(out / name, **result)
        metrics = dict(
            view,
            depth_samples=int((result["weight"] > 0.05).sum()),
            profile_samples=int((result["edge_w"] > 0.05).sum()),
        )
        meta["views"].append(metrics)
        print(
            manifest["pose"],
            name,
            metrics["depth_samples"],
            metrics["profile_samples"],
            flush=True,
        )
    (out / "manifest.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8"
    )


def load_samples(directory, count, keys, limit=None):
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    views = meta["views"][:limit]
    if not views:
        raise ValueError("Empty probe set")
    result = {}
    for i, view in enumerate(views):
        name = f"{i:03}.npz"
        if view["file"] != name:
            raise ValueError("Unknown view")
        with np.load(directory / name, allow_pickle=False) as z:
            index = z["index"]
            if (
                index.dtype.kind not in "iu"
                or (index < 0).any()
                or (index >= count).any()
            ):
                raise ValueError("Invalid observation indices")
            for k in keys:
                a = z[k]
                if i == 0:
                    result[k] = np.zeros((count, len(views), *a.shape[1:]), "f4")
                result[k][index, i] = a
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("cage", "surface", "oracle", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("poses", nargs="+")
    p.add_argument("--views", type=int)
    args = p.parse_args()
    cv2.setNumThreads(4)
    cage = Surface.load(args.cage)
    surface = Surface.load(args.surface)
    for pose in args.poses:
        gather(cage, surface, args.oracle / pose, args.out / pose, args.views)

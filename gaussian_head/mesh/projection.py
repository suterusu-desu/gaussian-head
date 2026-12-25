"""Camera- and texture-space sampling in capture millimetres, pixel centres +0.5."""

import cv2
import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from ._support.raycast import cast
from .surface import split_quads, unit


def ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def sample(image, xy, mode=cv2.INTER_LINEAR):
    """Bilinear at centre coordinates, zero outside, including large point sets."""
    if not len(xy):
        return np.empty((0, *image.shape[2:]), dtype=image.dtype)
    xy = np.ascontiguousarray(xy, np.float32) - 0.5
    width = min(len(xy), 2048)
    padding = -len(xy) % width
    grid = np.pad(xy, ((0, padding), (0, 0))).reshape(-1, width, 2)
    data = cv2.remap(image, grid, None, mode, borderMode=cv2.BORDER_CONSTANT)
    return data.reshape((-1, *image.shape[2:]))[: len(xy)]


def project(points, W, K):
    """Actor to OpenCV. The third return value points toward the optical centre."""
    if (
        W.shape != (4, 4)
        or K.shape != (3, 3)
        or not (np.isfinite(W).all() and np.isfinite(K).all())
        or not np.allclose(W[3], [0, 0, 0, 1])
        or not np.allclose(W[:3, :3].T @ W[:3, :3], np.eye(3), atol=1e-4)
        or np.linalg.det(W[:3, :3]) < 0
        or not np.allclose(K[2], [0, 0, 1])
        or min(K[0, 0], K[1, 1]) <= 0
    ):
        raise ValueError("Expected a right-handed pinhole camera")
    camera = points @ W[:3, :3].T + W[:3, 3]
    z = camera[:, 2]
    xy = (camera @ K[:2, :].T) / np.maximum(z[:, None], 1e-6)
    return xy, z, -unit(camera) @ W[:3, :3]


class Rays:
    """Keep the native Embree geometry alive as long as the query scene."""

    def __init__(self, vertices, triangles):
        self.scene = EmbreeScene()
        self.mesh = TriangleMesh(
            self.scene,
            np.ascontiguousarray(vertices, "f4"),
            np.ascontiguousarray(triangles, "i4"),
        )

    def cast(self, points, vectors):
        return cast(self.scene, points, vectors)

    def exposed(self, xyz, direction, bias=0.045):
        hits, _, _ = self.cast(xyz + bias * direction, direction)
        return hits < 0


def tile_accelerator(surface, tile):
    """Make a single face-varying ray scene shared by all scanline batches."""
    use = surface.quad_udim_tiles == tile
    if not use.any():
        raise ValueError("No quads on tile")
    uv = split_quads(surface.quad_uvs[use]).reshape(-1, 2)
    tri = split_quads(surface.quads[use])
    rays = Rays(np.c_[uv, np.zeros(len(uv), "f4")], np.arange(len(uv)).reshape(-1, 3))
    return tri, rays


def texels(surface, tile, size, rows=64, *, start=0, stop=None, accelerator=None):
    """Yield native texel ownership without flattening UV seams into vertices."""
    if stop is None:
        stop = size
    if not 0 <= start < stop <= size <= 16384 or rows <= 0:
        raise ValueError("Invalid texture dimensions")
    tri, rays = (
        accelerator if accelerator is not None else tile_accelerator(surface, tile)
    )
    for row in range(start, stop, rows):
        y, x = np.mgrid[row : min(row + rows, stop), :size]
        p = np.column_stack(
            ((x.ravel() + 0.5) / size, 1 - (y.ravel() + 0.5) / size, np.ones(x.size))
        ).astype("f4")
        fi, bary, _ = rays.cast(p, np.broadcast_to([0, 0, -1], p.shape))
        hit = fi >= 0
        if hit.any():
            yield (y.ravel()[hit], x.ravel()[hit]), tri[fi[hit]], bary[hit], fi[hit]


def interpolate(values, indices, bary):
    return np.einsum("ij,ij...->i...", bary, values[indices])

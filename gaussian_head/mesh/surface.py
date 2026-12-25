"""CPU Catmull-Clark evaluation with face-varying, seam-safe Mari UVs."""

from dataclasses import dataclass

import numpy as np

from ._support.subdivision import QuadSubdivision


def split_quads(q):
    """Match the two consecutive triangle blocks of the source topology."""
    return np.concatenate((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))


def child_uvs(uv):
    edges = (uv + np.roll(uv, -1, axis=1)) * 0.5
    centers = np.broadcast_to(uv.mean(1, keepdims=True), uv.shape)
    return np.stack((uv, edges, centers, np.roll(edges, 1, axis=1)), axis=2).reshape(
        -1, 4, 2
    )


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# Topology, not actor coordinates. The GNM v4 HEAD fitter identifies two
# opposite scleral markers, the corneal apex and one limbal marker per eye.
# Catmull-Clark keeps the original vertex indices in each refinement.
EYE_MARKERS = {
    "left": (17094, 17067, 17303, 17179),
    "right": (17480, 17453, 17689, 17565),
}


def cornea_axis(markers):
    """Direction of the actual posed apex from the midpoint of the two poles."""
    if markers.shape != (4, 3) or not np.isfinite(markers).all():
        raise ValueError("Incomplete ocular markers")
    a, b, apex, rim = markers
    center = (a + b) * 0.5
    radius = np.linalg.norm(a - b) * 0.5
    axis = unit(apex - center)
    if (
        radius <= 0
        or np.linalg.norm(apex - center) < radius
        or not 0 < unit(rim - center) @ axis < 1 - 1e-6
    ):
        raise ValueError("Degenerate ocular markers")
    return axis


def dome_transmission(radial_mm, axial_mm, radius_mm):
    """Continuous transmissive film on the anterior dome, outside the limbus."""
    if not radius_mm > 0 or not np.isfinite(radius_mm):
        raise ValueError("Invalid iris radius")

    def smooth(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    return smooth((1.27 - radial_mm / radius_mm) / 0.22) * smooth(
        1.5 + axial_mm / radius_mm
    )


def wet_markers(vertices, tiles, shell_tile):
    if shell_tile not in (1003, 1005):
        raise ValueError("Expected a wet exterior eye tile")
    ids = np.asarray(EYE_MARKERS["left" if shell_tile == 1003 else "right"])
    if len(vertices) <= ids.max() or not np.all(tiles[ids] == shell_tile):
        raise ValueError("Optical markers do not match the GNM topology")
    return vertices[ids]


def normals(vertices, triangles):
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    result = np.zeros_like(vertices)
    for col in triangles.T:
        np.add.at(result, col, cross)
    return unit(result)


@dataclass
class Surface:
    vertices: np.ndarray
    quads: np.ndarray
    quad_uvs: np.ndarray
    quad_udim_tiles: np.ndarray
    part_names: np.ndarray
    part_ids: np.ndarray
    group_names: np.ndarray
    groups: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            surface = cls(**{name: data[name] for name in cls.__annotations__})
            surface.validate()
            if "quad_uvs_udim" in data and not np.allclose(
                data["quad_uvs_udim"], surface.uv, rtol=0, atol=1e-6
            ):
                raise ValueError(
                    "Official UDIM coordinates disagree with the tile assignments"
                )
            return surface

    def validate(self):
        q, v = self.quads, self.vertices
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not len(v)
            or not np.isfinite(v).all()
            or v.dtype.kind != "f"
        ):
            raise ValueError("Expected finite floating point actor coordinates in mm")
        if (
            q.ndim != 2
            or q.shape[1] != 4
            or q.dtype.kind not in "iu"
            or not len(q)
            or q.min() < 0
            or q.max() >= len(v)
            or (np.diff(np.sort(q, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("Invalid quad indices")
        tiles = self.quad_udim_tiles
        if (
            tiles.shape != (len(q),)
            or tiles.dtype.kind not in "iu"
            or tiles.min() < 1001
            or tiles.max() > 1007
            or self.quad_uvs.shape != (len(q), 4, 2)
            or not np.isfinite(self.quad_uvs).all()
            or self.quad_uvs.min() < 0
            or self.quad_uvs.max() >= 1
        ):
            raise ValueError("Invalid UV chart or UDIM address")
        if (
            self.part_ids.shape != (len(q),)
            or self.part_ids.dtype.kind not in "iu"
            or self.part_ids.min() < 0
            or self.part_ids.max() >= len(self.part_names)
            or self.groups.shape != (len(self.group_names), len(v))
            or not np.isfinite(self.groups).all()
            or self.groups.min() < 0
            or self.groups.max() > 1
            or len(set(self.group_names)) != len(self.group_names)
        ):
            raise ValueError("Invalid semantic mapping")

    @property
    def uv(self):
        uv = self.quad_uvs.copy()
        uv[:, :, 0] += self.quad_udim_tiles[:, None] - 1001
        return uv

    def group(self, name):
        return self.groups[list(self.group_names).index(name)]

    @property
    def tri(self):
        return split_quads(self.quads)

    @property
    def tile(self):
        result = np.zeros(len(self.vertices), np.int32)
        result[self.quads] = self.quad_udim_tiles[:, None]
        if (
            not (result > 0).all()
            or not (result[self.quads] == self.quad_udim_tiles[:, None]).all()
        ):
            raise ValueError("Expected separately indexed GNM tile domains")
        return result

    def save(self, path, **extras):
        np.savez(
            path,
            **vars(self),
            quad_uvs_udim=self.uv,
            triangles=self.tri,
            triangle_uvs=split_quads(self.quad_uvs),
            triangle_uvs_udim=split_quads(self.uv),
            triangle_udim_tiles=np.tile(self.quad_udim_tiles, 2),
            **extras,
        )


class Refinement:
    """Identical stencils for every pose, with original vertex indices first."""

    def __init__(self, surface, levels=2):
        if not 0 <= levels <= 3:
            raise ValueError("Invalid subdivision depth")
        surface.validate()
        self.source = surface
        self.steps = []
        q = surface.quads
        count = len(surface.vertices)
        for _ in range(levels):
            step = QuadSubdivision(q, count)
            self.steps.append(step)
            q = step.children
            count += len(step.edges) + len(step.q)
        self.quads = q.astype("i4")
        self.count = count

    def evaluate(self, x):
        if (
            x.ndim != 2
            or len(x) != len(self.source.vertices)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Control field does not correspond to the source cage")
        for step in self.steps:
            x = step.apply(x)
        return x

    def build(self):
        s = self.source
        uv = s.quad_uvs
        for _ in self.steps:
            uv = child_uvs(uv)
        factor = 4 ** len(self.steps)
        groups = np.empty((len(s.groups), self.count), "f4")
        for i in range(0, len(groups), 6):
            groups[i : i + 6] = self.evaluate(s.groups[i : i + 6].T).T
        return Surface(
            self.evaluate(s.vertices),
            self.quads,
            uv,
            np.repeat(s.quad_udim_tiles, factor),
            s.part_names,
            np.repeat(s.part_ids, factor),
            s.group_names,
            np.clip(groups, 0, 1),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cage")
    parser.add_argument("destination")
    args = parser.parse_args()
    result = Refinement(Surface.load(args.cage)).build()
    result.validate()
    print(
        len(result.vertices),
        len(result.quads),
        np.unique(result.tile, return_counts=True),
    )
    result.save(args.destination)

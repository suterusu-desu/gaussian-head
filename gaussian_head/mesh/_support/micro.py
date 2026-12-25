# SPDX-License-Identifier: MIT
"""Procedural skin microrelief in millimetres, with a slope variance budget.

Port of Humanoit ``scripts/skin/micro.mjs`` and the lookup in ``src/skin/micro.js``
(MIT, Avetis Zakharyan and Humanoit contributors). No scan or image is used. The
browser fades the field by pixel footprint. An offline bake has a fixed texel, so
the lookup is band-limited to that texel and reports the slope variance it lost.
"""

import cv2
import numpy as np

TILE_MM = 51.2
UNITS = 1024  # The recipe is stated in steps of 0.05 mm.


def _noise(rng, count):
    table = rng.random((count, count)) - 0.5

    def read(x, y):
        u, v = x * count / UNITS, y * count / UNITS
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        a, b = u - i, v - j
        a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
        i0, i1, j0, j1 = i % count, (i + 1) % count, j % count, (j + 1) % count
        low = (1 - a) * table[j0, i0] + a * table[j0, i1]
        high = (1 - a) * table[j1, i0] + a * table[j1, i1]
        return (1 - b) * low + b * high

    return read


def _furrows(rng, x, y, cells, width):
    """Broken furrows between irregular skin islands, domain-warped."""
    nx, ny = cells
    grid = 0.02 + 0.96 * rng.random((ny, nx, 2))
    strength = 0.22 + 0.78 * rng.random((ny, nx))
    sx, sy = UNITS / nx, UNITS / ny
    ox, oy, grain = (_noise(rng, k) for k in (17, 19, 126))
    u = x + 24 * ox(x, y) + 1.2 * grain(x, y)
    v = y + 15 * oy(x, y) + 1.5 * grain(y, x)
    cx, cy = np.floor(u / sx).astype(int), np.floor(v / sy).astype(int)
    first = np.full(x.shape, np.inf)
    second, weight = first.copy(), np.zeros(x.shape)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = cx + di, cy + dj
            p = grid[j % ny, i % nx]
            d = ((i + p[..., 0]) * sx - u) ** 2 + ((j + p[..., 1]) * sy - v) ** 2
            near = d < first
            second = np.where(near, first, np.minimum(second, d))
            weight = np.where(near, strength[j % ny, i % nx], weight)
            first = np.where(near, d, first)
    gap = (np.sqrt(second) - np.sqrt(first)) / width
    return np.exp(-gap * gap) * weight


def relief(size=UNITS, seed=912811):
    """One seamless tile. Returns height in millimetres and a cavity weight."""
    if size < 256 or size & (size - 1):
        raise ValueError("Expected a power-of-two tile of at least 256 texels")
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(*(np.arange(size) * (UNITS / size),) * 2)
    height, cavity = np.zeros((size, size)), np.zeros((size, size))
    for cells, width, depth in (((66, 98), 2.8, 0.165), ((141, 117), 1.65, 0.068)):
        cut = depth * _furrows(rng, x, y, cells, width)
        height -= cut
        cavity += 0.93 * cut
    field, coarse, fine, bands = (_noise(rng, k) for k in (46, 19, 208, 86))
    height += 0.19 * field(x, y) + 0.155 * bands(x, y) + 0.09 * fine(x, y)
    height += 0.027 * (rng.random(x.shape) - 0.5)
    # Offset depressions, an asymmetric raised lip and a soft surrounding basin.
    scale = size / UNITS
    for _ in range(12400):
        px, py = rng.random(2) * UNITS
        r = 1.08 + 2.09 * rng.random() ** 2
        r *= 1 + 0.58 * field(px, py) + 0.51 * coarse(px, py)
        stretch = 0.83 + 0.87 * rng.random()
        depth = (0.19 + 0.64 * rng.random()) * np.sqrt(r / 2)
        angle = 1.11 + 1.8 * coarse(px, py) + 0.76 * (rng.random() - 0.5)
        c, s = np.cos(angle), np.sin(angle)
        reach = np.arange(-int(np.ceil(2.65 * r * scale)), 0)
        reach = np.r_[reach, 0, -reach[::-1]]
        ix, iy = reach + round(px * scale), reach + round(py * scale)
        dx, dy = np.meshgrid(ix / scale - px, iy / scale - py)
        a, b = (dx * c + dy * s) / r, (dy * c - dx * s) * stretch / r
        d2 = a * a + b * b
        pit = np.exp(-1.75 * d2)
        rim = np.exp(-(((np.sqrt(d2) - 1.13) * 2.3) ** 2))
        at = np.ix_(iy % size, ix % size)
        height[at] += depth * (
            rim * (0.13 + 0.055 * b) - pit - 0.077 * np.exp(-0.41 * d2)
        )
        cavity[at] += depth * (1.79 * pit + 0.17 * np.exp(-0.36 * d2) - 0.12 * rim)
    return (height * (TILE_MM / UNITS)).astype("f4"), cavity.astype("f4")


def slope_energy(height, pitch):
    dy, dx = (np.roll(height, -1, k) - np.roll(height, 1, k) for k in (0, 1))
    return float((dx**2 + dy**2).mean() / (2 * pitch) ** 2)


class Micro:
    """Lookup anchored in rest-pose millimetres and band-limited to one texel."""

    def __init__(self, size=UNITS, seed=912811):
        height, cavity = relief(size, seed)
        self.size, self.pitch = size, TILE_MM / size
        self.mean = float(height.mean()), float(cavity.mean())
        self.height_mm = float(height.std())
        self.levels = []
        for width in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
            pair = [np.pad(a, 32, mode="wrap") for a in (height, cavity)]
            if width:
                pair = [cv2.GaussianBlur(a, (0, 0), width) for a in pair]
            energy = slope_energy(pair[0][32:-32, 32:-32], self.pitch)
            self.levels.append((width * self.pitch, *pair, energy))
        self.variance = self.levels[0][3]

    def __call__(self, points, normal, footprint=0.0):
        """Height (mm), centred cavity, and the slope variance lost to the texel.

        Three axis projections blend by the normal. Dividing by the root of the
        summed squared weights keeps the height variance even where they mix.
        """
        p, n = np.asarray(points, float), np.abs(np.asarray(normal, float))
        if p.ndim != 2 or p.shape[1:] != (3,) or p.shape != n.shape or footprint < 0:
            raise ValueError("Expected rest positions with normals")
        w = (n / np.maximum(n.max(1, keepdims=True), 1e-9)) ** 4
        w /= w.sum(1, keepdims=True)
        # A Gaussian just under half a texel is the finest an atlas can resolve.
        _, *images, energy = min(self.levels, key=lambda a: abs(a[0] - 0.4 * footprint))
        out = np.zeros((2, len(p)), "f4")
        axes = ((2, 1, 0.321), (0, 2, -0.084), (0, 1, 0.0))
        for k, (u, v, shift) in enumerate(axes):
            use = np.flatnonzero(w[:, k] > 1e-4)
            for start in range(0, len(use), 30000):
                i = use[start : start + 30000]
                q = np.mod((p[i][:, [u, v]] / TILE_MM + shift) * self.size, self.size)
                x, y = (q.astype("f4") + 32).T
                for row, image in enumerate(images):
                    value = cv2.remap(image, x, y, cv2.INTER_CUBIC).ravel()
                    out[row, i] += w[i, k] * (value - self.mean[row])
        out /= np.sqrt((w * w).sum(1))
        return out[0], out[1], max(0.0, self.variance - energy)

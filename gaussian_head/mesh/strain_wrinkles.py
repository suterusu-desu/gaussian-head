# SPDX-License-Identifier: MIT
"""Fine wrinkles driven by the compression of the skin between two poses.

This is our own strain-conditioned design. Skin that is shortened along one
direction folds across it. For each rest triangle the in-plane deformation
gradient J gives the right Cauchy-Green tensor C = J^T J, whose roots are the
principal stretches. Shortening beyond an onset becomes a symmetric tensor

    E = sum_i max(0, 1 - s_i - onset) d_i d_i^T

that is carried to vertices by an implicit diffusion with a physical radius.
Nothing downstream needs an eigenvector, so equal stretches cause no jumps.

The relief is a sum of plane waves over a fixed set of directions q_k, written
in rest space. Wave k is weighted by q_k^T E q_k, so ridges run across the
shortening. Rest coordinates make the pattern still under the skin and equal on
both sides of every UV seam. A sinusoid of wavelength L that takes up a
shortening e has amplitude L sqrt(e) / pi. We use a share of that, capped.

The strain is measured on the mesh that already holds the measured creases, so
length folded into those is not counted again. `carried` removes the amplitude
of resolved folds as energy as well. Lengths are millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu

from .surface import normals, split_quads, unit


@dataclass(frozen=True)
class WrinkleOptions:
    """Defaults suit fine facial skin. They are not measurements of a person."""

    onset: float = 0.04
    radius_mm: float = 1.5
    wavelength_mm: float = 1.3
    share: float = 0.30
    cap_mm: float = 0.035
    directions: int = 40
    sharpness: float = 7.0
    valley: float = 0.22
    drift_mm: float = 9.0
    broken: float = 0.5
    broken_mm: float = 5.0
    seed: int = 7


def rest_frames(rest, tri):
    """Orthonormal in-plane axes and the inverse rest edge matrix per triangle."""
    a, b, c = np.asarray(rest, float)[np.asarray(tri)].transpose(1, 0, 2)
    x = unit(b - a)
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1) / 2
    y = np.cross(unit(normal), x)
    p, q, r = np.linalg.norm(b - a, axis=1), ((c - a) * x).sum(1), ((c - a) * y).sum(1)
    good = area > 1e-12 * max(float(area.max(initial=0)), 1e-30)
    inverse = np.zeros((len(tri), 2, 2))
    inverse[good, 0, 0] = 1 / p[good]
    inverse[good, 0, 1] = -q[good] / (p * r)[good]
    inverse[good, 1, 1] = 1 / r[good]
    return np.stack((x, y), axis=1), inverse, np.where(good, area, 0.0)


def stretches(rest, posed, tri):
    """Principal stretches, their rest-space directions and rest areas.

    Returns s [n, 2] ascending, d [n, 2, 3] unit rows, area [n].
    """
    axes, inverse, area = rest_frames(rest, tri)
    a, b, c = np.asarray(posed, float)[np.asarray(tri)].transpose(1, 0, 2)
    j = np.stack((b - a, c - a), axis=2) @ inverse
    root, vector = np.linalg.eigh(np.swapaxes(j, 1, 2) @ j)
    direction = np.einsum("nki,nkj->nij", vector, axes)
    stretch = np.sqrt(np.maximum(root, 0))
    stretch[area == 0] = 1
    return stretch, direction, area


def shortening(rest, posed, tri, *, onset=0.04):
    """Symmetric compression tensor of every rest triangle, zero below onset."""
    stretch, direction, area = stretches(rest, posed, tri)
    amount = np.maximum(1 - stretch - onset, 0)
    tensor = np.einsum("ni,nij,nik->njk", amount, direction, direction)
    return tensor, area


class SkinDiffusion:
    """Implicit smoothing with a physical radius, positive and mass preserving."""

    def __init__(self, rest, tri, radius):
        rest, tri = np.asarray(rest, float), np.asarray(tri)
        count = len(rest)
        area = rest_frames(rest, tri)[2]
        self.mass = np.bincount(tri.ravel(), np.repeat(area / 3, 3), count)
        spread = coo_matrix(
            (np.repeat(area / 3, 3), (tri.ravel(), np.repeat(np.arange(len(tri)), 3))),
            shape=(count, len(tri)),
        ).tocsr()
        rows, columns, values = [], [], []
        for k in range(3):
            i, j, o = tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
            u, v = rest[i] - rest[o], rest[j] - rest[o]
            cot = (u * v).sum(1) / np.maximum(
                np.linalg.norm(np.cross(u, v), axis=1), 1e-12
            )
            rows += [i, j]
            columns += [j, i]
            values += [cot / 2, cot / 2]
        weight = csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(count, count),
        )
        # Nonnegative weights keep a maximum principle, so caps survive smoothing.
        weight.data = np.maximum(weight.data, 0)
        lap = diags(np.asarray(weight.sum(1)).ravel()) - weight
        mass = np.maximum(self.mass, 1e-12)
        self.spread = spread
        self.solve = splu((diags(mass) + radius**2 * lap).tocsc()).solve

    def __call__(self, triangle_values):
        flat = np.asarray(triangle_values, float).reshape(self.spread.shape[1], -1)
        return self.solve(self.spread @ flat).reshape(
            (len(self.mass),) + np.shape(triangle_values)[1:]
        )


def vertex_shortening(rest, posed, tri, diffusion, *, onset=0.04, mask=None):
    """Smoothed tangential compression tensor at every vertex.

    mask: optional per-vertex factor in [0, 1], for the skin that may wrinkle.
    """
    tensor, _ = shortening(rest, posed, tri, onset=onset)
    if not tensor.any():
        return np.zeros((len(rest), 3, 3))
    result = diffusion(tensor)
    normal = normals(np.asarray(rest, float), np.asarray(tri))
    plane = np.eye(3) - normal[:, :, None] * normal[:, None, :]
    result = plane @ result @ plane
    result = (result + np.swapaxes(result, 1, 2)) / 2
    return result if mask is None else result * np.asarray(mask)[:, None, None]


def amplitude(tensor, wavelength, *, carried=0.0, options=None):
    """Residual ridge amplitude in millimetres, never above the cap."""
    option = options or WrinkleOptions()
    largest = np.linalg.eigvalsh(tensor)[..., -1].clip(0)
    full = option.share * np.asarray(wavelength) * np.sqrt(largest) / np.pi
    left = np.sqrt(np.maximum(full**2 - np.asarray(carried, float) ** 2, 0))
    return option.cap_mm * np.tanh(left / option.cap_mm)


def _waves(option):
    """Fixed half-sphere directions, phases and slow phase drift."""
    rng = np.random.default_rng(option.seed)
    k = np.arange(option.directions) + 0.5
    height = k / option.directions
    turn = np.pi * (1 + 5**0.5) * k
    flat = np.sqrt(1 - height**2)
    q = np.c_[flat * np.cos(turn), flat * np.sin(turn), height]
    phase = rng.uniform(0, 2 * np.pi, option.directions)
    drift = rng.normal(size=(option.directions, 3, 3)) / option.drift_mm
    return q, phase, drift, rng.uniform(0, 2 * np.pi, (option.directions, 3))


def _breaks(x, option):
    """Slow factor in [1 - broken, 1] and its gradient, so that no fold runs on."""
    rng = np.random.default_rng(option.seed + 1)
    axes = rng.normal(size=(5, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    k = 2 * np.pi / (option.broken_mm * rng.uniform(0.8, 1.6, 5))
    angle = x @ (axes * k[:, None]).T + rng.uniform(0, 2 * np.pi, 5)
    wave = np.tanh(1.2 * np.sin(angle).sum(1) / np.sqrt(2.5))
    rate = 1.2 / np.sqrt(2.5) * (1 - wave**2)[:, None]
    grad = rate * (np.cos(angle) @ (axes * k[:, None]))
    return 1 - option.broken * (0.5 - 0.5 * wave), option.broken * 0.5 * grad


def relief(points, tensor, height, wavelength, *, options=None):
    """Ridge height, rest-space gradient and slope variance at skin points.

    points [n, 3] in rest space; tensor [n, 3, 3], height [n] in millimetres and
    wavelength (scalar or [n]) interpolated from the vertices. The local mean of
    the relief is zero, so ridges hold the volume their valleys give up. The
    variance is the mean over both tangent axes, before any pixel filtering.
    """
    option = options or WrinkleOptions()
    points, tensor = np.asarray(points, float), np.asarray(tensor, float)
    height = np.asarray(height, float)
    value, slope = np.zeros(len(points)), np.zeros_like(points)
    spread = np.zeros(len(points))
    live = np.flatnonzero(height > 0)
    if not len(live):
        return value, slope, spread
    x, wave = points[live], 2 * np.pi / np.broadcast_to(wavelength, len(points))[live]
    q, phase, drift, offset = _waves(option)
    along = np.einsum("ki,nij,kj->nk", q, tensor[live], q).clip(0)
    share = (along / np.maximum(along.max(1, keepdims=True), 1e-30)) ** option.sharpness
    # Weights sum to one, so waves in phase reach the cap and never pass it.
    share = share / np.maximum(share.sum(1, keepdims=True), 1e-30)
    total, power = np.zeros(len(x)), np.zeros(len(x))
    grad = np.zeros_like(x)
    for k in range(option.directions):
        weight = share[:, k]
        if not (weight > 1e-4).any():
            continue
        slow = x @ drift[k].T + offset[k]
        angle = wave * (x @ q[k]) + phase[k] + 1.2 * np.sin(slow).sum(1)
        turn = wave[:, None] * q[k] + 1.2 * np.cos(slow) @ drift[k]
        total += weight * np.cos(angle)
        grad -= (weight * np.sin(angle))[:, None] * turn
        power += weight**2 / 2
    # A second-order term narrows the valleys. Its mean is removed exactly.
    bend = option.valley
    keep, change = _breaks(x, option)
    size = height[live] / (1 + bend)
    shape = total - bend * (total**2 - power)
    value[live] = size * keep * shape
    slope[live] = (size * keep * (1 - 2 * bend * total))[:, None] * grad
    slope[live] += (size * shape)[:, None] * change
    spread[live] = power * (size * keep * wave) ** 2 / 2
    return value, slope, spread


def tangent_normal(slope, normal, tangent, sign):
    """OpenGL-style tangent-space normal of a rest-space height gradient.

    tangent: unit direction of increasing U. sign: handedness, so the bitangent
    sign * cross(normal, tangent) points along increasing V.
    """
    tangent = unit(tangent - (tangent * normal).sum(1)[:, None] * normal)
    bitangent = np.asarray(sign)[:, None] * np.cross(normal, tangent)
    x, y = -(slope * tangent).sum(1), -(slope * bitangent).sum(1)
    return unit(np.c_[x, y, np.ones(len(x))])


def hidden_variance(variance, wavelength, footprint):
    """Part of the slope variance that a pixel of this footprint cannot show.

    Add it to microfacet roughness as alpha^2 + 2 * variance.
    """
    k = 2 * np.pi / np.asarray(wavelength, float)
    seen = np.exp(-((k * np.asarray(footprint, float)) ** 2) / 24)
    return np.asarray(variance) * (1 - seen**2)


class WrinkleField:
    """Per-rest-surface factorization reused by every pose and frame."""

    def __init__(self, rest, tri, *, mask=None, wavelength=None, options=None):
        self.options = options or WrinkleOptions()
        self.rest, self.tri = np.asarray(rest, float), np.asarray(tri)
        self.mask = None if mask is None else np.asarray(mask, float)
        if self.mask is not None and self.mask.shape != (len(self.rest),):
            raise ValueError("Expected one mask value per vertex")
        if wavelength is None:
            wavelength = np.full(len(self.rest), self.options.wavelength_mm)
        self.wavelength = np.broadcast_to(wavelength, len(self.rest)).astype(float)
        if not (np.isfinite(self.wavelength) & (self.wavelength > 0)).all():
            raise ValueError("Expected positive finite wavelengths")
        self.diffusion = SkinDiffusion(self.rest, self.tri, self.options.radius_mm)

    def pose(self, posed, *, carried=0.0):
        """Compression tensor, ridge amplitude and the shader's strain attribute."""
        posed = np.asarray(posed, float)
        if posed.shape != self.rest.shape or not np.isfinite(posed).all():
            raise ValueError("Pose does not match the rest surface")
        tensor = vertex_shortening(
            self.rest,
            posed,
            self.tri,
            self.diffusion,
            onset=self.options.onset,
            mask=self.mask,
        )
        height = amplitude(
            tensor, self.wavelength, carried=carried, options=self.options
        )
        return {
            "tensor": tensor,
            "height_mm": height,
            "strain": height / self.options.cap_mm,
        }

    def sample(self, state, faces, weights):
        """Relief at points given by triangle indices and barycentric weights."""
        ids = self.tri[np.asarray(faces)]

        def mix(values):
            return np.einsum("nk,nk...->n...", weights, values[ids])

        return relief(
            mix(self.rest),
            mix(state["tensor"]),
            mix(state["height_mm"]),
            mix(self.wavelength),
            options=self.options,
        )

    def carried(self, posed, *, radius_mm=1.2, order=3):
        """Amplitude of the folds that the posed mesh itself already resolves.

        A fold is as narrow as a wrinkle. One high-pass still lets most of a 10 mm
        bulge through, and a bulge does not take up any length, so it is applied
        `order` times: 82% of a 2 mm wave passes and 5% of a 10 mm one.
        """
        smooth = SkinDiffusion(self.rest, self.tri, radius_mm)
        area = smooth.mass[:, None]

        def bumps(points):
            high = points
            for _ in range(order):
                high = high - smooth.solve(area * high)
            return (high * normals(points, self.tri)).sum(1)

        change = bumps(np.asarray(posed, float)) - bumps(self.rest)
        return np.sqrt(2 * smooth.solve(smooth.mass * change**2).clip(0))


def corner_tangents(surface):
    """Unit U directions and UV handedness for every triangle corner.

    Averaged over the triangles that share a vertex inside one UV island.
    """
    points, tri, uv = surface.vertices, surface.tri, split_quads(surface.quad_uvs)
    e, f = points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]]
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    along = (e * b[:, 1, None] - f * a[:, 1, None]) * np.sign(area)[:, None]
    key = np.c_[tri.ravel(), np.rint(uv.reshape(-1, 2) * 1e6).astype(np.int64)]
    key = np.c_[key, np.repeat(np.tile(surface.quad_udim_tiles, 2), 3)]
    _, slot = np.unique(key, axis=0, return_inverse=True)
    slot = slot.ravel()
    total = np.stack(
        [np.bincount(slot, np.repeat(along[:, k], 3)) for k in range(3)], axis=1
    )
    return unit(total)[slot].reshape(-1, 3, 3), np.where(area < 0, -1.0, 1.0)


def bake(field, state, surface, size, *, tile=1001, rows=64):
    """Strain map in the layout that the skin material reads.

    Returns [size, size, 3] unsigned 16-bit codes and the texel ownership mask.
    Red and green are 0.5 + 0.5 * n.xy of the fully wrinkled skin, along
    increasing U and V. Blue is 2 * slope variance below the texel size, which
    the material adds to alpha^2. The map holds full strength, so the vertex
    attribute `state["strain"]` alone sets how much of it shows.
    """
    from .projection import texels, tile_accelerator

    image = np.zeros((size, size, 3), np.uint16)
    image[:, :, :2] = 32768
    owned = np.zeros((size, size), bool)
    rest, wave = field.rest, field.wavelength
    normal = normals(rest, field.tri)
    tangent, sign = corner_tangents(surface)
    tri, uv = surface.tri, split_quads(surface.quad_uvs)
    rows_of = np.flatnonzero(np.tile(surface.quad_udim_tiles, 2) == tile)
    edge = np.cross(
        rest[tri[:, 1]] - rest[tri[:, 0]], rest[tri[:, 2]] - rest[tri[:, 0]]
    )
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    flat = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    scale = np.linalg.norm(edge, axis=1) / np.maximum(abs(flat), 1e-20)
    footprint = np.sqrt(scale) / size
    cap = np.where(state["strain"] > 1e-3, field.options.cap_mm, 0.0)
    accelerator = tile_accelerator(surface, tile)
    for (y, x), ids, weight, local in texels(
        surface, tile, size, rows, accelerator=accelerator
    ):
        owned[y, x] = True
        face = rows_of[local]

        def mix(values, ids=ids, weight=weight):
            return np.einsum("nk,nk...->n...", weight, values[ids])

        height = mix(cap)
        live = height > 0
        if not live.any():
            continue
        face, height, part = face[live], height[live], weight[live]
        length = mix(wave)[live]
        _, slope, variance = relief(
            mix(rest)[live],
            mix(state["tensor"])[live],
            height,
            length,
            options=field.options,
        )
        up = unit(mix(normal)[live])
        side = np.einsum("nk,nkj->nj", part, tangent[face])
        coded = tangent_normal(slope, up, side, sign[face])
        hidden = 2 * hidden_variance(variance, length, footprint[face])
        value = np.c_[0.5 + 0.5 * coded[:, :2], hidden]
        image[y[live], x[live]] = np.rint(value.clip(0, 1) * 65535)
    return image, owned

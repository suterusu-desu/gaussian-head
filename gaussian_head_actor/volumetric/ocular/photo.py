"""MIT. Sparse photometric witnesses in the original sensor of each admitted portrait."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse as sp

from .basis import ramp, visibility


def unit(a):
    return a / np.maximum(1.0e-8, np.linalg.norm(a, axis=-1, keepdims=True))


def project(x, W, K):
    v = (x @ W[:3, :3].T + W[:3, 3]) @ K.T
    return v[..., :2] / v[..., 2:]


def rays(xy, W, K):
    return unit(-np.c_[(xy - K[:2, 2]) / K.diagonal()[:2], np.ones(len(xy))] @ W[:3, :3])


def observed_region(v, W, K, chart, shape):
    import cv2 as cv

    height, width = shape[:2]
    chain = v[:, np.r_[np.arange(9), np.arange(17, 8, -1)]]
    points = project(chain, W, K)
    band = np.zeros((height, width), "f")
    for s, p in enumerate(points):
        c = v[s, 18:20].mean(0)
        pixels = K[0, 0] / (W[2, :3] @ c + W[2, 3])
        radius = np.sqrt(np.prod(chart[s, 2:4])) * pixels
        if (
            not np.isfinite(p).all()
            or not np.isfinite(radius)
            or not 2.0 < radius < 0.35 * max(height, width)
        ):
            raise ValueError("Unusable eye projection")
        lo = np.maximum(0, np.floor(p.min(0) - radius - 2.0)).astype(int)
        hi = np.minimum([width, height], np.ceil(p.max(0) + radius + 2.0)).astype(int)
        if np.min(hi - lo) < 1:
            continue
        region = np.ones((hi[1] - lo[1], hi[0] - lo[0]), "u1")
        cv.fillPoly(region, [np.rint(p - lo - 0.5).astype("i")], 0)
        dist = cv.distanceTransform(region, cv.DIST_L2, cv.DIST_MASK_PRECISE) / radius
        view = band[lo[1] : hi[1], lo[0] : hi[0]]
        np.maximum(view, ramp((0.92 - dist) / 0.50), out=view)
    y, x = np.nonzero(band > 0.005)
    if len(y) < 80:
        raise ValueError("Insufficient visible aperture")
    return np.column_stack([x, y]), band[y, x]


def classify(image, points, pixels):
    from gaussian_head_actor.raw.measure_contours import organ

    x, y = (pixels + 0.5).T
    rgb = image[pixels[:, 1], pixels[:, 0]].astype("f")
    r, g, b = rgb.T
    labels = []
    for s in (0, 1):
        edge = organ(image, points, s)[0]
        upper, lower = edge
        if not np.isfinite(edge).all():
            raise ValueError("Invisible or invalid aperture")
        width = upper[-1, 0] - upper[0, 0]
        gap = np.minimum(y - np.interp(x, *upper.T), np.interp(x, *lower.T) - y)
        corner = np.minimum(x - upper[0, 0], upper[-1, 0] - x)
        interior = (gap > max(1.0, 0.033 * width)) & (corner > 0.048 * width)
        dark = interior & (r < 99.0) & (g < 75.0) & (b < 86.0) & (r - g < 29.0) & (r - b < 47.0)
        pupil = points[(468, 473)[s]]
        pale = (
            interior
            & (g > 94.0)
            & (b > 81.0)
            & (r - g < 37.0)
            & (b - r < 13.0)
            & (np.hypot(x - pupil[0], y - pupil[1]) > 0.125 * width)
        )
        labels.append(np.column_stack([dark, pale]))
    return np.stack(labels)


@dataclass(frozen=True)
class Witness:
    index: int
    v: np.ndarray
    W: np.ndarray
    K: np.ndarray
    chart: np.ndarray
    xyz: np.ndarray
    color: np.ndarray
    geo: np.ndarray
    env: np.ndarray
    pixels: np.ndarray
    primary: np.ndarray
    light: np.ndarray
    source: np.ndarray
    transport: np.ndarray
    coverage: np.ndarray
    weight: np.ndarray
    labels: np.ndarray
    response: sp.csr_matrix

    def axis(self, s):
        v = self.v[s]
        c = v[18:20].mean(0)
        n = unit(v[20] - c)
        e = unit(np.cross(n, [0.0, 1.0, 0.0]))
        f = np.cross(e, n)
        rig = self.chart[s]
        P = c + rig[0] * e + rig[1] * f + rig[4] * n
        cam = -self.W[:3, :3].T @ self.W[:3, 3]
        return c, n, P, unit(cam - P), np.linalg.norm(cam - P), np.sqrt(np.prod(rig[2:4]))

    def screen(self, s):
        _, n, P, _, _, radius = self.axis(s)
        e = unit(np.cross(n, [0.0, 1.0, 0.0]))
        b = np.stack([e, np.cross(e, n)]) * self.chart[s, 2:4, None]
        center = project(P, self.W, self.K)
        dual = (project(P[None] + b, self.W, self.K) - project(P[None] - b, self.W, self.K)).T * 0.5
        return center, dual, self.K[0, 0] / (self.W[2, :3] @ P + self.W[2, 3]), radius

    def projected(self, s, selection):
        _, n, _, v, dist, radius = self.axis(s)
        q = rays(self.pixels[selection] + 0.5, self.W, self.K)
        ray = -q * (dist / np.maximum(1.0e-5, q @ v))[:, None]
        right = n - (n @ v) * v
        if np.linalg.norm(right) < 1.0e-6:
            right = np.cross(v, [0.0, 1.0, 0.0])
        right = unit(right)
        return (ray @ right) / radius, (ray @ np.cross(v, right)) / radius, float(n @ v)

    def angles(self, s, selection, geo):
        from gaussian_head_actor.volumetric.optics import coordinates

        q = rays(self.pixels[selection] + 0.5, self.W, self.K)
        sides = torch.full((len(q),), s, dtype=torch.long)
        uv, active, _ = coordinates(
            torch.as_tensor(q, dtype=torch.float32), sides, torch.as_tensor(geo, dtype=torch.float32)
        )
        return uv.numpy(), active.numpy().ravel()

    def flux(self, geo, env):
        from gaussian_head_actor.volumetric.optics import angular_radiance

        rows, sides = np.nonzero(self.transport > 0.0)
        q = rays(self.pixels[rows] + 0.5, self.W, self.K)
        value = angular_radiance(
            torch.as_tensor(q, dtype=torch.float32),
            torch.as_tensor(sides, dtype=torch.long),
            torch.as_tensor(geo, dtype=torch.float32),
            torch.as_tensor(env, dtype=torch.float32),
        )
        out = np.zeros_like(self.primary)
        np.add.at(out, rows, self.transport[rows, sides, None] * value.numpy())
        return out


def assemble(
    index,
    photo,
    points,
    v,
    W,
    K,
    chart,
    xyz,
    color,
    geo,
    env,
    pixels,
    primary,
    light,
    coverage,
    transport,
    strength,
    response,
    n_globe,
):
    if min(response.shape) < 1 or response.shape != (len(pixels), len(xyz)):
        raise ValueError("Inconsistent angular visibility matrix")
    if geo.shape != (2, 20) or env.ndim != 4 or env.shape[:2] != (2, 3) or env.shape[2] != env.shape[3]:
        raise ValueError("Expected paired incident fields")
    if any(
        not np.isfinite(a).all()
        for a in (v, W, K, chart, xyz, color, geo, env, primary, light, coverage, transport, response.data)
    ):
        raise ValueError("Nonfinite ocular witness")
    # Retain only rays on which the actor's local optical roles account for the full head.
    mass = np.asarray(response.sum(1)).ravel()
    globe = np.asarray(response[:, :n_globe].sum(1)).ravel()
    error = np.maximum(np.max(abs(response @ color + light - primary), axis=1), abs(globe - coverage))
    trust = ramp((0.048 - error) / 0.039) * ramp((mass - 0.93) / 0.06)
    weight = (strength * trust).astype("f")
    if (weight > 0.3).sum() < 64:
        raise ValueError("No trustworthy eye visibility")
    labels = classify(photo, points, pixels)
    x, y = pixels.T
    target = photo[y, x].astype("f") / 255.0
    sparse = response.tocsr(copy=True)
    sparse.data[sparse.data < 0.00072] = 0.0
    sparse.eliminate_zeros()
    return Witness(
        index,
        v,
        W,
        K,
        chart,
        xyz,
        color,
        geo,
        env,
        pixels,
        primary,
        light,
        target,
        transport,
        coverage,
        weight,
        labels,
        sparse,
    )


def check_row(sweep, index):
    if index < 0 or index >= len(sweep.training) or not sweep.training[index] or sweep.held[index]:
        raise ValueError("Unadmitted sweep row")


@torch.no_grad()
def render_sample(stage, ocular, layout, e, g, extrinsic, intrinsic, shape):
    """Render a native camera without loading any photographs or computing a fit."""
    from gaussian_head_actor.volumetric.optics import integrate

    net = stage.net
    stage.load(e, g, extrinsic)
    W, K = stage.W, net.A.x.new_tensor(intrinsic)
    field, _, _, V, _ = net.field(stage.e, stage.g, W, fade=False)
    if ocular is not None:
        field = ocular(field, V, W)
    v = V[net.lid_field.vertices].cpu().numpy()
    chart = net.reflection.stroma.chart.cpu().numpy()
    wn, kn = W.cpu().numpy().copy(), K.cpu().numpy()
    pixels, strength = observed_region(v, wn, kn, chart, shape)
    geo, env, weight = net.reflection.packet
    labels = field[0].new_zeros(len(field[0]), 2).index_copy(0, net.A.globe, weight)
    size = shape[1], shape[0]
    rendered, _, auxiliary, _ = integrate(
        field, W, K, net.A.bg, size, net.A.eps, net.A.globe, (geo, env, weight), extra=labels, witness=True
    )
    x, y = torch.as_tensor(pixels, device=W.device).T
    primary = rendered[y, x].cpu().numpy()
    aux = auxiliary[y, x].cpu().numpy()
    if aux.shape != (len(pixels), 6):
        raise ValueError("Missing incident transport witness")
    idx = torch.as_tensor(layout.ids, device=W.device)
    xyz, cov, o, color = (z[idx].cpu().numpy() for z in field)
    return dict(
        v=v, W=wn, K=kn, chart=chart, xyz=xyz, cov=cov, o=o, color=color,
        geo=geo.cpu().numpy(), env=env.cpu().numpy(), pixels=pixels, primary=primary,
        aux=aux, strength=strength,
    )


def observe(sweep, index, eps, n_globe, *, v, W, K, chart, xyz, cov, o, color,
            geo, env, pixels, primary, aux, strength):
    """Compute sparse visibility and match the rendered rays to a training photograph on CPU."""
    check_row(sweep, index)
    if not np.array_equal(W, sweep.W[index].astype(W.dtype)) or not np.array_equal(
        K, sweep.K[index].astype(K.dtype)
    ):
        raise ValueError("Mismatched native cameras")
    photo = sweep.rgb[index]
    n, m = len(pixels), len(xyz)
    if (
        pixels.shape != (n, 2) or pixels.dtype.kind not in "iu"
        or (pixels < 0).any() or (pixels >= (photo.shape[1], photo.shape[0])).any()
        or primary.shape != (n, 3) or aux.shape != (n, 6) or strength.shape != (n,)
        or xyz.shape != (m, 3) or cov.shape != (m, 3, 3) or o.shape != (m,) or color.shape != (m, 3)
        or not all(np.isfinite(a).all() for a in (cov, o, strength))
    ):
        raise ValueError("Invalid rendered eye sample")
    M = visibility(xyz, cov, o, W, K, eps, pixels)
    return assemble(
        index,
        photo,
        sweep.points[index],
        v,
        W,
        K,
        chart,
        xyz,
        color,
        geo,
        env,
        pixels,
        primary,
        aux[:, :3],
        aux[:, 3],
        aux[:, 4:],
        strength,
        M,
        n_globe,
    )


def capture(stage, ocular, layout, sweep, index):
    """Single-process reference for the same angular measurements."""
    check_row(sweep, index)
    sample = render_sample(
        stage, ocular, layout, sweep.e, sweep.g, sweep.W[index], sweep.K[index], sweep.rgb.shape[1:]
    )
    return observe(sweep, index, float(stage.net.A.eps), len(stage.net.A.globe), **sample)

"""Optical visibility and sparse exposure Jacobians on the posed Gaussian field."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse


def smooth(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def tone(c):
    return c @ np.array([.25, .55, .20], "f")


def _prefix(p, value):
    """Exclusive segmented scan in increasing depth on each pixel ray."""
    if not len(p):
        return np.array([], float)
    start = np.r_[0, 1 + np.flatnonzero(p[1:] != p[:-1]), len(p)]
    s = np.r_[0., value.cumsum(dtype=float)]
    return s[:-1] - np.repeat(s[start[:-1]], np.diff(start))


def cpu(tensor):
    return tensor.detach().cpu().numpy()


@dataclass
class Rays:
    size: tuple[int, int]
    pixel: np.ndarray
    index: np.ndarray
    foot: np.ndarray

    def compose(self, opacity, rgb, bg):
        """Exact front-to-back alpha. Preserve transmittance in opacity derivatives."""
        alpha = (opacity[self.index] * self.foot).astype(float).clip(0., .999)
        alpha[alpha <= 1. / 255] = 0.
        transmission = np.exp(_prefix(self.pixel, np.log1p(-alpha)))
        keep = ((1. - alpha) * transmission > 1.e-4) & (alpha > 0.)
        p, k = self.pixel[keep], self.index[keep]
        a, w = alpha[keep], (alpha * transmission)[keep]
        n = np.prod(self.size)
        acc = np.bincount(p, weights=w, minlength=n)
        img = np.stack([np.bincount(p, weights=w * u, minlength=n) for u in rgb[k].T], 1)
        img += (1. - acc[:, None]) * bg
        return Composite(self.size, p, k, a, w, acc, img, rgb)


@dataclass
class Composite:
    size: tuple[int, int]
    pixel: np.ndarray
    index: np.ndarray
    alpha: np.ndarray
    weight: np.ndarray
    coverage: np.ndarray
    image: np.ndarray
    rgb: np.ndarray

    def visible(self, selected):
        return np.bincount(self.pixel, weights=self.weight * selected[self.index], minlength=len(self.coverage))

    def gather(self, selected, source, quality):
        """Accumulate the actual optical support of each observed Gaussian across pixels."""
        p, k, w = self.pixel, self.index, self.weight

        def reduce(v):
            return np.bincount(k, weights=w * v[p], minlength=len(self.rgb))[selected]

        weight = reduce(quality)
        value = np.stack([reduce(c * quality) for c in source.T], 1) / weight[:, None].clip(1e-6)
        return weight.astype("f"), value.astype("f")

    def design(self, slot, gain, count, *, pigment=False):
        """Derivative wrt relative opacity, brightness and coverage for each active carrier."""
        p, k, a, w = self.pixel, self.index, self.alpha, self.weight
        labels = slot[k]
        emission = w * gain[k]
        if pigment:
            mask = (labels >= 0) & (w > .001)
            return sparse.csr_matrix((emission[mask].astype("f"), (p[mask], labels[mask])),
                                     shape=(len(self.coverage), count))
        contribution = w * tone(self.rgb[k])
        tail = tone(self.image)[p] - _prefix(p, contribution) - contribution
        da = a / (1. - a)
        grad = contribution - da * tail
        cover = (1. - self.coverage[p]) * da
        mask = (labels >= 0) & ((abs(grad) > .001) | (emission > .001) | (cover > .002))

        def matrix(u):
            return sparse.csr_matrix((u[mask].astype("f"), (p[mask], labels[mask])),
                                     shape=(len(self.coverage), count))

        return sparse.hstack([matrix(grad), matrix(emission)], format="csr"), matrix(cover)


@torch.no_grad()
def project_rays(x, cov, opacity, W, K, box, eps):
    """Project full anisotropic support into a mouth ROI and sort contributors by camera depth.

    Every occluder and offscreen centre whose projected footprint intersects the ROI contributes.
    Inputs remain on the model device until the broad-phase visibility test is complete.
    """
    left, top, h, w = box
    if min(h, w) <= 0:
        raise ValueError("Empty projected oral calibration region")
    view = x @ W[:3, :3].T + W[:3, 3]
    depth = view[:, 2].clamp_min(.01)
    uv = (view @ K.T)[:, :2] / depth[:, None]
    jac = ((K[:2] - uv[:, :, None] * K[2:3]) / depth[:, None, None]) @ W[:3, :3]
    screen = jac @ cov @ jac.transpose(1, 2) + eps * torch.eye(2, dtype=x.dtype, device=x.device)
    radius = (3.4 * screen.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt()).ceil()
    lower = torch.maximum((uv - radius).floor(), uv.new_tensor([left, top]))
    upper = torch.minimum((uv + radius).ceil(), uv.new_tensor([left + w, top + h]))
    valid = ((upper > lower).all(1) & (opacity > 1. / 255) & (view[:, 2] > .01))
    ids = torch.where(valid)[0]
    ids = ids[torch.argsort(depth[ids], stable=True)]
    u, C = cpu(uv[ids]), cpu(screen[ids])
    inv = C[:, ::-1, ::-1].copy()
    inv[:, 0, 1] *= -1.
    inv[:, 1, 0] *= -1.
    inv /= (C[:, 0, 0] * C[:, 1, 1] - C[:, 0, 1] * C[:, 1, 0]).clip(1.e-7)[:, None, None]
    x0, y0 = cpu(lower[ids]).astype("i").T
    width, height = cpu(upper[ids] - lower[ids]).astype("i").T
    op, index = cpu(opacity[ids]), cpu(ids).astype("i")
    counts = width * height
    ends = counts.cumsum()
    pixels, splats, foot = [], [], []
    start = 0
    while start < len(index):
        prev = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, prev + 500000, side="right")))
        count = counts[start:stop]
        k = np.repeat(np.arange(start, stop, dtype="i"), count)
        off = np.arange(len(k), dtype="i") - np.repeat(count.cumsum(dtype="i") - count, count)
        xx, yy = x0[k] + off % width[k], y0[k] + off // width[k]
        dx, dy = xx.astype("f") + .5 - u[k, 0], yy.astype("f") + .5 - u[k, 1]
        exponent = inv[k, 0, 0] * dx**2 + inv[k, 1, 1] * dy**2 + 2. * inv[k, 0, 1] * dx * dy
        g = np.exp(-.5 * exponent)
        keep = op[k] * g > .0015
        pixels.append(((yy - top) * w + xx - left)[keep])
        splats.append(index[k[keep]])
        foot.append(g[keep])
        start = stop
    if not pixels:
        raise ValueError("No Gaussian support in the projected mouth")
    p = np.concatenate(pixels)
    order = np.argsort(p, kind="stable")
    return Rays((h, w), p[order], np.concatenate(splats)[order], np.concatenate(foot)[order])

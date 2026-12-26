"""Recover occlusion-weighted optical support, dental reflectance and wet tongue colour."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from .oral_rays import smooth


def incisal_edges(target, upper):
    """Estimate fractional enamel on coherent pale-to-dark incisal transitions."""
    fg = .5 * (np.roll(target, 3, axis=0) + np.roll(target, 4, axis=0))
    bg = .5 * (np.roll(target, -3, axis=0) + np.roll(target, -4, axis=0))
    hi, lo = fg[..., 1], bg[..., 1]
    contrast = hi - lo
    mid = .5 * (hi + lo)
    p, q = target[..., 1], np.roll(target[..., 1], -1, axis=0)
    valid = ((hi > 81 / 255) & (lo < 56 / 255) & (bg[..., 0] < 95 / 255) & (contrast > 63 / 255)
             & (fg[..., 0] - hi < 42 / 255) & (fg[..., 0] - fg[..., 2] < 60 / 255) & (fg[..., 2] > 56 / 255)
             & (p >= mid) & (q < mid) & (p - q > .12 * contrast))
    valid &= uniform_filter(upper.astype(float), size=(9, 3), mode="constant") > .07
    valid[:5] = False
    valid[-5:] = False
    valid &= uniform_filter(valid.astype(float), 5, mode="constant") > .10
    y, x = np.where(valid)
    if not len(y):
        return np.zeros_like(p), np.zeros_like(p)
    rows = y[:, None] + np.arange(-3, 5)
    u = x[:, None]
    angle = contrast[y, x, None]
    alpha = ((p[rows, u] - lo[y, x, None]) / angle).clip(0., 1.)
    weight = np.clip((angle - 55 / 255) / (65 / 255), 0., 1.)
    support = np.zeros_like(p)
    quality = np.zeros_like(p)
    np.add.at(support, (rows, u), alpha * weight)
    np.add.at(quality, (rows, u), weight)
    return support / quality.clip(1.e-6), quality.clip(0., 1.)


def absorption_rows(plate, sample):
    """Observe arch density on supported colour transitions and clean crown interiors."""
    a = sample.image
    target = sample.target.reshape(*a.size, 3)
    visible = a.visible(plate.tags == 9).reshape(a.size)
    alpha, quality = incisal_edges(target, visible)
    r, g, b = target.transpose(2, 0, 1)
    centre = (visible > .84) & (g > .43) & ((r - g) < .12) & (b > .31) & (quality < .01)
    alpha[centre] = 1.
    quality[centre] = .52 * .65
    valid = (quality > .025).ravel()
    pixels = np.flatnonzero(valid)
    active = valid[a.pixel] & (plate.tags[a.index] == 9)
    k = plate.slot[a.index[active]]
    p = np.searchsorted(pixels, a.pixel[active])
    foot = a.alpha[active] / plate.op[k].clip(1e-5)
    t = alpha.ravel()[valid]
    goal = np.where(centre.ravel()[valid], 3.8, -np.log((1. - t).clip(.012)))
    weight = quality.ravel()[valid] / (1. + 1.85 * goal)
    return p, k, foot.astype("f"), t, goal, weight


def absorption(plate, observations):
    """Two relinearizations in optical depth. Do not erode fully opaque crown interiors."""
    offsets = np.r_[0, np.cumsum([len(v[3]) for v in observations])]
    if not offsets[-1]:
        raise ValueError("No observed upper incisal or crown evidence")
    p = np.concatenate([v[0] + start for v, start in zip(observations, offsets)])
    k, foot, t, goal, weight = [np.concatenate([v[i] for v in observations]) for i in range(1, 6)]
    idx = np.flatnonzero((plate.labels == 9) & (plate.point[:, 2] < -48))
    initial = plate.op[idx].astype(float)
    op = plate.op.copy()
    reg = .11 / (.25 + initial)
    for _ in range(2):
        alpha = (op[k] * foot).clip(0., .999)
        density = -np.log1p(-alpha)
        coef = density / alpha.clip(1e-6) * foot
        mat = sparse.csr_matrix((coef, (p, k)), shape=(len(t), len(op)), dtype="f")[:, idx]
        mat_t = mat.T.tocsr()
        bias = np.bincount(p, weights=density, minlength=len(t)) - mat @ op[idx]
        scale = np.sqrt(mat.power(2).T @ weight + reg).clip(.25)

        def loss(z, scale=scale, mat=mat, mat_t=mat_t, bias=bias):
            val = z / scale
            residual = mat @ val.astype("f") + bias - goal
            guard = np.where(residual > 0., np.where(t > .98, 0., np.where(t > .8, .35, 1.)), 1.)
            radius = .46 + .21 * goal
            norm = np.hypot(residual, radius)
            w = weight * guard * radius
            value = w @ (norm - radius) + .5 * reg @ ((val - initial)**2)
            derivative = mat_t @ (w * residual / norm).astype("f") + reg * (val - initial)
            return value, derivative / scale

        bounds = np.column_stack([.014 * initial * scale, np.minimum(.9998, initial * 1.85 + .002) * scale])
        fit = minimize(loss, op[idx] * scale, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": 26, "ftol": 1e-6, "maxcor": 7})
        op[idx] = fit.x / scale
    return (plate.op - op) / plate.op.clip(1e-5)


def _neighbors(points, supported, count):
    ids = np.flatnonzero(supported)
    if len(ids) < 2:
        raise ValueError("No usable anterior oral appearance in the training takes")
    distance, order = cKDTree(points[ids]).query(points, k=min(len(ids), count))
    return distance, ids[order]


def _top(weight, indices, count):
    order = (-weight).argsort(1)[:, :count]
    local = np.take_along_axis(weight, order, axis=1)
    near = np.take_along_axis(indices, order, axis=1)
    return local / local.sum(1, keepdims=True).clip(1e-9), near


def _arch(idx, xyz, samples, side):
    weights, gain, raw, current = (np.stack(x) for x in zip(*samples))
    avg = np.sqrt(weights.clip(0., 2.))
    mass = avg.sum(0)
    avg /= mass[None].clip(1e-5)
    distance, k = _neighbors(xyz * [1.4, .78, .72], weights.sum(0) > .16, 30)
    support = np.exp(-.5 * (distance / .9)**2) * mass[k].clip(.05, 14.)**.6
    total = support.sum(1)
    a = support / total[:, None].clip(1e-5)
    blend, near = _top(a, k, 8)
    local_gain = (gain[:, near] * blend[None]).sum(2)
    intrinsic = (raw / gain[:, :, None] * avg[:, :, None]).sum(0)
    latent = (raw / local_gain[:, :, None].clip(.34) * avg[:, :, None]).sum(0)
    target = ((.67 * latent + .33 * intrinsic)[k] * a[:, :, None]).sum(1)
    learned = (current / gain[:, :, None]).mean(0)
    x = xyz[:, 0] - 5
    y = xyz[:, 1]
    z = xyz[:, 2] + (89.5 if side else 92.) - .03 * x**2
    observed = smooth(total / .65) * smooth((2.3 - distance[:, 0]) / 1.6)
    margin = smooth((23.5 - abs(x)) / 5) * smooth((7 - abs(z)) / 3)
    region = smooth((80. - y) / 5.) if side else smooth((y - 63.) / 4.6)
    authority = observed * margin * region
    authority *= np.maximum(.23 * smooth(mass / 4.), smooth((learned[:, 1] - .14) / .28))
    valid = authority > .008
    if not valid.any():
        raise ValueError(f"No trusted {'lower' if side else 'upper'} enamel samples")
    return idx[valid], idx[near[valid]], blend[valid], target[valid], authority[valid]


def _tongue(ids, xyz, samples):
    weights, raw = (np.stack(x) for x in zip(*samples))
    weight = np.sqrt(weights.clip(0., 4.))
    mass = weight.sum(0)
    distance, ix = _neighbors(xyz, mass > .18, 28)
    support = np.exp(-.5 * (distance / 1.35)**2) * mass[ix].clip(0., 16.)**.66
    total = support.sum(1)
    a = support / total[:, None].clip(1.e-5)
    observed = (weight[:, :, None] * raw).sum(0) / mass[:, None].clip(1.e-5)
    target = (observed[ix] * a[:, :, None]).sum(1)
    blend, near = _top(a, ix, 10)
    confidence = smooth(total / .55) * smooth((3.8 - distance[:, 0]) / 2.5)
    valid = confidence > .01
    if not valid.any():
        raise ValueError("No trusted tongue samples")
    return {"blade": ids[valid].astype("i"), "origin": xyz[valid].astype("f"),
            "linked": ids[near[valid]].astype("i"), "budget": blend[valid].astype("f"),
            "wet": target[valid].astype("f"), "confidence": confidence[valid].astype("f")}


class Pigment:
    """Collect per-splat evidence visible in the corresponding training photograph."""

    def __init__(self, plate):
        self.plate = plate
        self.idx = []
        x, y, z = plate.point.T
        for j in (0, 1):
            arc = z + (89. if j else 92.) - (.032 if j else .03) * (x - 5.)**2
            keep = (plate.labels == 9 + j) & (abs(x - 5.) < 23.) & (abs(arc) < 8.)
            keep &= (y > 65.) & (y < 82.) if j else (y > 60.) & (y < 79.)
            self.idx.append(np.flatnonzero(keep))
        self.blade = np.flatnonzero((plate.tags == 11) & (plate.rest[:, 2] < -56.))
        self.teeth = [[], []]
        self.tongue = []

    def add(self, sample, wet):
        plate = self.plate
        a, src = sample.image, sample.target
        r, g, _ = src.T
        pale = smooth((g - .28) / .22) * smooth((.28 - r + g) / .17) * smooth((1. - g) / .065)
        for side in (0, 1):
            ids = plate.ix[self.idx[side]]
            reach = a.visible(plate.tags == 9 + side)
            weight, raw = a.gather(ids, src, smooth((reach - .68) / .285) * pale)
            self.teeth[side].append((weight, sample.gain[ids], raw, a.rgb[ids]))
        if wet:
            reach = a.visible(plate.tags == 11)
            quality = (smooth((reach - .55) / .39) * smooth((r - .18) / .21)
                       * smooth((r - g - .05) / .11) * smooth((.72 - g) / .23))
            self.tongue.append(a.gather(self.blade, src, quality))

    def arrays(self):
        arches = [_arch(u, self.plate.point[u], self.teeth[j], j) for j, u in enumerate(self.idx)]
        idx, target, authority = [np.concatenate([entry[k] for entry in arches]) for k in (0, 3, 4)]
        width = min(a[1].shape[1] for a in arches)
        neighborhood = np.vstack([a[1][:, :width] for a in arches])
        blend = np.vstack([a[2][:, :width] for a in arches])
        blend /= blend.sum(1, keepdims=True).clip(1.e-8)
        active, inv = np.unique(neighborhood.ravel(), return_inverse=True)
        return {"enamel": idx.astype("i"), "light": active.astype("i"),
                "near": inv.reshape(neighborhood.shape).astype("i"), "weight": blend.astype("f"),
                "tone": target.astype("f"), "authority": authority.astype("f"),
                **_tongue(self.blade, self.plate.rest[self.blade], self.tongue)}

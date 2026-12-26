"""Bounded lateral jaw and mouth commands, including coupled and compressed trajectories."""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize

from .lower import gram
from .lower_contact import body


def _box(h, b, lo, hi, start=None):
    scale = 1 / np.sqrt(np.diag(h))
    q = h * scale[:, None] * scale[None]
    target = b * scale

    def objective(x):
        a = q @ x
        return (.5 * a - target) @ x, a - target

    x0 = np.zeros(len(b)) if start is None else start / scale
    res = minimize(objective, x0, method="L-BFGS-B", bounds=list(zip(lo / scale, hi / scale)),
                   jac=True, options={"maxiter": 100, "gtol": 1e-7, "ftol": 2e-9})
    if not np.isfinite(res.x).all():
        raise FloatingPointError("Invalid lateral mouth projection")
    return res.x * scale


def _limits(cmd, face=3.49, tongue=13.97):
    limit = np.r_[np.full(150, face), np.full(32, tongue)]
    return np.minimum(0., -limit - cmd[:, 200:382].min(0)), np.maximum(0., limit - cmd[:, 200:382].max(0))


def _edges(f):
    pairs = np.column_stack([f.ravel(), np.roll(f, 1, axis=1).ravel()])
    return np.unique(np.sort(pairs, axis=1), axis=0).T


def _strain(b, i, j, distance):
    if not len(i):
        raise ValueError("No lower face edges in GNM support")
    s = (b[:, i] - b[:, j]) / distance[None, :, None]
    return gram(s)


def _prior(net, cap, b):
    """Capture covariance, stage-two and response sensitivity, and relative surface strain."""
    r = net.A.r
    _x, y, z = r.V_rest_np.T
    training = cap.e[~cap.sequence.check, 200:382]
    covariance = np.linalg.inv(np.cov(training.T) + .23 * np.eye(182))
    layers = net.A.legacy.mlps
    mouth, tongue = (layers[k].lin.weight.detach().numpy() for k in (3, 4))
    old = np.zeros((len(mouth) + len(tongue), 182))
    old[:len(mouth), :150] = mouth / 3.5
    old[len(mouth):, 150:] = tongue / 3.5
    mats = [old]
    for k in (3, 2):
        direct = np.eye(182) / net.norm[200:382].numpy()
        direct = np.pad(direct, ((0, 0), (200, 1)))[:, net.control_slices[k]]
        pts = b[:, net.control_pts[k].numpy()].reshape(182, -1) / (6. if k == 3 else 3.8)
        mats.append(net.parts[k].mapper.direct.weight.detach().numpy() @ np.hstack([direct, pts]).T)
    act = np.vstack(mats)
    mask = r.G["skin_exterior"] | r.G["upper_lip"] | r.G["lower_lip"]
    mask &= (y > 25.) & (y < 116.) & (z < -36.)
    i, j = _edges(r.F_np)
    i, j = i[mask[i] & mask[j]], j[mask[i] & mask[j]]
    length = np.linalg.norm(r.V_rest_np[i] - r.V_rest_np[j], axis=1).clip(.5)
    return covariance, act.T @ act, _strain(b, i, j, length)


class _Lateral:
    def __init__(self, net, c, cap, crown):
        self.net, self.c, self.crown = net, c, crown
        r = net.A.r
        self.r, self.g = r, r.G
        self.b = b = r.B_exp[200:382].reshape(182, -1, 3).numpy()
        self.cov, self.act, self.strain = _prior(net, cap, b)
        self.x, self.y, self.z = x, y, z = r.V_rest_np.T
        self.lip = r.G["lower_lip"] | r.G["upper_lip"]
        self.skin = skin = r.G["skin_exterior"]
        self.rims = (r.sticky_up.reshape(5, 19).numpy(), r.sticky_lo.reshape(5, 19).flip(1).numpy())
        self.rim = np.concatenate([t.ravel() for t in self.rims])
        self.arch = gram(b[:, self.g["lower_teeth_and_gums"]], 15.)
        self.lingual = gram(b[:, self.g["tongue"]], 1.5)
        self.chin = gram(b[:, skin & (y > 91) & (abs(x - 5) < 22) & (z < -61)])
        self.q = .028 * np.eye(182) + self.arch + self.lingual
        for name, w in (("upper_lip", .6), ("lower_lip", .6), ("skin_exterior", 2.2), ("mouth_sock", .45)):
            self.q += gram(b[:, self.g[name]], w)
        self.q += gram(b[:, skin & (y < 39)], 1.8)
        self.q += gram(b[:, skin & (y > 35) & (y < 114) & (z < -35)], .65)
        self.q += gram(b[:, self.rim], .43)
        samples = [(0., 0., 0.), (.5, 0., 0.), (.79, 1., 0.), (1., 0., 0.), (1., .65, 0.),
                   (1., 1., 0.), (1., -1., 1.), (.9, .4, 0.), (.83, .78, 0.), (0., .94, 0.), (.85, -.72, .45)]
        self.poses = np.stack([c(jaw=j, smile=s, pucker=p)[0] for j, s, p in samples])

    def physical(self, k):
        jaw = k in (25, 26)
        sign = 1 if k in (25, 53) else -1
        axis = self.c.xr[k, 200:382].astype(float)
        q = self.q.copy() if jaw else self.q + .8 * self.arch + self.chin
        b = q @ axis if jaw else .77 * (self.q - self.arch - self.lingual - .13 * self.chin) @ axis

        def follow(ids, goal, weight):
            if ids.dtype == bool and not ids.any():
                return
            u = self.b[:, ids].mean(1).astype(float)
            q[:] += (u * weight) @ u.T
            b[:] += (u * weight) @ np.asarray(goal)

        for i, ids in enumerate(self.rims):
            core = ids[:, 7:12].ravel()
            if jaw:
                follow(core, [sign * (2., 7.25)[i], 0., -.33], [1.6, 2., .31])
            else:
                follow(core, [sign * (9.7, 9.5)[i] * .58, -.85, .35], [6., 4., .45])
                for corner in (0, -1):
                    end = ids[:, corner]
                    follow(end, .78 * (axis @ self.b[:, end].mean(1)), [2., .54, .45])
        if not jaw:
            x, y, z = self.x, self.y, self.z
            follow(self.skin & (y > 99) & (abs(x - 5) < 17) & (z < -61), [sign * 1.4, 0., 0.], [.44, .61, .92])
            follow(self.g["lower_teeth_and_gums"] & (abs(x - 5) < 9) & (z < -79), [0., 0., 0.], [7., 4., 6.])
        return q, b

    def fit(self, k, regularizer, cycles, pair=None):
        q, b = self.physical(k if pair is None else 25)
        if pair is None:
            q += np.diag([.032] * 150 + [.27] * 32) + regularizer
            lo, hi = _limits(self.poses)
            u = np.tile([.58, 1.], len(self.poses))
            pressure = 3.1
        else:
            q += np.diag([.04] * 150 + [.14] * 32) + .58 * self.arch
            b = q @ (pair[0] + pair[1] * (.74 if k in (0, 3) else .84))
            q += .35 * regularizer
            lo, hi = _limits(self.poses, 3.45)
            u = np.tile([.66, 1.], len(self.poses))
            pressure = 2.1
        initial = np.repeat(self.poses, 2, axis=0)
        factor = u if pair is None else u**2
        if pair is not None:
            initial[:, 200:382] += (u - u**2)[:, None] * (pair[0] + pair[1])
        axis = _box(q, b, lo, hi)
        best, out = np.inf, axis
        crown = self.crown
        for step in range(cycles):
            val = initial.copy()
            val[:, 200:382] += factor[:, None] * axis
            v = body(self.net, torch.from_numpy(val))
            d, w, normal = crown.query(v)
            gap = (crown.guard - d).numpy()
            i, j, pt = np.nonzero((gap > -.052) & (w.numpy() > .16))
            if not len(i):
                return axis
            support = self.b[:, crown.touch[pt]]
            jac = np.einsum("pni,ni->np", support, normal.numpy()[i, j, pt]) * factor[i, None]
            gain = pressure * w.numpy()[i, j, pt]**2 * np.where(crown.inside.numpy()[pt], .43, 1.)
            target = gap[i, j, pt]
            energy = (axis @ q - 2 * b) @ axis + (gain * target.clip(0.)**2).sum()
            if energy < best:
                best, out = energy, axis
            rows = jac.T * gain
            h = q + rows @ jac
            rhs = b + rows @ (target + jac @ axis)
            step_axis = _box(h, rhs, lo, hi, axis)
            axis = axis + max(.32, .86 - .093 * step) * (step_axis - axis)
        return out

    def corners(self, axes):
        x, y, z = self.x, self.y, self.z
        q = self.q + .046 * self.cov + 1.6 * self.act + 59 * self.strain + 4. * self.arch
        q += gram(self.b[:, self.lip & (abs(x - 5) < 7.5)], 5.7)
        shifts = []
        for k, sign in enumerate((-1., 1., -1., 1.)):
            dx = (x - 5) * sign
            mask = self.lip & (dx > 5.) & (dx < 25.) & (z < -75.)
            if not mask.any():
                raise ValueError("Missing lip corner support")
            rows = self.b[:, mask].reshape(182, -1)
            weight = 14. / mask.sum()
            target_x = 13. if k == 2 else 16.5
            taper = np.exp(-.5 * ((dx[mask] - target_x) / 6.6)**2 - .5 * ((y[mask] - 73.5) / 3.8)**2)
            goal = taper[:, None] * [sign * .35, 0., -1.]
            current = self.poses.copy()
            current[:, 200:382] += axes[k]
            lo, hi = _limits(current, 3.49, 13.96)
            correction = _box(q + weight * (rows @ rows.T), 2.8 * weight * (rows @ goal.ravel()), lo, hi)
            shifts.append(correction * ((2.52 if k < 2 else 2.74) / 2.8))
        shifts = np.asarray(shifts)
        axes[:4] += shifts
        axes[4:] -= .64 * _sums(shifts)
        extra = np.stack([self.c(jaw=j, smile=s)[0] for j in (.79, .85, .95, 1.)
                          for s in (0., .25, .5, .65, .75, .9, 1.)])
        lo, hi = _limits(np.vstack([self.poses, extra]), 3.486, 13.98)
        axes[:4] = np.clip(axes[:4], lo, hi)
        endpoints = _sums(axes)
        axes[4:] = np.clip(endpoints + axes[4:], lo, hi) - endpoints

    def compressed(self, axes):
        r, x, y, z = self.r, self.x, self.y, self.z
        cmd = np.stack([self.c(jaw=j, smile=s, pucker=1.)[0] for j, s in ((0., 0.), (.57, .2), (1., -1.), (1., 1.))])
        v = body(self.net, torch.from_numpy(cmd)).numpy()
        f = r.F_np[np.isin(r.tri_part_np, [0, 4, 5])]
        f = f[(abs(x[f].mean(1) - 5) < 43) & (z[f].mean(1) < -51) & (y[f].mean(1) > 51) & (y[f].mean(1) < 107)]
        i, j = _edges(f)
        length = np.linalg.norm(v[:, i] - v[:, j], axis=2).min(0).clip(.2)
        q = self.q + .51 * self.cov + 7 * self.act + 160. * self.strain
        p = q + 370. * _strain(self.b, i, j, length)
        front = (self.g["mouth_sock"] & (z < -70) & (abs(x - 5) < 28)) | self.lip
        mask = self.skin & (abs(x - 5) < 25) & (abs(y - 73) < 19) & (z < -70)
        lo, hi = _limits(cmd, 3.48, 13.96)
        target = np.zeros(182)
        for ids, w in ((self.rim, 4.7), (self.lip, 3.6), (front, 1.2), (mask, .8)):
            a = self.b[:, ids]
            p += gram(a, w)
            target += w * a[:, :, 0].mean(1)
        shifts = np.stack([_box(p, q @ axes[k] + d * target, lo, hi) for k, d in enumerate((4., -4., 4.8, -4.8))])
        return .72 * shifts


def _sums(rows):
    return np.stack([u + v for u in rows[:2] for v in rows[2:4]])


def lateral(net, c, cap, crown, cycles):
    h = _Lateral(net, c, cap, crown)
    regularizer = .61 * h.cov + 13. * h.act + 510. * h.strain
    axes = np.stack([h.fit(k, regularizer, cycles) for k in (25, 26, 53, 54)])
    together = np.stack([h.fit(2 * i + j, regularizer, cycles, (axes[i], axes[2 + j]))
                         for i in range(2) for j in range(2)])
    table = np.vstack([axes, together - _sums(axes)])
    h.corners(table)
    contracted = h.compressed(table)
    return np.vstack([table, contracted, -.26 * _sums(contracted)]).astype("f")

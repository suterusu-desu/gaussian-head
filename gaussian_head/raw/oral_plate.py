"""Joint optical density, exposure and chroma fitting for one rigid pair of dental arches."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from scipy.ndimage import gaussian_filter, median_filter
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ..model import SH_C0, eval_sh_degree3
from .lower_contact import body
from .oral_rays import cpu, project_rays, smooth, tone


def motion_support(net, cap):
    """Whiten deviations of the oral rim and jaw over non-check poses only."""
    ids = np.flatnonzero(~cap.sequence.check)
    poses = net.A.x.new_tensor(cap.e[ids, :383])
    samples = []
    for e in poses.split(16):
        v = body(net, e)
        samples.append(torch.cat([v[:, net.lip].flatten(1), v[:, net.arch].mean(1)], 1))
    features = cpu(torch.cat(samples)).astype(float)
    guide = features.mean(0)
    scale = np.r_[np.ones(len(net.lip) * 3) / np.sqrt(len(net.lip)), [.46] * 3]
    h = (features - guide) * scale
    eigen, vectors = np.linalg.eigh(np.cov(h.T))
    basis = vectors / np.sqrt(eigen.clip(0) + .18**2)
    return {"lip": cpu(net.lip).astype("i"), "guide": guide.astype("f"), "support": (h @ basis).astype("f"),
            "basis": (scale[:, None] * basis).astype("f")}


def set_frame(net, cap, i):
    if cap.sequence.check[i]:
        raise ValueError("Oral measurements cannot use validation rows")
    if hasattr(net, "torso"):
        if cap.torso is None:
            raise ValueError("A cervical actor requires the observed torso tracks")
        net.torso.copy_(net.torso.new_tensor(cap.torso[i]))
    return [net.A.x.new_tensor(t[i]) for t in (cap.e[:, :383], cap.g, cap.W, cap.K)]


def _geometry_priors(canonical, tags, covariance):
    x, y, z = canonical.T
    wide = abs(x - 5)
    eig = np.linalg.eigvalsh(covariance).clip(.00008)
    reg = (tags == 9) * smooth((wide - 5) / 8) * smooth((y - 66.9) / 3.5) * smooth((-z - 63) / 12)
    tiny = 1 - smooth((np.sqrt(eig[:, 1]) - .22) / .36)
    low = (tags == 10) * smooth((78 - y) / 5) * smooth((-z - 66) / 13)
    area = reg * (.055 * tiny + .008) + .006 * low * tiny
    size = eig[:, 1:] + .018
    density = 1 - .92 * (1 - np.sqrt(np.prod(size / (size + area[:, None]), 1)))
    rear = (tags == 9) * smooth((wide - 9) / 6) * smooth((y - 68) / 3) * smooth((-z - 65) / 8)
    return area.astype("f"), density.astype("f"), (.69 * rear).astype("f")


class Plate:
    """Material and positions at a measured reference pose, unwound to canonical arch space."""

    def __init__(self, net, cap, seed):
        a = net.A
        self.net = net
        e, g, w, _ = set_frame(net, cap, seed)
        state, v, *_ = net.components(e, g, w)
        x, cov, op, tangent, rgb, damp = state
        i = net.enamel
        self.tags = cpu(a.part)
        self.ix = cpu(i)
        if not np.array_equal(self.ix, np.flatnonzero(np.isin(self.tags, [9, 10]))):
            raise ValueError("Enamel ordering disagrees with the material")
        self.count = len(i)
        local = torch.searchsorted(a.face, i)
        if not torch.equal(a.face[local], i):
            raise ValueError("Missing rigid dental splats")
        lower = a.part[i] == 10
        ctr = v[net.arch].mean(0)
        rot = (net.localfit @ (v[net.arch] - ctr)).T
        self.xyz = torch.where(lower[:, None], (x[i] - ctr) @ rot + net.arch_c, x[i] - net.maxilla)
        self.cov = torch.where(lower[:, None, None], rot.T @ cov[i] @ rot, cov[i])
        self.tangent = torch.where(lower[:, None, None], rot.T @ tangent[local], tangent[local])
        self.rgb = rgb[local]
        self.damp = damp[local] if torch.is_tensor(damp) else torch.full_like(self.rgb[:, :1], damp)
        self.op = cpu(op[i])
        self.point = cpu(self.xyz)
        self.labels = self.tags[self.ix]
        self.dc = cpu(a.c[i])
        self.rest = cpu(a.x)
        sx, sy, sz = self.rest.T
        self.soft = np.flatnonzero(np.isin(self.tags, [8, 11]) & (sz < -67) & (abs(sx - 5) < 31)
                                   & (sy > 55) & (sy < 84))
        self.ids = np.r_[self.ix, self.soft]
        self.slot = np.full(len(self.tags), -1, "i")
        self.slot[self.ids] = np.arange(len(self.ids))
        area, self.density, power = _geometry_priors(self.point, self.labels, cpu(self.cov))
        self.area, self.power = area, power
        self.limit = (.10 + self.dc.max(1) * 1.25).clip(.2, 1.08)
        self.motion = motion_support(net, cap)
        self.gap = np.zeros(len(i), "f")
        self.static = self.density.copy()
        tri = a.r.F_np[cpu(a.b[i])]
        self.shadow = smooth((a.r.V_rest_np[tri, 2].mean(1) + 76) / 14)

    def adjust_support(self, gap):
        x, y, z = self.point.T
        posterior = smooth((abs(x - 5) - 15) / 4.35) * smooth((y - 67) / 3.5) * smooth((-z - 70) / 6)
        self.gap = gap
        self.static = self.density * (1 - .895 * .998 * (self.labels == 9) * posterior * smooth((gap - .72) / .20))

    def data(self, correction=None):
        n = len(self.ids)
        op = np.r_[self.static, np.ones(len(self.soft), "f")]
        bias = np.zeros(n, "f")
        if correction is not None:
            op *= 1 + correction[:n]
            bias = correction[n:]
        _, y, z = self.rest[self.soft].T
        reach = ((self.tags[self.soft] == 8) * smooth((y - 62.) / 6.) * smooth((82. - y) / 6.)
                 * smooth((-z - 69.) / 11.))
        return {**self.motion, "ids": self.ids.astype("i"), "tags": self.tags[self.ids].astype("u1"),
                "coord": self.rest[self.ids], "op": op.astype("f"), "bias": bias.astype("f"),
                "power": self.power, "limit": self.limit, "area": self.area, "soft": .24,
                "reach": reach.astype("f")}

    def virtual(self, yaw, pitch, side):
        """Isolated rigid arch prior against sparkle and non-monotone incisal silhouettes."""
        a = self.net.A
        ids = np.flatnonzero(self.labels == 9 + side)
        world = np.eye(4, dtype="f")
        world[:3, :3] = Rotation.from_euler("yx", [-yaw, pitch], degrees=True).as_matrix()
        world[:3, 3] = [0., 0., 1020.] - world[:3, :3] @ np.array([5., 70., -86.])
        w = a.x.new_tensor(world)
        k = a.x.new_tensor([[3400., 0., 115.], [0., 3400., 42.], [0., 0., 1.]])
        points = self.xyz[ids]
        view = points + w[:3, 3] @ w[:3, :3]
        local = torch.nn.functional.normalize((view[:, None, :] @ self.tangent[ids]).squeeze(1), dim=1)
        sh = eval_sh_degree3(a.c[self.ix[ids]] / SH_C0, a.low_order_H[self.ix[ids]], local)
        rgb = cpu(((sh + self.rgb[ids]) * self.damp[ids]).clamp(0., 2.))
        sun = .082 + 1.2 * self.dc[ids].max(1).clip(0., 1.)
        intensity = (1. + (rgb.max(1) / sun)**4)**(-.25)
        rgb *= (1 - self.shadow[ids] * (1. - intensity))[:, None]
        lum = rgb.max(1)
        peak = (lum - self.limit[ids]).clip(0.)
        rgb *= (1 - self.power[ids] * (peak - .072 * np.tanh(peak / .072)) / lum.clip(.01))[:, None]
        cov = self.cov[ids] + a.x.new_tensor(self.area[ids])[:, None, None] * a.I
        op = self.op[ids] * self.static[ids]
        rays = project_rays(points, cov, a.x.new_tensor(op), w, k, (0, 0, 84, 230), a.eps)
        sample = rays.compose(op, rgb, 0.)
        camera = (points @ w[:3, :3].T + w[:3, 3]) @ k.T
        col, row = cpu(camera[:, :2] / camera[:, 2:]).T
        arch = self.point[ids, 1]
        valid = arch < 75. if side else arch > 69.
        centre = np.full(230, -100.)
        for i in range(230):
            values = row[valid & (abs(col - i) < 3)]
            if len(values) > 30:
                centre[i] = np.percentile(values, 9 if side else 91)
        distance = (np.arange(84)[:, None] - centre) * (1. - 2 * side)
        design, opacity = sample.design(ids, np.ones(len(ids), "f"), len(self.ids))
        alpha = sample.coverage.reshape(sample.size)
        band = (abs(distance) < 10.) & (alpha > .02)
        y = tone(sample.image).reshape(sample.size)
        residual = y - .69 * median_filter(y, (3, 3)) - .31 * gaussian_filter(y, .78)
        goal = -np.sign(residual) * (abs(residual) - .009).clip(0.)
        weight = smooth((10 - abs(distance)) / 5.) * (.3 + 1.55 * smooth((abs(residual) - .008) / .075))
        outward = alpha[::-1] if side else alpha
        turnover = outward - np.minimum.reduce([np.roll(outward, d, 0) for d in (1, 2, 3)])
        shed = np.maximum(.6 * (turnover - .05).clip(0., .8), outward - median_filter(outward, (3, 3)) - .06)
        if side:
            shed = shed[::-1]
        island = band & (shed > .008)
        jac = opacity[island.ravel()]
        h = sparse.vstack([design[band.ravel()], sparse.hstack([jac, jac * 0.])], format="csr")
        return h, np.r_[goal[band], -shed[island].clip(0., .58)].astype("f"), np.r_[weight[band], shed[island] * 0 + 1.25].astype("f")


@dataclass
class Sample:
    image: object
    gain: np.ndarray
    target: np.ndarray


def capture(net, cap, i, *, finish=None):
    """Recompose the field with the same pose, torso, intrinsics and background as the take."""
    e, gaze, W, K = set_frame(net, cap, i)
    field, _, _, v, _ = net.field(e, gaze, W)
    if finish is not None:
        field = finish(net, v, *field)
    x, cov, opacity, rgb = field
    jaw = v[net.arch].mean(0)
    f = torch.cat([(v[net.lip] - net.oral_rest).flatten(), jaw - net.arch_c]) / 10.
    gain = np.ones(len(x), "f")
    gain[cpu(net.enamel)] = cpu(1. + .53 * torch.tanh(net.lighting @ net.dentfeat(f)))
    points = torch.cat([v[net.lip], x[net.enamel]])
    camera = (points @ W[:3, :3].T + W[:3, 3]) @ K.T
    uv = cpu(camera[:, :2] / camera[:, 2:])
    frame = cap.sequence.image(i)
    width, height = frame.shape[1], frame.shape[0]
    left, top = np.floor(uv.min(0) - 6.).astype(int).clip(0, [width, height])
    right, bottom = np.ceil(uv.max(0) + 6.).astype(int).clip(0, [width, height])
    box = (left, top, bottom - top, right - left)
    target = frame[top:bottom, left:right].reshape(-1, 3).astype("f") / 255.
    rays = project_rays(x, cov, opacity, W, K, box, net.A.eps)
    return Sample(rays.compose(cpu(opacity), cpu(rgb), cpu(net.A.bg)), gain, target)


def photo_system(plate, sample, *, boost=False, pigment=False):
    img = sample.image
    vis = img.visible(np.isin(plate.tags, (9, 10)))
    design = img.design(plate.slot, sample.gain, len(plate.ids), pigment=pigment)
    if pigment:
        err = sample.target - img.image.clip(0., 1.)
        delta = err[:, [0, 2]] - err[:, 1:2]
        mask = vis > .20
        weight = (1. - .87 * smooth((abs(tone(err)) - .045) / .14)) * smooth((vis - .18) / .48)
        weight *= np.clip((4000. / max(mask.sum(), 1))**.48, .68, 1.65)
        return design[mask], delta[mask].astype("f"), weight[mask].astype("f")
    residual = tone(sample.target) - tone(img.image)
    dark = (tone(sample.target) < .32) & (residual < -.12) & (vis > .26)
    mask = vis > .08
    weight = (.13 + .87 * smooth((vis - .14) / .51)) * np.where(dark, 1.6, 1.)
    weight *= np.clip((4100. / max(mask.sum(), 1))**.67, .65, 2.1)
    weight *= np.where((residual > .18) & (vis < .68), .38, 1.)
    if boost:
        weight *= 1.45
    return design[0][mask], residual[mask].clip(-.32, .20).astype("f"), weight[mask].astype("f")


def _robust(rows, prior, centre, low, high, scale, steps):
    """Bounded pseudo-Huber regression, preconditioned by weighted carrier sensitivity."""
    h = sparse.vstack([u[0] for u in rows], format="csr")
    target = np.concatenate([u[1] for u in rows]).reshape(h.shape[0], -1)
    weight = np.concatenate([u[2] for u in rows])
    support = h.power(2).T @ weight
    active = (support > .001) & (low < high)
    if not active.any():
        raise ValueError("No measurable tooth support in training images")
    a = h[:, active]
    at = a.T.tocsr()
    coef = np.sqrt(support[active] + prior[active])
    penalty = prior[active]
    origin = centre[active]
    bounds = np.column_stack([low[active] * coef, high[active] * coef])
    ans = np.zeros((target.shape[1], h.shape[1]), "f")
    for channel, rhs in enumerate(target.T):
        def objective(z, rhs=rhs):
            val = z / coef
            residual = a @ val.astype("f") - rhs
            norm = np.sqrt(residual**2 + scale**2)
            reg = val - origin
            loss = (weight * scale) @ (norm - scale) + .5 * penalty @ (reg**2)
            grad = at @ (weight * scale * residual / norm) + penalty * reg
            return loss, grad / coef

        result = minimize(objective, (origin * coef).astype(float), jac=True, method="L-BFGS-B",
                          bounds=bounds, options={"maxiter": steps, "ftol": 1.e-7, "maxcor": 8})
        ans[channel, active] = result.x / coef
    if not np.isfinite(ans).all():
        raise FloatingPointError("Oral exposure fit diverged")
    return ans


def fit_plate(plate, photos, virtual):
    for h, _, weight in virtual:
        weight *= .37
    scale = np.concatenate([np.full(u[0].shape[0], .06, "f") for u in photos]
                           + [np.full(u[0].shape[0], .049, "f") for u in virtual])
    n = len(plate.ids)
    x, y, z = plate.point.T
    lateral = smooth((abs(x - 5) - 10) / 9) * smooth((-z - 68) / 8) * smooth((y - 66) / 4) * (plate.labels == 9)
    preferred = -.08 * lateral * smooth((plate.gap - .38) / .52)
    bound = smooth((-z - 53.) / 13.)
    tip = smooth((y - 66.) / 3.) * (plate.labels == 9) + smooth((78. - y) / 5.) * (plate.labels == 10)
    _, sy, sz = plate.rest[plate.soft].T
    tissue = smooth((sy - 62) / 5) * smooth((80 - sy) / 5) * smooth((-sz - 69) / 10)
    zero = np.zeros_like(tissue)
    high = np.r_[np.minimum(.42 * (.3 + tip), 1. / (plate.op * plate.density).clip(.001) - 1.).clip(0.),
                 zero, .16 * bound, .106 * tissue]
    low = -np.r_[bound * (.07 + .38 * tip + .63 * lateral + .11 * lateral * smooth(plate.gap)),
                 .70 * tissue, .15 * bound + .15 * lateral, .106 * tissue]
    low[:n] = low[:n].clip(-.991, 0.)
    centre = np.r_[preferred, zero, np.zeros(n)]
    prior = 1.22 * np.r_[.018 - .012 * lateral, .041 + zero, np.full(plate.count, .085), .26 + zero]
    return _robust(photos + virtual, prior, centre, low, high, scale, 42)[0]


def fit_chroma(plate, observations):
    arch = np.arange(len(plate.ids)) < plate.count
    bound = np.where(arch, .048, .025)
    prior = np.where(arch, .33, .92)
    red, blue = _robust(observations, prior, np.zeros(len(arch)), -bound, bound, .024, 32)
    green = -.25 * red - .20 * blue
    return np.stack([red + green, green, blue + green], 1)

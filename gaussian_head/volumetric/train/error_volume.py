"""Online tomographic error volume that steers where a fixed splat budget is spent.

The per-pixel training error is treated as the optical depth of an unknown 3D
error density. Compact ellipsoids with exact line integrals are fitted to it
beside the splats, one view per iteration. The splats are then scored by the
error the volume projects onto their own footprint.

Implemented from the published equations of EViL (arXiv:2612.39566).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..base_rig import quat_to_rotmat
from .losses import ssim_map

SUPPORT = 2.0 * math.log(255.0)  # squared cutoff radius of the truncated Gaussian
EPANECHNIKOV = 7.0  # unit covariance in three dimensions


def error_map(pred, target, lam=0.2):
    """Detached per-pixel training loss, averaged over color (Eq. 7)."""
    with torch.no_grad():
        rgb = (pred - target).abs().mean(-1)
        return (1.0 - lam) * rgb + lam * (1.0 - ssim_map(pred, target).mean(-1))


def line_integral(r2, kernel="gaussian"):
    """Integral of a unit density along the chord at squared distance r2 (Eq. 5)."""
    cutoff = SUPPORT if kernel == "gaussian" else EPANECHNIKOV
    # The half chord has an unbounded derivative at exact tangency.
    h = (cutoff - r2).clamp_min(1.0e-6).sqrt()
    if kernel == "gaussian":
        value = (
            math.sqrt(2.0 * math.pi)
            * torch.exp(-0.5 * r2)
            * torch.erf(h / math.sqrt(2.0))
        )
    elif kernel == "epanechnikov":
        value = 4.0 * h**3 / (3.0 * cutoff)
    else:
        raise ValueError(f"Unknown error density {kernel}")
    return torch.where(r2 < cutoff, value, torch.zeros_like(value))


def surface_weight(z, variance, depth, spread, through, beta=0.02):
    """Attribute error to the surface a ray sees, or anywhere if it sees none (Eq. 9)."""
    wide = spread + (beta * depth).square()
    total = variance + wide
    near = torch.sqrt(wide / total) * torch.exp(-0.5 * (z - depth).square() / total)
    return (1.0 - through) * near + through


def spread_points(points, count, seed=0):
    """Pick well separated points by voxel occupancy, then fill up with repeats."""
    rng = np.random.default_rng(seed)
    points = np.asarray(points, dtype=np.float64)
    order = rng.permutation(len(points))
    if len(points) > count:
        low, high = 0.0, float(np.ptp(points, axis=0).max()) + 1.0e-6
        chosen = order
        for _ in range(24):
            size = 0.5 * (low + high)
            cell = np.floor((points[order] - points.min(0)) / size).astype(np.int64)
            first = np.unique(cell, axis=0, return_index=True)[1]
            if len(first) >= count:
                low, chosen = size, order[first]
            else:
                high = size
        order = rng.permutation(chosen)[:count]
    extra = count - len(order)
    return np.r_[order, rng.choice(order, extra)] if extra > 0 else order


class ErrorVolume:
    """Additive ellipsoids fitted to error maps. Order never matters, so none are sorted."""

    def __init__(
        self,
        points,
        budget=40_000,
        *,
        pixel,
        steps,
        distance=None,
        kernel="gaussian",
        anchor=None,
        beta=0.02,
        mass=0.01,
        seed=0,
        device="cuda",
        dtype=torch.float32,
    ):
        from scipy.spatial import cKDTree

        ids = spread_points(points, budget, seed)
        p = np.asarray(points, dtype=np.float64)[ids]
        unique = np.unique(p, axis=0)
        near = cKDTree(unique).query(p, min(4, len(unique)))[0].reshape(len(p), -1)
        spacing = near[:, 1:].mean(1) if near.shape[1] > 1 else np.full(len(p), pixel)
        self.extent = float(np.linalg.norm(p - p.mean(0), axis=1).max())
        # The published depth band assumes cameras about one scene radius away. A telephoto
        # portrait would get a band as deep as the face, so measure it against the head instead.
        self.beta = beta * min(1.0, self.extent / distance) if distance else beta
        self.kernel, self.mass, self.steps = kernel, mass, max(1, steps)
        self.cutoff = SUPPORT if kernel == "gaussian" else EPANECHNIKOV
        # Never finer than one pixel of cutoff radius, never coarse enough to smear along a ray.
        self.small, self.large = pixel / math.sqrt(self.cutoff), 0.03 * self.extent
        # A cutoff ellipsoid of one spacing would already overlap a hundred others.
        scale = np.clip(0.6 * spacing, 1.01 * self.small, 0.99 * self.large)
        repeat = np.bincount(ids, minlength=len(points))[ids]
        rng = np.random.default_rng(seed + 1)
        p = p + rng.normal(size=p.shape) * (scale * (repeat > 1))[:, None]
        self.chord = float(line_integral(torch.zeros(()), kernel))
        density = -math.log(0.9) / (scale * self.chord * repeat)
        make = lambda a: torch.as_tensor(a, device=device, dtype=dtype).requires_grad_()
        self.x = make(p)
        self.q = make(np.tile([1.0, 0.0, 0.0, 0.0], (len(p), 1)))
        self.log_s = make(np.log(np.repeat(scale[:, None], 3, axis=1)))
        self.log_d = make(np.log(density))
        self.anchor = (
            None
            if anchor is None
            else torch.as_tensor(np.asarray(anchor)[ids], device=device)
        )
        self.rates = (2.0e-4 * self.extent, 1.0e-3, 5.0e-3, 0.05)
        self.opt = torch.optim.Adam(
            [{"params": [t], "lr": r} for t, r in zip(self.parameters(), self.rates)],
            eps=1e-15,
        )
        self.count = self.moves = 0
        self.generator = torch.Generator(device=self.x.device).manual_seed(seed)
        self._clear()

    def parameters(self):
        return [self.x, self.q, self.log_s, self.log_d]

    def _clear(self):
        self.pull = torch.zeros_like(self.log_d)
        self.pulls = torch.zeros_like(self.log_d)
        self.explained = torch.zeros_like(self.log_d)

    def opacity(self):
        """Opacity equivalent along the longest axis, independent of the kernel."""
        with torch.no_grad():
            return -torch.expm1(
                -self.log_d.exp() * self.log_s.exp().amax(1) * self.chord
            )

    def render(self, W, K, size, surface=None, motion=None, *, chunk=24_000_000):
        """Optical depth of the volume at every pixel center, with exact line integrals.

        `surface` holds the expected depth, depth variance and transmittance of
        the splats. `motion` rigidly carries each anchored ellipsoid with the head.
        """
        h, w = (size, size) if isinstance(size, int) else size
        W, K = W.to(self.x), K.to(self.x)
        R, x = quat_to_rotmat(F.normalize(self.q, dim=1)), self.x
        if motion is not None:
            turn, rest, posed = motion
            x, R = posed + torch.einsum("nij,nj->ni", turn, x - rest), turn @ R
        m = x @ W[:3, :3].T + W[:3, 3]
        frame = W[:3, :3] @ R
        z = m[:, 2]
        f = K[[0, 1], [0, 1]]
        s = self.log_s.exp()
        # Prefilter by the pixel footprint while keeping each ellipsoid's mass.
        s2 = s.square() + ((z / (f[0] * f[1]).sqrt()).square() / self.cutoff)[:, None]
        density = self.log_d.exp() * (s / s2.sqrt()).prod(1)
        # Six entries of the camera-space precision hold everything a chord needs.
        P = (frame / s2[:, None]) @ frame.transpose(1, 2)
        P = torch.stack(
            (P[:, 0, 0], P[:, 0, 1], P[:, 1, 1], P[:, 0, 2], P[:, 1, 2], P[:, 2, 2]), 1
        )
        with torch.no_grad():
            live, corner, side = self._bounds(
                m, (frame * s2[:, None]) @ frame.transpose(1, 2), f, K, (w, h)
            )
            reach = s2.amax(1).sqrt()
        out = x.new_zeros(h * w)
        self.last = x.new_zeros(len(x))
        low = 0
        if surface is not None:
            solid = surface[2] < 0.99
            # Coarse extremes of the visible depth, its spread and the transmittance.
            seen = torch.stack(
                (
                    surface[0].masked_fill(~solid, -math.inf),
                    (-surface[0]).masked_fill(~solid, -math.inf),
                    surface[1].masked_fill(~solid, 0.0),
                    surface[2],
                )
            )
            seen = F.max_pool2d(seen, 4, 4, ceil_mode=True)
        for span in self._spans(torch.bincount(side[live]).cpu().numpy()):
            group = torch.where(live & (side > low) & (side <= span))[0]
            low = span
            if surface is not None:
                group = group[self._near_surface(group, z, reach, corner, span, seen)]
            for ids in group.split(max(1, chunk // (span * span))):
                pixel, value = self._chords(
                    m[ids],
                    P[ids],
                    density[ids],
                    corner[ids],
                    span,
                    f,
                    K,
                    (w, h),
                    surface,
                )
                out = out.index_add(0, pixel, value.reshape(-1))
                self.last[ids] = value.detach().sum((1, 2))
        return out.view(h, w)

    @staticmethod
    def _spans(counts, overhead=1.0e6):
        """Block sizes that minimize evaluated pixels plus a fixed cost for every block."""
        sides = np.flatnonzero(counts)
        total = np.r_[0, np.cumsum(counts[sides])]
        best, start = np.zeros(len(sides) + 1), np.zeros(len(sides) + 1, dtype=int)
        for j, side in enumerate(sides, 1):
            cost = best[:j] + (total[j] - total[:j]) * float(side) ** 2 + overhead
            start[j] = cost.argmin()
            best[j] = cost[start[j]]
        spans, j = [], len(sides)
        while j:
            spans.append(int(sides[j - 1]))
            j = start[j]
        return spans[::-1]

    def _bounds(self, m, cov, f, K, size):
        """First pixel and side of the exact silhouette bounds of every visible cutoff ellipsoid."""
        cov, z = self.cutoff * cov, m[:, 2]
        zz = z.square() - cov[:, 2, 2]
        live = (z > 0) & (zz > 0)
        low, high = [], []
        for a in (0, 1):
            spread = (
                cov[:, a, a] * z.square()
                + cov[:, 2, 2] * m[:, a].square()
                - 2.0 * z * m[:, a] * cov[:, a, 2]
                + cov[:, a, 2].square()
                - cov[:, a, a] * cov[:, 2, 2]
            )
            mid = f[a] * (m[:, a] * z - cov[:, a, 2]) / zz + K[a, 2]
            half = f[a] * spread.clamp_min(0.0).sqrt() / zz
            first, last = torch.ceil(mid - half - 0.5), torch.floor(mid + half - 0.5)
            live &= (last >= 0) & (first <= size[a] - 1) & (last >= first)
            low.append(first.clamp(0, size[a] - 1).nan_to_num(0.0))
            high.append(last.clamp(0, size[a] - 1).nan_to_num(0.0))
        low, high = torch.stack(low, 1).long(), torch.stack(high, 1).long()
        return live, low, (high - low).amax(1) + 1

    def _near_surface(self, ids, z, reach, corner, span, seen):
        """Drop ellipsoids that lie more than four deviations off everything seen around them."""
        half = span // 2
        pad = half // 4 + 1
        # A square maximum is a row maximum followed by a column maximum.
        seen = F.max_pool2d(
            F.max_pool2d(seen, (1, 2 * pad + 1), 1, (0, pad)),
            (2 * pad + 1, 1),
            1,
            (pad, 0),
        )
        h, w = seen.shape[1:]
        center = ((corner[ids] + half) // 4).minimum(corner.new_tensor([w - 1, h - 1]))
        far, near, spread, through = seen.reshape(4, -1)[
            :, center[:, 1] * w + center[:, 0]
        ].unbind()
        band = (
            4.0 * (spread + (self.beta * z[ids]).square() + reach[ids].square()).sqrt()
        )
        return (through > 0.01) | ((z[ids] < far + band) & (z[ids] > -near - band))

    def _chords(self, m, P, density, corner, span, f, K, size, surface):
        """Optical depth of each ellipsoid over its own square block of pixels."""
        w, h = size
        a, b, c, d, e, g = (t[:, None] for t in P.unbind(1))
        with torch.no_grad():
            step = torch.arange(span, device=m.device)
            u, v = corner[:, :1] + step, corner[:, 1:] + step
            px, py = (u + 0.5 - K[0, 2]) / f[0], (v + 0.5 - K[1, 2]) / f[1]
            inside = (v < h)[:, :, None] & (u < w)[:, None, :]
            pixel = v.clamp_max(h - 1)[:, :, None] * w + u.clamp_max(w - 1)[:, None, :]
            ray = 1.0 + py.square()[:, :, None] + px.square()[:, None, :]
        # Expand at the ellipsoid's own depth. Its distance from the camera would swamp float32.
        x, y = px * m[:, 2:] - m[:, :1], py * m[:, 2:] - m[:, 1:2]
        along_u = lambda t: t[:, None, :]
        along_v = lambda t: t[:, :, None]
        dd = (
            along_v(py * (c * py + 2.0 * e) + g)
            + along_u(px * (a * px + 2.0 * d))
            + along_v(2.0 * b * py) * along_u(px)
        )
        back = (
            along_v(y * (c * py + e))
            + along_u(x * (a * px + d))
            + along_v(b * py) * along_u(x)
            + along_v(b * y) * along_u(px)
        ) / dd
        r2 = (
            along_v(c * y.square())
            + along_u(a * x.square())
            + along_v(2.0 * b * y) * along_u(x)
            - back.square() * dd
        ).clamp_min(0.0)
        value = (
            density[:, None, None] * (ray / dd).sqrt() * line_integral(r2, self.kernel)
        )
        if surface is not None:
            depth, spread, through = (t.reshape(-1)[pixel] for t in surface)
            value = value * surface_weight(
                m[:, 2, None, None] - back, 1.0 / dd, depth, spread, through, self.beta
            )
        return pixel.reshape(-1), value * inside

    def fit(self, error, W, K, surface=None, motion=None):
        """One Adam step on Eq. 8. Returns the projection from before that step."""
        self.count += 1
        decay = 0.1 ** min(1.0, self.count / self.steps)
        for group, rate in zip(self.opt.param_groups, self.rates):
            group["lr"] = rate * decay
        self.opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            tau = self.render(W, K, tuple(error.shape), surface, motion)
            loss = ((tau - error).square() + self.mass * tau).mean()
            loss.backward()
        with torch.no_grad():
            pull = self.x.grad.norm(dim=1)
            self.pull += pull
            self.pulls += pull > 0
            self.explained += self.last
            self.opt.step()
            self.log_s.clamp_(math.log(self.small), math.log(self.large))
        self.loss = (
            float(loss.detach())
            if self.count % 100 == 1
            else getattr(self, "loss", 0.0)
        )
        return tau.detach()

    @torch.no_grad()
    def relocate(self):
        """Move dead ellipsoids, and every fourth time the least useful tenth, to strained ones."""
        self.moves += 1
        idle = self.opacity() < 1.0e-4
        if self.moves % 4 == 0:
            idle[torch.topk(self.explained, len(idle) // 10, largest=False).indices] = (
                True
            )
        strain = (self.pull / self.pulls.clamp_min(1.0)).masked_fill(idle, -1.0)
        n = min(int(idle.sum()), int((strain > 0).sum()))
        if n:
            target = torch.where(idle)[0][:n]
            source = torch.topk(strain, n).indices
            self.log_d[source] -= math.log(2.0)
            frame = quat_to_rotmat(F.normalize(self.q[source], dim=1))
            jitter = torch.randn(
                n, 3, device=self.x.device, dtype=self.x.dtype, generator=self.generator
            )
            for t in self.parameters():
                t[target] = t[source]
                for key in ("exp_avg", "exp_avg_sq"):
                    self.opt.state[t][key][target] = 0.0
            self.x[target] += torch.einsum(
                "nij,nj->ni", frame, jitter * self.log_s[source].exp()
            )
            if self.anchor is not None:
                self.anchor[target] = self.anchor[source]
        if self.moves % 4 == 0:
            self.explained.zero_()
        self.pull.zero_()
        self.pulls.zero_()
        return n


def rank(value):
    """Ranks normalized to [0, 1]."""
    n = len(value)
    out = torch.empty(n, device=value.device)
    out[value.argsort()] = torch.arange(n, device=value.device, dtype=out.dtype) / max(
        1, n - 1
    )
    return out


def subject_mask(target, background, reach=9):
    """Photographed subject on a light backdrop, dilated past its loose hair."""
    skin = target[..., 0] - target[..., 2]
    mask = (skin > 0.058) | (target.mean(-1) < background - 0.087)
    return F.max_pool2d(mask[None, None].float(), reach, 1, reach // 2)[0, 0]


class ErrorGuide:
    """Scores splats with the error volume and picks which to move and which to refine."""

    def __init__(
        self,
        volume,
        count,
        *,
        warmup,
        eps=0.15,
        scale=3,
        near=1.0,
        far=5000.0,
        seed=0,
        rasterize=None,
    ):
        self.volume, self.warmup, self.eps, self.scale = (
            volume,
            max(1, warmup),
            eps,
            scale,
        )
        self.near, self.far = near, far
        self.rasterize = rasterize
        self.device = volume.x.device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.steps = 0
        self.reset(count)

    def reset(self, count):
        self.score, self.weight, self.square, self.seen = torch.zeros(
            (4, count), device=self.device
        ).unbind()

    @property
    def impact(self):
        """Peak effect on a pixel, from the blending weight where the splat is visible."""
        return (2.0 * self.square / self.weight.clamp_min(1.0e-6)).clamp(0.0, 1.0)

    @property
    def gamma(self):
        return min(1.0, self.steps / self.warmup)

    def observe(self, x, q, s, o, W, K, pred, target, *, weight=None, motion=None):
        """Fit the volume to one view, then project it back onto the splats (Eq. 10)."""
        if len(x) != len(self.score):
            raise ValueError(
                "Reset the error guide after changing the number of splats"
            )
        if self.rasterize is None:
            from ..raster import ensure_gsplat

            self.rasterize = ensure_gsplat()[0]
        h, w = pred.shape[:2]
        with torch.no_grad():
            z = x @ W[2, :3]
            center = z.median()
            z = z - center
        # Blending weights are the gradient of a channel that is zero everywhere.
        # Random pixel signs turn that sum into an estimate of the squared weights.
        probe = torch.zeros((len(x), 4), device=x.device, requires_grad=True)
        sign = (
            2.0
            * torch.randint(0, 2, (h, w, 2), device=x.device, generator=self.generator)
            - 1.0
        )
        with torch.enable_grad():
            image, alpha, info = self.rasterize(
                x.detach(),
                q.detach(),
                s.detach(),
                o.detach(),
                torch.cat((z[:, None], z[:, None].square(), probe), 1),
                W[None],
                K[None],
                w,
                h,
                packed=False,
                eps2d=self.eps,
                near_plane=self.near,
                far_plane=self.far,
            )
            image, alpha = image[0], alpha[0, ..., 0]
            with torch.no_grad():
                error = error_map(pred.detach(), target)
                if weight is not None:
                    error = error * weight
                pool = lambda t: F.avg_pool2d(t[None, None], self.scale)[0, 0]
                mass = pool(alpha).clamp_min(1.0e-6)
                mean = pool(image[..., 0]) / mass
                spread = (pool(image[..., 1]) / mass - mean.square()).clamp_min(0.0)
                surface = (
                    mean + center + W[2, 3],
                    spread,
                    (1.0 - pool(alpha)).clamp(0.0, 1.0),
                )
                small = K.clone()
                small[:2] /= self.scale
                error = pool(error)
            tau = self.volume.fit(error, W, small, surface, motion)
            tau = F.interpolate(
                tau[None, None], size=(h, w), mode="bilinear", align_corners=False
            )[0, 0]
            readout = (
                image[..., 2] * tau + image[..., 3] + (image[..., 4:6] * sign).sum(-1)
            )
            grad = torch.autograd.grad(readout.sum(), probe)[0]
        with torch.no_grad():
            self.score += grad[:, 0].clamp_min(0.0)
            self.weight += grad[:, 1].clamp_min(0.0)
            self.square += grad[:, 2:].square().mean(1)
            radii = info["radii"][0]
            self.seen += (radii.amax(-1) if radii.ndim > 1 else radii) > 0
        self.steps += 1
        return tau

    @torch.no_grad()
    def redundant(self, eligible, *, share=0.1, floor=0.02, views=8):
        """The least visible splats, at most `share` of all, that cannot change a pixel."""
        impact = self.impact
        idle = eligible & (self.seen >= views) & (impact < floor)
        limit = int(share * len(idle))
        if int(idle.sum()) > limit:
            weakest = torch.topk(
                impact.masked_fill(~idle, math.inf), limit, largest=False
            ).indices
            idle = torch.zeros_like(idle)
            idle[weakest] = True
        return idle

    @torch.no_grad()
    def sources(self, gradient, count, eligible):
        """Distinct splats to refine: 80% by gradient and error rank, 20% by error (Eq. 11)."""
        ids = torch.where(eligible)[0]
        count = min(count, len(ids))
        if count <= 0:
            return ids[:0]
        score = self.score[ids]
        gamma = self.gamma
        chance = (
            rank(gradient[ids]) * ((1.0 - gamma) + gamma * (0.2 + rank(score))) + 1.0e-9
        )
        first = (
            torch.multinomial(chance, round(0.8 * count), generator=self.generator)
            if count > 1
            else ids[:0]
        )
        left = score / score.sum().clamp_min(1.0e-12) + 1.0e-12
        left[first] = 0.0
        second = torch.multinomial(left, count - len(first), generator=self.generator)
        return ids[torch.cat((first, second))]


@torch.no_grad()
def split_offsets(q, s):
    """Offset and log shrinkage that split a Gaussian along its longest axis."""
    major, axis = s.max(1)
    offset = (
        quat_to_rotmat(q)[torch.arange(len(s), device=s.device), :, axis]
        * major[:, None]
        * 0.46
    )
    return offset, (0.91 - 0.22 * F.one_hot(axis, num_classes=3)).log()


def shared_opacity(logit):
    """Opacity of each of two overlapping halves of one splat."""
    return torch.logit((1.0 - (1.0 - logit.sigmoid()) ** 0.70).clamp(0.025, 0.96))


@torch.no_grad()
def relocate_splats(params, optimizer, sources, targets):
    """Overwrite `targets` with a half of each source. The number of splats never changes."""
    if len(sources) != len(targets) or torch.isin(sources, targets).any():
        raise ValueError("Relocation needs one surviving source per moved splat")
    if not len(sources):
        return
    x, q, log_s, logit = params[:4]
    offset, shrink = split_offsets(F.normalize(q[sources], dim=1), log_s[sources].exp())
    log_s[sources] += shrink
    logit[sources] = shared_opacity(logit[sources])
    for t in params:
        t[targets] = t[sources]
        state = optimizer.state.get(t)
        if state:
            for key in ("exp_avg", "exp_avg_sq"):
                state[key][targets] = 0.0
    x[sources] -= offset
    x[targets] += offset

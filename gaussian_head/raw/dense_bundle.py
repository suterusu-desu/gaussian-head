"""Bundle adjustment over regular pixel grids.

Each source pixel owns one inverse depth and is observed in the same few target
views as its whole image. The depths are eliminated by one division each, so an
image contributes one matrix product to a small dense camera system.

Implemented from the published equations of DMap (arXiv:2612.35478).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F


def skew(v):
    zero = torch.zeros_like(v[..., 0])
    x, y, z = v.unbind(-1)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(
        *v.shape[:-1], 3, 3
    )


def exponential(twist):
    """Rigid motion of a rotation vector and a translation (..., 6)."""
    w, v = twist[..., :3], twist[..., 3:]
    motion = torch.zeros(
        *twist.shape[:-1], 4, 4, device=twist.device, dtype=twist.dtype
    )
    motion[..., :3, :3] = torch.linalg.matrix_exp(skew(w))
    motion[..., :3, 3] = v
    motion[..., 3, 3] = 1.0
    return motion


@dataclass
class Grid:
    """Cameras, one inverse depth per source pixel, and its matches in J target views."""

    pose: torch.Tensor  # (N, 4, 4) world to camera
    log_focal: torch.Tensor  # (C,) one lens per clip
    clip: torch.Tensor  # (N,)
    center: torch.Tensor  # (2,) principal point
    pixel: torch.Tensor  # (N, K, 2)
    inverse: torch.Tensor  # (N, K) inverse depth along the optical axis
    target: torch.Tensor  # (N, J) target view of each edge
    match: torch.Tensor  # (N, J, K, 2)
    root: torch.Tensor  # (N, J, K, 2, 2) square root information, zero if unmatched

    def focal(self):
        return self.log_focal.exp()[self.clip]

    def points(self):
        """World position of every source pixel (N, K, 3)."""
        ray = self.rays(slice(None))
        camera = ray / self.inverse[..., None]
        return torch.einsum(
            "nji,nkj->nki", self.pose[:, :3, :3], camera - self.pose[:, None, :3, 3]
        )

    def rays(self, part):
        xy = (self.pixel[part].to(self.pose) - self.center) / self.focal()[
            part, None, None
        ]
        return F.pad(xy, (0, 1), value=1.0)

    @property
    def kind(self):
        """Working precision of per-pixel terms. Cameras and sums always stay in double."""
        return torch.float32 if self.pose.is_cuda else self.pose.dtype

    def residual(self, part):
        """Whitened reprojection residuals of some source images, and what their derivatives need."""
        j = self.target[part]
        source, other = self.pose[part], self.pose[j]
        turn = torch.einsum("bjac,bdc->bjad", other[..., :3, :3], source[:, :3, :3])
        shift = other[..., :3, 3] - torch.einsum("bjac,bc->bja", turn, source[:, :3, 3])
        ray, rho = self.rays(part).to(self.kind), self.inverse[part].to(self.kind)
        turn, shift = turn.to(self.kind), shift.to(self.kind)
        # Homogeneous target position, scaled by the inverse depth to stay finite far away.
        y = (
            torch.einsum("bjac,bkc->bjka", turn, ray)
            + rho[:, None, :, None] * shift[:, :, None]
        )
        z = y[..., 2:].clamp_min(1.0e-6)
        focal = self.focal()[j].to(self.kind)[:, :, None, None]
        # Relative to the principal point, where single precision is finest.
        uv = focal * y[..., :2] / z
        root = self.root[part].to(self.kind)
        r = torch.einsum(
            "bjkac,bjkc->bjka",
            root,
            uv - (self.match[part].to(self.pose) - self.center).to(self.kind),
        )
        return r, root, turn, shift, ray, rho, y, z, focal, uv


def middle(grid):
    """World position of the median matched point."""
    used = grid.root.abs().amax((1, 3, 4)) > 0
    return grid.points()[used].median(0).values


def move(grid, twist, zoom, pivot):
    """Cameras, lenses and depths after a step.

    Seen from far away, a turn of the camera resembles a shift, and a longer lens
    a step backward. So every camera turns about the subject, and a lens change
    carries its cameras and depths along to keep the subject's size. What is left
    of each unknown is its own effect, which keeps the system well conditioned.
    """
    center = (
        torch.einsum("nac,c->na", grid.pose[:, :3, :3], pivot) + grid.pose[:, :3, 3]
    )
    turn = exponential(torch.cat((twist[:, :3], torch.zeros_like(twist[:, :3])), 1))[
        :, :3, :3
    ]
    back = zoom[grid.clip] * center[:, 2]
    offset = grid.pose[:, :3, 3] - center
    shift = (
        torch.einsum("nac,nc->na", turn, offset)
        + center
        + twist[:, 3:]
        + F.pad(back[:, None], (2, 0))
    )
    pose = torch.cat(
        (
            torch.cat((turn @ grid.pose[:, :3, :3], shift[:, :, None]), 2),
            grid.pose[:, 3:],
        ),
        1,
    )
    return (
        pose,
        grid.log_focal + zoom,
        grid.inverse / (1.0 + grid.inverse * back[:, None]).clamp_min(0.1),
    )


def _robust(r, scale):
    """Cauchy cost, and the weight of its reweighted least squares (Eq. 2)."""
    s = r.square().sum(-1) / scale**2
    return scale**2 * torch.log1p(s), 1.0 / (1.0 + s)


@torch.no_grad()
def cost(grid, scale=1.0, batch=24):
    total = 0.0
    for part in torch.arange(len(grid.pose), device=grid.pose.device).split(batch):
        total += float(
            _robust(grid.residual(part)[0], scale)[0].sum(dtype=torch.float64)
        )
    return total


@torch.no_grad()
def reduce(grid, damping, pivot, *, scale=1.0, batch=24, fixed_focal=False):
    """Camera system after eliminating every depth, with what recovers the depths afterwards."""
    n, lenses, edges = len(grid.pose), len(grid.log_focal), grid.target.shape[1]
    device, total = (
        grid.pose.device,
        {"device": grid.pose.device, "dtype": torch.float64},
    )
    size, wide = 6 * n + lenses, 6 + 6 * edges + lenses
    system, gradient, value = (
        torch.zeros((size, size), **total),
        torch.zeros(size, **total),
        0.0,
    )
    diagonal, kept, six = torch.zeros(size, **total), [], torch.arange(6, device=device)
    eye = torch.eye(3, device=device, dtype=grid.kind)
    center = (
        torch.einsum("nac,c->na", grid.pose[:, :3, :3], pivot) + grid.pose[:, :3, 3]
    ).to(grid.kind)
    for part in torch.arange(n, device=device).split(batch):
        r, root, turn, shift, ray, rho, y, z, focal, uv = grid.residual(part)
        energy, weight = _robust(r, scale)
        value += float(energy.sum(dtype=torch.float64))
        root = root * weight.sqrt()[..., None, None]
        r = r * weight.sqrt()[..., None]
        b, k = ray.shape[:2]
        near = rho[:, None, :, None, None] * eye
        # Projection of a change of the homogeneous target position, whitened.
        lens = torch.zeros((*y.shape[:3], 2, 3), device=device, dtype=grid.kind)
        lens[..., 0, 0] = lens[..., 1, 1] = (focal / z)[..., 0]
        lens[..., :2, 2] = -uv / z
        lens = root @ lens
        lens_turn = lens @ turn[:, :, None]
        # Scaled positions relative to the pivot of either camera.
        mine = ray - rho[..., None] * center[part][:, None]
        theirs = y - rho[:, None, :, None] * center[grid.target[part]][:, :, None]
        # One row of unknowns per source image: itself, its targets, and every lens.
        J = torch.zeros((b, edges, k, 2, wide), device=device, dtype=grid.kind)
        J[..., :6] = -(
            lens_turn
            @ torch.cat((-skew(mine)[:, None], near.expand(b, 1, k, 3, 3)), -1)
        )
        away = lens @ torch.cat((-skew(theirs), near.expand(b, edges, k, 3, 3)), -1)
        for e in range(edges):
            J[:, e, :, :, 6 + 6 * e : 12 + 6 * e] = away[:, e]
        flat = -ray * mine[..., 2:] * ray.new_tensor([1.0, 1.0, 0.0])
        own = F.one_hot(grid.clip[part], lenses).to(grid.kind)[:, None, None, None]
        far = F.one_hot(grid.clip[grid.target[part]], lenses).to(grid.kind)[
            :, :, None, None
        ]
        J[..., 6 + 6 * edges :] = (
            torch.einsum("bjkac,bjkc->bjka", root, uv * theirs[..., 2:] / z)[..., None]
            * far
        )
        J[..., 6 + 6 * edges :] += (lens_turn @ flat[:, None, :, :, None]) * own
        d = torch.einsum("bjkac,bjc->bjka", lens, shift)
        J, d, r = (
            t.transpose(1, 2).flatten(2, 3) for t in (J, d[..., None], r[..., None])
        )
        couple = (d.transpose(2, 3) @ J)[:, :, 0]
        pull = (d * r).sum((2, 3))
        bare = d.square().sum((2, 3))
        # A pixel without parallax keeps its depth.
        mass = bare * (1.0 + damping) + 1.0e-6 / rho.square()
        index = torch.cat(
            (
                6 * part[:, None] + six,
                (6 * grid.target[part][..., None] + six).flatten(1),
                (6 * n + torch.arange(lenses, device=device)).expand(b, -1),
            ),
            1,
        )
        diagonal.index_add_(
            0, index.flatten(), J.square().sum((1, 2), dtype=torch.float64).flatten()
        )
        r = r - d * (pull / mass)[..., None, None]
        slope = torch.einsum("bkma,bkm->ba", J, r[..., 0])
        # Take the share of each depth out of the rows, not out of their squares. The
        # difference of two nearly equal squares would not survive single precision.
        part_of = 1.0 / (mass * (1.0 + (1.0 - bare / mass).clamp_min(0.0).sqrt()))
        J -= d * (couple * part_of[..., None])[:, :, None]
        J = J.flatten(1, 2)
        block = J.transpose(1, 2) @ J
        gradient.index_add_(0, index.flatten(), slope.flatten().double())
        spot = (index[:, :, None] * size + index[:, None, :]).flatten()
        system.view(-1).index_add_(0, spot, block.flatten().double())
        kept.append((part, index, couple, mass, pull))
    # Relative to each unknown, since radians, millimetres and log focal lengths differ by orders.
    system.diagonal().add_((damping + 1.0e-12) * diagonal)
    free = torch.ones(size, dtype=torch.bool, device=device)
    free[:6] = False  # the first camera is the origin
    if fixed_focal:
        free[6 * n :] = False
    return system, gradient, free, kept, value


@torch.no_grad()
def adjust(
    grid,
    *,
    iterations=20,
    scale=1.0,
    damping=1.0e-3,
    tolerance=1.0e-6,
    fixed_focal=False,
    batch=24,
):
    """Levenberg-Marquardt on all cameras, lenses and depths. Returns the cost of every accepted step."""
    history, pivot = [], middle(grid)
    while len(history) <= iterations and damping < 1.0e8:
        system, gradient, free, kept, value = reduce(
            grid, damping, pivot, scale=scale, batch=batch, fixed_focal=fixed_focal
        )
        history = history or [value]
        ids = torch.nonzero(free)[:, 0]
        factor, bad = torch.linalg.cholesky_ex(system[ids[:, None], ids])
        if int(bad):
            damping *= 10.0
            continue
        step = torch.zeros_like(gradient)
        step[ids] = -torch.cholesky_solve(gradient[ids, None], factor)[:, 0]
        inverse = grid.inverse.clone()
        for part, index, couple, mass, pull in kept:
            change = (
                -(pull + torch.einsum("bka,ba->bk", couple, step[index].to(couple))).to(
                    inverse
                )
                / mass
            )
            inverse[part] = (
                (inverse[part] + change)
                .maximum(0.3 * inverse[part])
                .minimum(3.0 * inverse[part])
            )
        n = len(grid.pose)
        pose, lens, inverse = move(
            replace(grid, inverse=inverse),
            step[: 6 * n].view(n, 6),
            step[6 * n :],
            pivot,
        )
        trial = replace(grid, pose=pose, log_focal=lens, inverse=inverse)
        reached = cost(trial, scale, batch)
        if not reached < value:
            damping *= 8.0
            if damping > 1.0e6:
                break
            continue
        grid.pose, grid.log_focal, grid.inverse = (
            trial.pose,
            trial.log_focal,
            trial.inverse,
        )
        history.append(reached)
        damping = max(damping / 6.0, 1.0e-9)
        if value - reached < tolerance * value:
            break
    return history


@torch.no_grad()
def refine_depth(grid, *, scale=1.0, iterations=4, batch=24):
    """Settle every depth with the cameras fixed."""
    for _ in range(iterations):
        for part in torch.arange(len(grid.pose), device=grid.pose.device).split(batch):
            r, root, _, shift, _, rho, _, z, focal, uv = grid.residual(part)
            weight = _robust(r, scale)[1]
            slope = focal * shift[:, :, None, :2] / z - uv * shift[:, :, None, 2:] / z
            slope = torch.einsum("bjkac,bjkc->bjka", root, slope)
            mass = (weight * slope.square().sum(-1)).sum(1) + 1.0e-6 / rho.square()
            change = -(weight * (slope * r).sum(-1)).sum(1) / mass
            grid.inverse[part] = (
                (rho + change).maximum(0.7 * rho).minimum(1.4 * rho).to(grid.inverse)
            )


@torch.no_grad()
def adjust_thinned(grid, every=4, **options):
    """Adjust all cameras from a share of the pixels, then settle the other depths."""
    some = slice(None, None, every)
    small = replace(
        grid,
        pixel=grid.pixel[:, some],
        inverse=grid.inverse[:, some],
        match=grid.match[:, :, some],
        root=grid.root[:, :, some],
    )
    before = 1.0 / small.inverse
    history = adjust(small, **options)
    moved = (1.0 / small.inverse - before).median(1, keepdim=True).values
    grid.pose, grid.log_focal = small.pose, small.log_focal
    grid.inverse = 1.0 / (1.0 / grid.inverse + moved)
    refine_depth(grid, scale=options.get("scale", 1.0))
    return history


@torch.no_grad()
def reliability(grid, *, scale=1.0, batch=24):
    """Relative depth uncertainty (Eq. 3) and mean reprojection error in pixels of every source pixel."""
    sigma, error, count = [], [], []
    for part in torch.arange(len(grid.pose), device=grid.pose.device).split(batch):
        r, root, _, shift, _, rho, _, z, focal, uv = grid.residual(part)
        weight = _robust(r, scale)[1]
        slope = focal * shift[:, :, None, :2] / z - uv * shift[:, :, None, 2:] / z
        slope = torch.einsum("bjkac,bjkc->bjka", root, slope)
        mass = (weight * slope.square().sum(-1)).sum(1)
        used = root.abs().sum((-1, -2)) > 0
        miss = (uv + grid.center.to(uv) - grid.match[part].to(uv)).norm(dim=-1)
        sigma.append(1.0 / (mass.clamp_min(1.0e-20).sqrt() * rho))
        error.append((miss * used).sum(1) / used.sum(1).clamp_min(1))
        count.append(used.sum(1))
    return torch.cat(sigma), torch.cat(error), torch.cat(count)

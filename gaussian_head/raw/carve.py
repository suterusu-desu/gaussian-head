"""Visual hull of the photographed subject, carved from its mattes.

The silhouettes of calibrated views bound the space the subject can fill
(Laurentini 1994). A voxel falls once enough views show backdrop there, so one
bad matte or a strand that a few frames miss does not cut anything away.

A bust has no lower end of its own: the photographs stop at a cut through the
neck, and separate takes cut it differently. Backdrop under that cut is
therefore no evidence against tissue that another take shows.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

OUTSIDE, BELOW_CUT, SUBJECT = 0, 1, 2


def matte_coverage(mattes, photos, ids, background, device="cuda"):
    """Coverage of every pixel of the views `ids` as uint8 (N, H, W).

    RGB mattes over a dark plate hold no alpha. The paired photograph restores it.
    """
    if mattes.shape[-1] == 4:
        return torch.as_tensor(np.array(mattes[ids][..., 3]), device=device)
    from ..volumetric.train.backing import PhotographicBacking

    pair = PhotographicBacking(photos, mattes.shape, ids, device)
    plate = torch.as_tensor(background, dtype=torch.float32, device=device)
    result = []
    for j in ids:
        target = torch.as_tensor(np.array(mattes[j]), device=device).float() / 255.0
        coverage = pair.matte(j, target, plate)[0][..., 0]
        result.append((coverage * 255.0).round().to(torch.uint8))
    return torch.stack(result)


def below_cut(subject, *, jump=6):
    """Backdrop under the edge where the picture cuts the neck off.

    The lowest subject pixel of each column follows the cut from tip to tip. At
    the sides of the neck and under the chin it leaps, which ends the trace. A
    sixtieth of the picture around it is uncertain too, since the tips also differ.
    """
    rows = len(subject)
    reach = max(1, round(rows / 60))
    lowest = np.where(subject.any(0), rows - 1 - subject[::-1].argmax(0), -1)
    if lowest.max() < 0:
        return np.zeros_like(subject)
    start = int(lowest.argmax())
    leaps = np.flatnonzero(np.abs(np.diff(lowest)) > jump)
    left = leaps[leaps < start].max(initial=-1) + 1
    right = leaps[leaps >= start].min(initial=subject.shape[1] - 1)
    under = np.zeros(subject.shape, np.uint8)
    under[:, left : right + 1] = (
        np.arange(rows)[:, None] > lowest[None, left : right + 1]
    )
    wide = cv2.dilate(under, np.ones((2 * reach + 1,) * 2, np.uint8))
    return (wide > 0) & ~subject


def _box(W, K, size):
    """Center and half width of the space that all cameras look at."""
    axis = W[:, 2, :3]
    center = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])
    off = np.eye(3) - axis[:, :, None] * axis[:, None]
    focus = np.linalg.lstsq(off.sum(0), np.einsum("nij,nj->i", off, center), None)[0]
    distance = np.linalg.norm(center - focus, axis=1)
    half = np.median(distance * max(size) / 2 / K[:, 0, 0])
    return focus, 1.1 * half, np.median(K[:, 0, 0] / distance)


class Hull:
    """A voxel grid that knows how far any point lies outside the subject."""

    def __init__(self, state, origin, voxel):
        self.state, self.origin, self.voxel = state, origin, voxel
        away = distance_transform_edt((state != SUBJECT).cpu().numpy()) * voxel
        self.away = torch.as_tensor(away, dtype=torch.float32, device=state.device)

    @torch.no_grad()
    def distance(self, x):
        """Millimetres from the hull, interpolated between voxels. Zero inside."""
        size = x.new_tensor(self.state.shape)
        spot = (x - self.origin.to(x)) / self.voxel * (2.0 / size) - 1.0
        beyond = ((spot.abs() - 1.0).clamp_min(0.0) * size * 0.5 * self.voxel).norm(
            dim=1
        )
        found = F.grid_sample(
            self.away[None, None],
            spot.flip(1)[None, None, None].to(self.away),
            padding_mode="border",
            align_corners=False,
        )
        return found[0, 0, 0, 0].to(x) + beyond

    def surface(self):
        """Voxels next to space that the views saw through, with outward normals.

        The flat end under the cut belongs to no surface of the subject.
        """
        inside = F.pad(self.state == SUBJECT, (1,) * 6)
        empty = F.pad(self.state == OUTSIDE, (1,) * 6)
        open_side = torch.zeros_like(inside)
        for axis in range(3):
            for step in (-1, 1):
                open_side |= empty.roll(step, axis)
        cell = (inside & open_side).nonzero() - 1
        solid = (self.state != OUTSIDE)[None, None].float()
        for _ in range(2):
            solid = F.avg_pool3d(solid, 5, 1, 2)
        solid = F.pad(solid, (1,) * 6, mode="replicate")[0, 0]
        i, j, k = (cell + 1).T
        slope = torch.stack(
            (
                solid[i - 1, j, k] - solid[i + 1, j, k],
                solid[i, j - 1, k] - solid[i, j + 1, k],
                solid[i, j, k - 1] - solid[i, j, k + 1],
            ),
            1,
        )
        normal = F.normalize(slope, dim=1)
        # The grid keeps every voxel a silhouette touches, half a voxel too many.
        points = self.origin + (cell + 0.5) * self.voxel - 0.5 * self.voxel * normal
        return points, normal


@torch.no_grad()
def carve(
    coverage,
    W,
    K,
    takes=None,
    *,
    voxel=1.5,
    clear=0.1,
    share=0.12,
    least=2,
    chunk=2_000_000,
):
    """Carve the hull from coverage (N, H, W), with the take of each view in `takes`.

    A voxel falls when more than `share` of the views that see it, and more than
    `least`, find less than `clear` coverage around it. Every take must agree,
    except about backdrop under the cut, where one complete take is enough.
    """
    device = coverage.device
    count, h, w = coverage.shape
    W, K = np.asarray(W, np.float64), np.asarray(K, np.float64)
    takes = np.zeros(count, int) if takes is None else np.asarray(takes)
    _, takes = np.unique(takes, return_inverse=True)
    size_of = torch.as_tensor(np.bincount(takes), device=device)
    focus, half, scale = _box(W, K, (h, w))
    side = math.ceil(2 * half / voxel)
    origin = torch.as_tensor(focus - 0.5 * side * voxel, dtype=torch.float32).to(device)

    # A pixel speaks for the voxels whose footprint reaches it.
    margin = math.ceil(0.5 * voxel * scale) + 1
    label = torch.empty((count, h * w), dtype=torch.uint8, device=device)
    for j in range(count):
        near = F.max_pool2d(
            coverage[j][None].float() / 255.0, 2 * margin + 1, 1, margin
        )
        subject = (near[0] >= clear).cpu().numpy()
        mark = np.where(subject, SUBJECT, np.where(below_cut(subject), BELOW_CUT, 0))
        label[j] = torch.as_tensor(mark.reshape(-1).astype(np.uint8), device=device)

    project = torch.as_tensor(K @ W[:, :3], dtype=torch.float32, device=device)
    member = torch.as_tensor(takes, device=device)
    # Neighboring frames say the same. Jumping around the orbit empties the box early.
    order = np.argsort((np.arange(count) * 0.6180339887) % 1.0)
    order = torch.as_tensor(order, device=device)
    state = torch.zeros(side**3, dtype=torch.uint8, device=device)
    for start in range(0, side**3, chunk):
        ids = torch.arange(start, min(start + chunk, side**3), device=device)
        cell = torch.stack((ids // side**2, ids // side % side, ids % side), 1)
        x = origin + (cell + 0.5) * voxel
        # Votes for backdrop outside the cut, then for any backdrop and all views, per take.
        clean = ids.new_zeros(len(ids), dtype=torch.int32)
        empty = ids.new_zeros((len(ids), len(size_of)), dtype=torch.int32)
        seen = torch.zeros_like(empty)
        for views in order.split(8):
            P = project[views]
            p = torch.einsum("vij,nj->vni", P[:, :, :3], x) + P[:, None, :, 3]
            uv = (p[..., :2] / p[..., 2:].clamp_min(1.0e-6)).floor().long()
            hit = (uv >= 0).all(-1) & (uv[..., 0] < w) & (uv[..., 1] < h)
            hit &= p[..., 2] > 0
            pixel = uv[..., 1].clamp(0, h - 1) * w + uv[..., 0].clamp(0, w - 1)
            mark = label[views].gather(1, pixel)
            clean += (hit & (mark == OUTSIDE)).sum(0)
            for take in range(len(size_of)):
                own = hit & (member[views] == take)[:, None]
                empty[:, take] += (own & (mark != SUBJECT)).sum(0)
                seen[:, take] += own.sum(0)
            keep = clean <= max(least, share * count)
            if keep.float().mean() < 0.7:
                ids, x, clean = ids[keep], x[keep], clean[keep]
                empty, seen = empty[keep], seen[keep]
        # Outside the frame of the views that would refute it, a voxel proves nothing.
        framed = seen >= 0.9 * size_of
        whole = (framed & (empty <= (share * seen).clamp_min(least))).any(1)
        solid = clean <= (share * seen.sum(1)).clamp_min(least)
        solid &= framed.any(1)
        state[ids[solid]] = BELOW_CUT
        state[ids[solid & whole]] = SUBJECT
    state = state.view(side, side, side)
    if not (state == SUBJECT).any():
        raise ValueError("No space agrees with the mattes, check cameras and units")
    return Hull(state, origin, voxel)


def _look(x, W, K):
    """Pixel position and depth of points in one camera."""
    p = x @ W[:3, :3].T + W[:3, 3]
    return (p @ K.T)[:, :2] / p[:, 2:].clamp_min(1.0e-6), p[:, 2]


class _Front:
    """Coarse depth of the nearest surface points in one view."""

    def __init__(self, solid, W, K, size, voxel):
        uv, z = _look(solid, W, K)
        # A tile is wide enough to hold a point wherever there is surface.
        self.tile = max(1, math.ceil(1.5 * voxel * float(K[0, 0] / z.median())))
        self.shape = [n // self.tile + 1 for n in size]
        self.depth = torch.full((math.prod(self.shape),), math.inf, device=z.device)
        self.depth.scatter_reduce_(0, self.index(uv), z, "amin")

    def index(self, uv):
        u, v = (uv / self.tile).long().unbind(1)
        return v.clamp(0, self.shape[0] - 1) * self.shape[1] + u.clamp(
            0, self.shape[1] - 1
        )

    def shows(self, uv, z, slack):
        return z < self.depth[self.index(uv)] + slack


@torch.no_grad()
def paint(x, normal, solid, images, coverage, W, K, voxel, *, best=3):
    """Color of surface points from the views that face them, and how far views disagree.

    `solid` holds the points of the whole surface, which hide each other. Returns
    colors in [0, 1], their spread over all facing views, and the points seen at all.
    """
    device = x.device
    count, h, w = coverage.shape
    W = torch.as_tensor(np.asarray(W), dtype=torch.float32, device=device)
    K = torch.as_tensor(np.asarray(K), dtype=torch.float32, device=device)
    top = x.new_zeros((len(x), best))
    shade = x.new_zeros((len(x), best, 3))
    total = x.new_zeros((len(x), 7))
    for j in range(count):
        front = _Front(solid, W[j], K[j], (h, w), voxel)
        uv, z = _look(x, W[j], K[j])
        eye = -W[j, :3, :3].T @ W[j, :3, 3]
        facing = (F.normalize(eye - x, dim=1) * normal).sum(1)
        u, v = uv.floor().long().unbind(1)
        ok = (u >= 0) & (v >= 0) & (u < w) & (v < h) & (facing > 0.3)
        ok &= front.shows(uv, z, 3.0 * voxel)
        u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
        ok &= coverage[j][v, u] > 242
        image = torch.as_tensor(np.array(images[j]), device=device)
        color = image[v, u].float() / 255.0
        weight = torch.where(ok, facing, 0.0)
        total += weight[:, None] * torch.cat(
            (torch.ones_like(color[:, :1]), color, color.square()), 1
        )
        weakest = top.argmin(1, keepdim=True)
        better = weight > top.gather(1, weakest)[:, 0]
        row = better.nonzero()[:, 0]
        top[row, weakest[row, 0]] = weight[row]
        shade[row, weakest[row, 0]] = color[row]
    mass = total[:, :1].clamp_min(1.0e-6)
    spread = (total[:, 4:] / mass - (total[:, 1:4] / mass).square()).clamp_min(0.0)
    color = (top[..., None] * shade).sum(1) / top.sum(1, keepdim=True).clamp_min(1.0e-6)
    return color, spread.mean(1).sqrt(), total[:, 0] > 0


def seed(hull, points, colors, images, coverage, W, K, *, gap=4.0, disagree=0.2):
    """Drop sparse points outside the hull and cover its surface where they are thin.

    Over a hollow the hull hangs in front of the skin, and each view paints it with
    something else. Those points are left out (Kutulakos and Seitz 2000).
    """
    device = hull.away.device
    x = torch.as_tensor(points, dtype=torch.float32, device=device)
    kept = (hull.distance(x) <= hull.voxel).cpu().numpy()
    solid, normal = hull.surface()
    far = cKDTree(points[kept]).query(solid.cpu().numpy())[0] > gap
    # One point in every other voxel is as dense as the sparse cloud on skin.
    cell = ((solid - hull.origin) / (2.0 * hull.voxel)).long().cpu().numpy()
    _, first = np.unique(cell[far], axis=0, return_index=True)
    pick = torch.as_tensor(np.flatnonzero(far)[first], device=device)
    color, spread, visible = paint(
        solid[pick], normal[pick], solid, images, coverage, W, K, hull.voxel
    )
    good = visible & (spread < disagree)
    print(
        f"Hull keeps {kept.sum()} of {len(points)} sparse points and adds "
        f"{int(good.sum())} of {len(pick)} on bare surface",
        flush=True,
    )
    color = (color[good] * 255.0).round().to(torch.uint8).cpu().numpy()
    return (
        np.concatenate((points[kept], solid[pick][good].cpu().numpy())),
        np.concatenate((colors[kept], color)),
    )

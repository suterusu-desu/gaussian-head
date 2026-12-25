"""Lamps, the studio, and how much of their light arrives at each splat.

Occlusion is read from the splats themselves, seen from the lamp. Tissue is opaque,
so one map holds the depth of its first surface. Hair lets part of the light pass,
so a second map holds its opacity in slices of depth. Triangles of the mesh, sunk
below the skin, close the holes between splats. All of it depends on geometry only,
never on power, so adding two lights adds their pictures exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

SLICES = 32
FAR = 3000.0


@dataclass
class Rays:
    """What K light samples deliver to N points. A leading size of 1 means shared."""

    toward: torch.Tensor  # (N, K, 3) unit direction to the light
    power: torch.Tensor  # (N, K, 3) irradiance on a surface that faces it
    spread: torch.Tensor  # (K,) angular radius
    shade: torch.Tensor  # (N, K) share that passes everything in front
    veil: torch.Tensor  # (N, K) share that passes the hair in front of the skin
    depth: torch.Tensor  # (N, K) mm behind the first skin on the way

    def __getitem__(self, ids):
        pick = lambda t: t if len(t) == 1 else t[ids]
        return Rays(
            **{
                f.name: self.spread
                if f.name == "spread"
                else pick(getattr(self, f.name))
                for f in fields(self)
            }
        )


@dataclass(frozen=True)
class Lamp:
    """A round lamp. `power` is the irradiance it gives a facing surface at the center.

    A distant lamp keeps its power and direction over the whole head. A near one
    falls off with the square of the distance.
    """

    toward: tuple[float, float, float]  # from the center of the head, any length
    power: tuple[float, float, float]
    radius: float = 0.0  # mm for a near lamp, radians for a distant one
    distance: float | None = None  # mm, or None for a distant lamp
    samples: int = 1

    def points(self, center):
        """Sample positions spread evenly over the disk, and the radius of each."""
        axis = F.normalize(torch.tensor(self.toward, dtype=torch.float32), dim=0)
        side = torch.eye(3)[int(axis.abs().argmin())]
        u = F.normalize(torch.linalg.cross(axis, side), dim=0)
        v = torch.linalg.cross(axis, u)
        reach = FAR if self.distance is None else self.distance
        size = self.radius * (FAR if self.distance is None else 1.0)
        k = torch.arange(self.samples) + 0.5
        r = size * (k / self.samples).sqrt() * (self.samples > 1)
        turn = k * math.pi * (3.0 - math.sqrt(5.0))
        at = (
            axis * reach + (r * turn.cos())[:, None] * u + (r * turn.sin())[:, None] * v
        )
        spread = torch.full((self.samples,), size / math.sqrt(self.samples) / reach)
        return at.to(center) + center, spread.to(center)


def equal_directions(count):
    """Directions that share the sphere evenly (Fibonacci lattice)."""
    k = torch.arange(count) + 0.5
    z, turn = 1.0 - 2.0 * k / count, k * math.pi * (3.0 - math.sqrt(5.0))
    r = (1.0 - z.square()).sqrt()
    return torch.stack((r * turn.cos(), r * turn.sin(), z), 1)


class Studio(torch.nn.Module):
    """The light of the capture: a coarse positive map and a few small lamps.

    `frame` says what the light is fixed to. "head": it keeps its direction in the
    capture space of the head while the camera moves. "camera": it keeps its
    direction in the picture, as if the head turned in front of a fixed studio.
    Clips share the light up to one gain per color. The first clip has gain one.
    """

    def __init__(self, frame, cells, gains, lamps=None, directions=None, widths=None):
        super().__init__()
        if frame not in ("head", "camera"):
            raise ValueError(
                "The studio light is fixed either to the head or the camera"
            )
        self.frame = frame
        none = cells.new_zeros
        keep = torch.nn.Parameter
        self.cells = keep(cells)  # (cells, 3) log radiance
        self.gains = keep(gains)  # (clips - 1, 3) log
        self.lamps = keep(none(0, 3) if lamps is None else lamps)  # log power
        self.directions = keep(none(0, 3) if directions is None else directions)
        self.widths = keep(none(0) if widths is None else widths)  # log radians
        grid = equal_directions(len(cells)).to(cells)
        self.register_buffer("grid", grid)
        # Neighboring cells, for a smooth light.
        self.register_buffer("near", (grid @ grid.T).topk(7, dim=1).indices[:, 1:])

    @classmethod
    def even(cls, frame, clips, cells=128, device="cpu"):
        gains = torch.zeros(clips - 1, 3, device=device)
        return cls(frame, torch.zeros(cells, 3, device=device), gains)

    def arrays(self):
        return dict(self.named_parameters())

    @property
    def cell_radius(self):
        return math.acos(1.0 - 2.0 / len(self.grid))

    def blend(self, directions):
        """Weights of the map cells around each direction."""
        sharp = 4.0 / self.cell_radius**2
        return torch.softmax(sharp * (directions @ self.grid.T), dim=1)

    @torch.no_grad()
    def focus(self, count):
        """Put small lamps on the brightest separate spots of the map.

        The map is too coarse for a sharp catchlight in the eye.
        """
        mean = self.cells.mean(1)
        peak = mean > mean[self.near].amax(1)
        pick = torch.where(peak, mean, mean - 1e3).topk(count).indices
        power = self.cells[pick] + math.log(0.25 * 4.0 * math.pi / len(self.grid))
        self.cells[pick] += math.log(0.75)
        self.lamps = torch.nn.Parameter(power)
        self.directions = torch.nn.Parameter(self.grid[pick].clone())
        self.widths = torch.nn.Parameter(self.grid.new_full((count,), math.log(0.08)))

    @torch.no_grad()
    def dim(self, factor):
        """Divide the power of the whole light."""
        self.cells -= math.log(float(factor))
        self.lamps -= math.log(float(factor))

    def rays(self, seen, clip, W):
        """Light of one clip at points with known visibility of every map cell.

        `seen` is measured in the head frame. A light fixed to the camera is turned
        there by the rotation of the view `W`.
        """
        eye = torch.eye(3).to(self.grid)
        turn = eye if self.frame == "head" else W[:3, :3]
        gain = self.gains[clip - 1].exp() if clip else 1.0
        radiance = self.cells.exp() * gain
        if self.frame == "camera":
            radiance = self.blend(self.grid @ turn.T) @ radiance
        toward, power = self.grid, radiance * (4.0 * math.pi / len(self.grid))
        spread = toward.new_full((len(toward),), 1.2 * self.cell_radius)
        known = [seen.shade, seen.veil, seen.depth]
        if len(self.directions):
            small = F.normalize(self.directions, dim=-1) @ turn
            weight = self.blend(small)
            toward = torch.cat((toward, small))
            power = torch.cat((power, self.lamps.exp() * gain))
            spread = torch.cat((spread, self.widths.exp()))
            known = [torch.cat((s, s @ weight.T), 1) for s in known]
        return Rays(toward[None], power[None], spread, *known)


@dataclass
class Visibility:
    """Shade, veil and depth of N points for every cell of the studio map."""

    shade: torch.Tensor
    veil: torch.Tensor
    depth: torch.Tensor

    def __getitem__(self, ids):
        return Visibility(*(getattr(self, f.name)[ids].float() for f in fields(self)))


def look_at(position, center, radius, size):
    """A camera at the lamp that just contains the ball around the head."""
    away = center - position
    distance = float(away.norm())
    if distance <= 1.05 * radius:
        raise ValueError("The lamp stands inside the head")
    z = away / distance
    side = torch.eye(3).to(z)[int(z.abs().argmin())]
    x = F.normalize(torch.linalg.cross(side, z), dim=0)
    R = torch.stack((x, torch.linalg.cross(z, x), z))
    W = torch.eye(4).to(z)
    W[:3, :3], W[:3, 3] = R, -R @ position
    f = 0.49 * size * math.sqrt(distance**2 - radius**2) / radius
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]]).to(z)
    return W, K


def place(points, W, K, size):
    """Position in the map as grid_sample wants it, and depth along the lamp axis."""
    p = points @ W[:3, :3].T + W[:3, 3]
    uv = p[:, :2] / p[:, 2:].clamp_min(1.0) * K[0, 0] + K[:2, 2]
    return uv * (2.0 / size) - 1.0, p[:, 2]


def lookup(image, grid, mode="bilinear"):
    """Samples (N, C) of an (H, W, C) map."""
    image = image.permute(2, 0, 1)[None]
    found = F.grid_sample(image, grid[None, None], mode, align_corners=False)
    return found[0, :, 0].T


@torch.no_grad()
def cast(pose, position, rasterize, *, size=768, lift=1.5, bias=1.0):
    """Shade, veil and depth of every splat for one point of light.

    A splat asks for the light at a spot `lift` mm above the visible surface, twice
    that where the light grazes the skin, and ignores what lies less than `bias` mm
    in front, so a skin of overlapping splats does not shade itself.
    """
    W, K = look_at(position, pose.center, pose.radius, size)
    middle = float((pose.center - position).norm())
    x, q, s, o, flesh = pose.occluders()
    z = place(x, W, K, size)[1] - middle
    solid = [t[flesh] for t in (x, q, s, o)]
    level = z[flesh][:, None]
    front, cover = rasterize(*solid, torch.cat((level, level**2), 1), W, K, size)
    cover = cover[..., None]
    mean, square = (front / cover.clamp_min(1e-4)).split(1, -1)
    # What blends into one pixel is one layer, lit down to its lower side.
    thick = 1.5 * (square - mean**2).clamp_min(0.0).sqrt()
    front = torch.cat((mean, cover, thick), -1)

    toward = F.normalize(position - pose.x, dim=-1)
    grazing = 1.0 - (toward * pose.normal).sum(1, keepdim=True).clamp(0.0, 1.0) ** 2
    height = lift * (1.0 + grazing.sqrt())
    height = height if pose.rise is None else height + pose.rise[:, None]
    above = torch.where(pose.hair[:, None], lift * toward, height * pose.normal)
    at, level = place(pose.x + above, W, K, size)
    level = level - middle - bias
    deep, share = torch.zeros_like(level), torch.zeros_like(level)
    shade = torch.ones_like(level)
    for shift in ((-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)):
        # Compare depths before averaging. A mean depth at an edge fits neither side.
        found = lookup(front, at + at.new_tensor(shift) * 2.0 / size, "nearest")
        behind = level - found[:, 0] - found[:, 2]
        blocked = (0.5 * behind + 0.5).clamp(0.0, 1.0)
        shade = shade - 0.25 * found[:, 1] * blocked
        deep, share = deep + found[:, 1] * (level - found[:, 0]), share + found[:, 1]
    # Undo the lift and the bias for the way inside the tissue.
    below = place(pose.x, W, K, size)[1] - middle - level
    deep = (deep / share.clamp_min(1e-3) + below).clamp_min(0.0)
    if not pose.hair.any():
        return shade, torch.ones_like(shade), deep

    edge = torch.linspace(-pose.radius, pose.radius, SLICES + 1).to(x)
    slices = F.one_hot(torch.bucketize(z, edge[1:-1]), SLICES).to(x)
    slices = rasterize(x, q, s, o, slices * ~flesh[:, None], W, K, size)[0]
    found = lookup(slices, at)
    part = (level[:, None] - edge[:-1]) / (edge[1] - edge[0])
    veil = 1.0 - (found * part.clamp(0.0, 1.0)).sum(1)
    return shade * veil, 1.0 - found.sum(1), deep


@torch.no_grad()
def lamp_rays(lamp, pose, rasterize, *, size=768):
    """Rays of one lamp at every splat of a pose."""
    at, spread = lamp.points(pose.center)
    seen = [
        torch.stack(v, 1)
        for v in zip(*(cast(pose, p, rasterize, size=size) for p in at))
    ]
    power = torch.tensor(lamp.power, dtype=torch.float32).to(pose.x) / len(at)
    if lamp.distance is None:
        toward = F.normalize(at - pose.center, dim=-1)[None]
        return Rays(toward, power.expand(1, len(at), 3), spread, *seen)
    ray = at[None] - pose.x[:, None]
    square = ray.square().sum(-1, keepdim=True)
    return Rays(ray / square.sqrt(), power * lamp.distance**2 / square, spread, *seen)


@torch.no_grad()
def studio_visibility(pose, grid, rasterize, *, size=320):
    """What each splat sees of every cell of the studio map."""
    seen = [cast(pose, pose.center + FAR * d, rasterize, size=size) for d in grid]
    # Half precision keeps four poses of half a million splats within a few GB.
    return Visibility(*(torch.stack(v, 1).half() for v in zip(*seen)))

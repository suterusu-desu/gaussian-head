"""Pictures of a posed head under any light, blended in linear light."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from ..base_rig import rotmat_to_quat
from ..raster import project
from .frames import bend
from .material import Channels
from .shading import shade


@dataclass
class Pose:
    """Splats of one expression, their frames, and a coarse solid under the skin."""

    x: torch.Tensor
    q: torch.Tensor
    s: torch.Tensor
    o: torch.Tensor
    frame: torch.Tensor  # (N, 3, 3) tangent, bitangent, normal
    axis: torch.Tensor  # (N, 3) direction of a strand
    hair: torch.Tensor
    normal: torch.Tensor  # (N, 3) shading normal
    center: torch.Tensor
    radius: float
    core: tuple = ()  # x, q, s, o of disks that only cast shadow
    rise: torch.Tensor | None = None  # mm from a splat up to the visible surface

    def bent(self, offset):
        return replace(self, normal=bend(self.frame, offset))

    def occluders(self):
        parts = [self.x, self.q, self.s, self.o]
        flesh = ~self.hair
        if self.core:
            parts = [torch.cat(p) for p in zip(parts, self.core, strict=True)]
            flesh = torch.cat((flesh, flesh.new_ones(len(self.core[0]))))
        return (*parts, flesh)


def flat_turn(normals):
    """Rotations that lay the first two axes of a splat across each normal."""
    side = torch.eye(3).to(normals)[normals.abs().argmin(1)]
    x = F.normalize(torch.linalg.cross(side, normals), dim=-1)
    turn = torch.stack((x, torch.linalg.cross(normals, x), normals), -1)
    return rotmat_to_quat(turn)


def core_disks(vertices, faces, normals, depth=3.0):
    """Opaque disks over mesh triangles, `depth` mm below them."""
    a, b, c = vertices[faces].unbind(1)
    n = F.normalize(normals[faces].sum(1), dim=-1)
    middle = (a + b + c) / 3.0
    if torch.is_tensor(depth):
        depth = depth[:, None]
    size = torch.stack([(v - middle).norm(dim=1) for v in (a, b, c)]).amax(0) * 0.7
    scales = torch.stack((size, size, torch.full_like(size, 0.05)), 1)
    return middle - depth * n, flat_turn(n), scales, torch.full_like(size, 0.99)


def rasterize(x, q, s, o, features, W, K, size):
    """Splat any number of channels. Returns their sums and the coverage."""
    black = features.new_zeros(3)
    first, extra = features[:, :3], features[:, 3:]
    missing = 3 - first.shape[1]
    if missing > 0:
        first = F.pad(first, (0, missing))
    extra = extra if extra.shape[1] else None
    rgb, alpha, more, _ = project(x, q, s, o, first, W, K, black, size, extra=extra)
    image = rgb if extra is None else torch.cat((rgb, more), -1)
    return image[..., : features.shape[1]], alpha[..., 0]


def colors_seen(x, q, s, o, pictures, draw=rasterize):
    """Mean color of the pictures where each splat shows, and its share in pixels.

    `pictures` holds square images with their cameras (image, W, K). The derivative
    of a rendered value by the value of one splat is the weight of that splat there.
    """
    total = x.new_zeros(len(x), 4)
    for image, W, K in pictures:
        value = x.new_zeros(len(x), 4).requires_grad_()
        with torch.enable_grad():
            drawn = draw(x, q, s, o, value, W, K, len(image))[0]
            target = F.pad(image, (0, 1), value=1.0)
            total += torch.autograd.grad((drawn * target).sum(), value)[0]
    return total[:, :3] / total[:, 3:].clamp_min(1e-6), total[:, 3]


def decode(image):
    """sRGB to linear light."""
    return torch.where(
        image <= 0.04045,
        image / 12.92,
        ((image.clamp_min(0.04) + 0.055) / 1.055) ** 2.4,
    )


def encode(light, exposure=1.0):
    """Linear light to sRGB. Not clipped, so that training still sees an overshoot."""
    light = light * exposure
    curve = 1.055 * light.clamp_min(0.003) ** (1 / 2.4) - 0.055
    return torch.where(light <= 0.0031308, 12.92 * light, curve)


def views(pose, W):
    camera = -(W[:3, :3].T @ W[:3, 3])
    return F.normalize(camera - pose.x, dim=-1)


def picture(
    pose, channels, lights, W, K, background, size=720, *, draw=rasterize, add=None
):
    """Linear picture and coverage with every splat shaded at its center.

    `background` is linear and does not react to the lamps. `add` is radiance that
    does not come from the material, used for the studio residual.
    """
    color = pose.x.new_zeros(len(pose.x), 3)
    for light in lights:
        color = color + shade(channels, pose.normal, pose.axis, views(pose, W), light)
    if add is not None:
        color = color + add
    image, alpha = draw(pose.x, pose.q, pose.s, pose.o, color, W, K, size)
    return image + (1.0 - alpha[..., None]) * background, alpha


def deferred(pose, channels, lights, W, K, background, size=720, *, draw=rasterize):
    """The same picture with the skin shaded once per pixel, for comparison.

    Channels, normal and occlusion are blended first and shaded after. Hair keeps
    one shade per splat, since many strands with different axes share a pixel.
    """
    c, flesh = channels, (~pose.hair).to(pose.x)[:, None]
    hair = pose.x.new_zeros(len(pose.x), 3)
    for light in lights:
        hair = hair + shade(c, pose.normal, pose.axis, views(pose, W), light)
    bare = torch.stack((c.roughness, c.specular, c.coat, c.coat_roughness), 1)
    seen = [torch.stack((r.shade, r.veil, r.depth), 2) for r in lights]
    stack = torch.cat((pose.x, pose.normal, c.albedo, c.scatter, bare), 1)
    stack = torch.cat((stack, *(t.flatten(1) for t in seen)), 1) * flesh
    stack = torch.cat((hair * (1 - flesh), flesh, stack), 1)
    image, alpha = draw(pose.x, pose.q, pose.s, pose.o, stack, W, K, size)
    rgb, mass, rest = image[..., :3], image[..., 3], image[..., 4:]
    use = mass > 1e-3
    p = (rest[use] / mass[use][:, None]).split((3, 3, 3, 3, 4, rest.shape[-1] - 16), 1)
    at = replace(pose, x=p[0], normal=F.normalize(p[1], dim=-1))
    m = Channels(p[2], *p[4].unbind(1), p[3], p[0][:, :2] * 0, p[0][:, 0] > 1e9)
    light_at, start = p[0].new_zeros(len(p[0]), 3), 0
    for light in lights:
        k = 3 * light.shade.shape[1]
        s, v, d = p[5][:, start : start + k].reshape(len(p[0]), -1, 3).unbind(2)
        start += k
        ray = replace(light, shade=s, veil=v, depth=d)
        if len(light.toward) > 1:
            raise ValueError("Shading per pixel is only offered for distant lamps")
        light_at = light_at + shade(m, at.normal, at.normal, views(at, W), ray)
    rgb = rgb.index_put(
        torch.nonzero(use, as_tuple=True),
        light_at * mass[use][:, None],
        accumulate=True,
    )
    return rgb + (1.0 - alpha[..., None]) * background, alpha

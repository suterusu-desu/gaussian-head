# SPDX-License-Identifier: MIT
"""Bind the measured material response to both the Gaussian volume and the GNM skin."""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import map_coordinates

from .base_rig import (
    PART_LASH,
    PART_LID_LOWER,
    PART_LID_UPPER,
    PART_SKIN,
    SCLERA_SIDE_INDICES,
)


def ease(t):
    v = t.clip(0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def contact(points):
    x, y, _ = points.T
    return ease((y + 12.5) / 7.0) * ease((21.5 - y) / 12.0) * ease((abs(x) - 5.0) / 8.0)


def motion(data, points):
    """Return basis translations in mm plus a rotation in radians per gesture."""
    eyes = data["eyes"] - data["eyes"].mean(0)
    x, y, z = points.T
    b = abs(x)
    side = (x < 0).astype(int)
    dx, dy, _ = (points - eyes[side]).T
    weight = (
        ease((y + 16.5) / 10.0) * ease((25.5 - y) / 16.0) * ease((59.0 - b) / 12.0) * ease((b - 6.0) / 10.0)
    )
    weight *= ease((23.0 - abs(dx)) / 10.0)
    # Rotate the margins about the fitted globe. The same smooth transition
    # applies to tissue, lid rows and lashes near the contact line.
    lower = ease((dy + 2.5 - 0.006 * dx**2) / 5.7)
    blend = np.stack([1.0 - lower, lower], axis=1)
    lift, press = data["lids"][:, side]
    portion = np.array([0.19, 0.06], "f")
    arc = np.stack(
        [
            (lift * blend * portion).sum(1),
            (press * blend).sum(1),
            (lift * blend * (1.0 - portion)).sum(1) / 0.69,
        ],
        axis=1,
    )
    angle = (arc * weight[:, None] / 13.0).clip(-0.28, 0.28)
    delta = np.zeros((len(points), 3, 4), "f")
    delta[..., 3] = angle
    where = np.stack([y + 90.0, x + 80.0])
    # Taper before the roots. A tensioned hairstyle is a separate observation.
    mask = ease((y + 51.5) / 12.0) * ease((-y - 5.0) / 3.0)
    if int(data["version"]) == 2:
        # The observed cheek translation takes over from the lower margin.
        # Do not make the same site follow both mechanisms at full amplitude.
        cheek = ease((y - 1.3) / 10.3) * ease((37.0 - y) / 9.0)
        mask += ease((y - 4.0) / 8.0) * ease((37.0 - y) / 9.0)
        delta[:, :2, 3] *= 1.0 - 0.88 * cheek[:, None]
    for gesture, field in enumerate(data["motion"]):
        for j in range(3):
            delta[:, gesture, j] += mask * map_coordinates(field[..., j], where, order=1, mode="constant")
    return delta * ease((19.0 - z) / 16.0)[:, None, None]


def bind(data, pos, mask, gradients):
    """Evaluate once in neutral. No camera or source frame is consulted during playback."""
    local = pos - data["eyes"].mean(0)
    x, y, z = local.T
    extended = int(data["version"]) == 2
    end = 37.0 if extended else 26.0
    ids = np.flatnonzero(mask & (y > -52.0) & (y < end) & (abs(x) < 63.0) & (z < 19.0))
    points = local[ids]
    change = motion(data, points)
    keep = np.max(abs(change), axis=(1, 2)) > 1.0e-5
    if gradients:
        where = np.stack([(points[:, 1] + 84.0) * 2.0, (points[:, 0] + 75.0) * 2.0])
        contrast = np.stack(
            [map_coordinates(layer, where, order=3, mode="constant") for layer in data["irradiance"]], axis=1
        )
        # Account for partial visibility of the changing layer through neutral
        # skin. Limit the log change even at cubic interpolation overshoots.
        if not extended:
            contrast *= np.where(contrast < 0.0, [1.73, 1.59], [1.49, 1.20])
        np.clip(contrast, -0.81 if extended else -0.75, 0.48, out=contrast)
        contrast *= ease((19.0 - points[:, 2]) / 14.0)[:, None]
        keep |= np.max(abs(contrast), axis=1) > 0.001
    if not keep.any():
        raise ValueError("No compatible upper-face material sites")
    ids, points, change = ids[keep], points[keep], change[keep]
    frac = ((points[:, 0] + 14.0) / 28.0).clip(0.0, 1.0)
    side = (points[:, 0] < 0).astype(int)
    lever = pos[ids, 1:] - data["eyes"][side, 1:]
    data_out = {
        "ids": ids,
        "left": ease(frac)[:, None],
        "seal": contact(points)[:, None],
        "shift": change,
        "lever": lever,
    }
    if gradients:
        # Symmetric difference over a 1.6 mm neighbourhood. Filtered at the
        # same material scale as the optical trajectories.
        def derivative(fn):
            return (
                np.stack([fn(points + r) - fn(points - r) for r in np.eye(3, dtype="f") * 0.8], axis=-1) / 1.6
            )

        gradient = derivative(lambda p: motion(data, p))
        data_out.update(
            detail=contrast[keep],
            slope=gradient,
            blend_dx=(6.0 * frac * (1.0 - frac) / 28.0)[:, None],
            seal_grad=derivative(contact),
        )
    return data_out


class Sites:
    def __init__(self, arrays, device, independent=False):
        self.independent = independent
        for name, v in arrays.items():
            setattr(
                self,
                name,
                torch.as_tensor(v, dtype=torch.long if name == "ids" else torch.float32, device=device),
            )
        self.eye = torch.eye(3, device=device, dtype=torch.float32)

    def pose(self, values, blink):
        weight = torch.lerp(values[:, 1], values[:, 0], self.left)
        close = torch.lerp(blink[1], blink[0], self.left)
        opening = 1.0 - self.seal * close
        combined = (weight[..., None] * self.shift).sum(1)
        # Sum angles before exponentiating. Interpolating displaced points
        # would shorten the radius in mid-stroke and during mixed controls.
        # In the extended solve the calibrated translation already tapers
        # toward the aperture. Pin only the rotational contribution on contact.
        # Fading the whole field again can invert compressed rows above the lid.
        moved = combined if self.independent else combined * opening
        angle = combined[:, 3] * opening[:, 0]
        y, z = self.lever.unbind(1)
        sine, cosine = angle.sin(), angle.cos()
        zero = torch.zeros_like(angle)
        turn = torch.stack([zero, (cosine - 1.0) * y - sine * z, sine * y + (cosine - 1.0) * z], 1)
        displacement = moved[:, :3] + turn
        if not hasattr(self, "slope"):
            return displacement
        # Product rule for lateral blending and lid contact, including winks.
        grad = (weight[:, :, None, None] * self.slope).sum(1)
        derivative = self.blend_dx * (values[:, 0] - values[:, 1])
        dx = (derivative[..., None] * self.shift).sum(1)
        grad = grad + dx[:, :, None] * self.eye[0]
        seal = close * self.seal_grad + self.seal * self.blend_dx * (blink[0] - blink[1]) * self.eye[0]
        closed = grad * opening[:, :, None] - combined[:, :, None] * seal[:, None, :]
        tangent = torch.stack([zero, -sine * y - cosine * z, cosine * y - sine * z], 1)
        rot = torch.stack([zero, zero, zero, zero, cosine - 1.0, -sine, zero, sine, cosine - 1.0], 1).view(
            -1, 3, 3
        )
        displacement_grad = grad[:, :3] if self.independent else closed[:, :3]
        grad = rot + displacement_grad + tangent[:, :, None] * closed[:, 3:4]
        # Bound only the symmetric strain. I + grad retains positive determinant
        # even when conflicting unilateral controls are driven to their stops.
        length = (0.5 * (grad + grad.mT)).square().sum((1, 2), keepdim=True)
        jacobian = self.eye + grad * (0.90 * length.clamp_min(0.81).rsqrt())
        # Lift creases form late. The squeeze between the brows follows
        # inward motion almost linearly. No state survives between frames.
        lift = self.detail[:, 0] * weight[:, 0].pow(1.62)
        press = self.detail[:, 1] * weight[:, 1].pow(1.07)
        gain = (lift + press).exp()
        return displacement, jacobian, gain


class Transport:
    def __init__(self, data, signal, x, part, v, groups):
        eyes = np.stack([v[list(SCLERA_SIDE_INDICES[side])].mean(0) for side in ("left", "right")])
        if not np.allclose(eyes, data["eyes"], atol=0.01, rtol=0.0):
            raise ValueError("Upper motion requires the calibrated neutral eye positions")
        movable = np.isin(part, [PART_SKIN, PART_LID_UPPER, PART_LID_LOWER, PART_LASH])
        tissue = (groups["skin_exterior"] | groups["eyelid_keepabove"]) & ~groups["eye_interiors"]
        independent = int(data["version"]) == 2
        self.volume = Sites(bind(data, x, movable, True), signal.device, independent)
        self.cage = Sites(bind(data, v, tissue, False), signal.device, independent)
        self.signal = signal

    def __call__(self, state, vertices):
        brow, wide, blink = self.signal.split(2)
        values = torch.stack([brow.clamp_min(0.0), (-brow).clamp_min(0.0), wide])
        idx = self.volume.ids
        vid = self.cage.ids
        shift, j, light = self.volume.pose(values, blink)
        x, c, alpha, color = state
        x = x.index_copy(0, idx, x[idx] + shift)
        c = c.index_copy(0, idx, j @ c[idx] @ j.mT)
        color = color.index_copy(0, idx, color[idx] * light[:, None])
        vertices = vertices.index_copy(0, vid, vertices[vid] + self.cage.pose(values, blink))
        return (x, c, alpha, color), vertices

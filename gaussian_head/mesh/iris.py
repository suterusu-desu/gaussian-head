"""Optical-frame eye detail from a registered, unpolarized, frontal still.

The photographic rim constrains the iris diameter. Only band-limited stroma
and vessel observations are admitted, never a pupil catchlight, scleral
shading gradient or lash shadow. The eye charts are sampled in physical space.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np

from ._support.optics import iris_rim
from .materials import LUMA, linear
from .projection import project, ramp, sample
from .surface import cornea_axis, unit, wet_markers


def optical_frame(pupil, shell, guide, *, markers=None):
    """Use the posed dome axis and check orientation against the iris.

    The transverse basis is tied to the reference sensor. The rotation and
    translation of the actor thus have no effect on the sampled textures.
    """
    if len(shell) < 12 or len(pupil) < 3:
        raise ValueError("Incomplete ocular markers")
    origin = np.mean(pupil, axis=0)
    ref = np.mean(shell, axis=0)
    delta = shell - ref
    A = np.column_stack((2 * delta, np.ones(len(shell))))
    q, _, rank, _ = np.linalg.lstsq(A, np.sum(delta * delta, axis=1), rcond=None)
    if rank != 4:
        raise ValueError("Degenerate sclera")
    center = q[:3] + ref
    apparent = unit(origin - center)
    axis = apparent if markers is None else cornea_axis(markers)
    if axis @ apparent < 0.9:
        raise ValueError("Pupil and corneal markers disagree")
    down = unit(np.cross(guide, axis))
    right = unit(np.cross(axis, down))
    frame = np.array([right, down, axis])
    if not np.allclose(frame @ frame.T, np.eye(3), atol=1e-5):
        raise ValueError("Reference parallel to gaze")
    return origin, frame


def measure_rim(rgb, projected, separation):
    """Fit with alternative canthus priors and select by inlier support."""
    fits = []
    for scale in (0.39, 0.42, 0.45, 0.48):
        width = np.array([scale * separation / 2, 0])
        try:
            q = iris_rim(rgb, projected - width, projected + width)
        except ValueError:
            continue
        if (
            np.linalg.norm(q["center"] - projected) < 0.55 * q["radius"]
            and q["rms"] < 0.06 * q["radius"]
        ):
            fits.append(q)
    if not fits:
        raise ValueError("Frontal iris rim lacks distributed support")
    return max(fits, key=lambda q: q["support"] / (1 + q["rms"] / 5))


def stroma_hue(rgb, center, radius, pupil, prior):
    """Low-sector pigment ratios with an exposure-independent luminance anchor.

    Trim both tails to reject eyelash occlusion, catchlights and the limbus.
    The oracle supplies overall reflectivity. The photograph can only adjust
    chromaticity inside a bounded log interval.
    """
    theta = np.linspace(0.21, np.pi - 0.21, 160)[:, None]
    rho = np.linspace(max(pupil + 0.09, 0.46), 0.77, 26)[None, :]
    delta = np.stack([np.cos(theta) * rho, np.sin(theta) * rho], axis=2)
    xy = np.asarray(center) + radius * delta.reshape(-1, 2)
    colors = linear(sample(rgb, xy).astype("f4") / 255)
    luma = colors @ LUMA
    a, b = np.percentile(luma, [20, 80])
    good = (luma >= a) & (luma <= b) & (luma > 0.001) & (luma < 0.5)
    if good.sum() < 150 or np.min(prior) <= 0:
        return prior
    ratio = np.median(colors[good] / luma[good, None], axis=0)
    level = prior @ LUMA
    direction = np.log(np.maximum(1e-6, ratio * level / prior))
    result = prior * np.exp(0.76 * np.clip(direction, -0.42, 0.42))
    return result * level / (result @ LUMA)


def polar_stroma(rgb, center, radius):
    """Periodic pigment residual. Fold clean sectors into occluded regions."""
    angle = np.arange(512)[:, None] * np.pi / 256
    r = np.arange(129)[None, :] / 128
    coords = np.stack((np.cos(angle) * r, np.sin(angle) * r), axis=-1)
    color = sample(rgb, (center + radius * coords).reshape(-1, 2)).reshape(
        *coords.shape[:2], 3
    )
    red, green, blue = color.astype(float).transpose(2, 0, 1)
    lower = np.sin(angle[:, 0]) > 0
    # Select the strongest observed channel. The lower annulus is usually
    # outside the pupil and less shadowed by the upper lid.
    sector = color[lower, 65:100].reshape(-1, 3).astype(float)
    channel = (red, green, blue)[np.argmax(np.median(sector, axis=0))]
    grad = np.gradient(cv2.GaussianBlur(channel, (0, 0), 1.3), axis=1)
    transition = np.argmax(grad[lower, 26:60], axis=1) + 26
    pupil = float(np.clip(np.median(transition) / 128, 0.21, 0.43))
    energy = np.log(np.maximum(0.001, linear(color / 255) @ LUMA))
    ring = (r > pupil + 0.05) & (r < 0.85)
    median = float(np.median(energy[lower][:, ring[0]]))
    if not np.log(0.0011) < median < np.log(0.58):
        raise ValueError("Unusable iris exposure")
    # Allow cooler irises in proportion to their own robust chromaticity.
    # The additive floor reduces instability in nearly black channels.
    rs, gs, bs = (sector + 5).T
    min_rg = min(0.83, 0.65 * np.median(rs / gs))
    max_br = max(1.4, 1.65 * np.median(bs / rs))
    # Reject white highlights, deep lid occlusion and outliers *before*
    # estimating radial structure. Do not copy the lighting of either eye.
    good = (
        (energy > median - 1.1)
        & (energy < median + 0.95)
        & (red > green * min_rg)
        & (blue < red * max_br)
    )
    use = good & np.broadcast_to(ring, energy.shape)
    if np.count_nonzero(use) < 0.12 * np.count_nonzero(
        np.broadcast_to(ring, use.shape)
    ):
        raise ValueError("Insufficient unoccluded iris detail")
    low = cv2.GaussianBlur((energy - median) * good, (0, 0), 8, 9)
    mass = cv2.GaussianBlur(good.astype(float), (0, 0), 8, 9)
    residual = (energy - median) - low / np.maximum(mass, 0.01)
    valid = cv2.erode(good.astype("u1"), np.ones((7, 7), "u1")).astype(bool)
    valid &= np.sin(angle) * r > -0.28
    signal = np.zeros_like(energy)
    total = np.zeros_like(signal)
    confidence = cv2.GaussianBlur(valid.astype(float), (0, 0), 3)
    for shift in (0, 256, 128, -128, 64, -64, 192, -192):
        seen = np.roll(confidence * valid, shift, axis=0) * (1 - total)
        signal += np.roll(residual, shift, axis=0) * seen
        total += seen
    # Polar registration is more certain along the radial fibers than at
    # a single pixel. Reduce camera grain while retaining angular spokes.
    radial = cv2.GaussianBlur(signal, (0, 0), 3.2, sigmaY=0.72)
    signal = np.clip(0.35 * signal + 0.65 * radial, -0.44, 0.37)
    # Bilinear samples at the rim can straddle the sclera, particularly
    # where the iris is bright enough to admit those values as valid.
    signal *= ramp((1 - r) * radius / 1.5)
    return signal.astype("f4"), pupil, float(valid[:, ring[0]].mean())


@dataclass
class Iris:
    origin: np.ndarray
    frame: np.ndarray
    photo_center: np.ndarray
    photo_radius: float
    radius: float
    stroma: np.ndarray
    pupil: float
    veins: np.ndarray
    native: np.ndarray
    sclera: np.ndarray
    evidence: dict
    scatter_gain: tuple[float, float, float] = (1.72, 1.72, 1.72)
    surface_film: bool = False

    def wet_white(self, points):
        """Pigment below the conjunctival film, separate from the corneal dome.

        Only local red/green excursions transfer. The two illuminants and the
        gaze must remain free to move relative to the conjunctiva.
        """
        xy = (points - self.origin) @ self.frame[:2].T
        r = np.linalg.norm(xy, axis=1) / self.radius
        photo = self.photo_center + xy * (self.photo_radius / self.radius)
        vessels = sample(self.veins, photo) * ramp((r - 1) / 0.12)
        # The path tracer supplies occlusion from the actual lids and lashes.
        white = np.clip(self.sclera, 0.10, 0.70) * np.array([0.86, 0.85, 0.84])
        transmission = 1 - vessels[:, None] * np.array([0.06, 0.56, 0.47])
        if self.surface_film:
            # Warm the substrate and raise optical density only where the
            # source already supports a vessel, separately on each eye.
            transmission = np.maximum(transmission, 0) ** 1.95
            white *= [1.02, 0.955, 0.88]
        return white * transmission

    def pigment(self, points, coarse):
        x, y, z = ((points - self.origin) @ self.frame.T).T
        r = np.hypot(x, y) / self.radius
        phase = np.mod(np.arctan2(y, x) / (2 * np.pi), 1.0)
        polar = np.pad(self.stroma, ((1, 1), (0, 0)), mode="wrap")
        xy = np.column_stack((r * 128 + 0.5, phase * len(self.stroma) + 1.5))
        detail = sample(polar, xy)
        # The thin limbal ring and pupil are absorptive. These are pigment
        # priors, independent of the key direction and bound to the iris.
        gain = np.exp(detail * 1.7) * (1 - 0.73 * ramp((r - 0.78) / 0.20))
        # Brighten the measured scatterer behind the refracting interface.
        # The capture does not provide an absolute reflectance scale.
        color = gain[:, None] * (self.native * np.array(self.scatter_gain))
        aperture = ramp((self.pupil + 0.025 - r) / 0.050)
        color += (np.array([0.0013, 0.0018, 0.0022]) - color) * aperture[:, None]
        # Only high-frequency redness is transferred to the sclera.
        white = np.where((r < 1.30)[:, None], self.wet_white(points), coarse * 0.50)
        alpha = ramp((1.055 - r) / 0.12) * ramp(1.8 + z)
        return white + (color - white) * alpha[:, None]


def scatter_calibration(native):
    """Limit the warm bias in dark, brown irises without recolouring light eyes."""
    red, green, blue = native
    saturation = (red - max(green, blue)) / max(red, 1e-5)
    warm = ramp((saturation - 0.17) / 0.42) * ramp((0.12 - red) / 0.075)
    return tuple(1.72 + (np.array([1.15, 1.22, 0.94]) - 1.72) * warm)


def eye_charts(surface, fields, registration, *, regional=False):
    """Independent left/right fits. No capture-specific landmark coordinates."""
    raw = json.loads((registration / "registration.json").read_text(encoding="utf8"))[
        "front"
    ]
    rgb = cv2.imread(raw["source"])
    if rgb is None:
        raise FileNotFoundError("Missing registered frontal source")
    rgb = np.ascontiguousarray(rgb[:, :, ::-1])
    with np.load(registration / "front.npz", allow_pickle=False) as data:
        W, K, flow = data["W"], data["K"], data["xy"]
    tiles = surface.tile
    colors = fields["albedo"]
    v = surface.vertices
    pupil = surface.group("pupils") > 0.6
    frames = [
        optical_frame(
            v[pupil & (tiles == k)],
            v[(tiles == k + 1) & (surface.group("corneas") < 0.02)],
            W[0, :3],
            markers=wet_markers(v, tiles, k + 1),
        )
        for k in (1002, 1004)
    ]
    origins = np.stack([pair[0] for pair in frames])
    xy = sample(flow, project(origins, W, K)[0]) * len(rgb) / len(flow)
    distance = np.linalg.norm(xy[1] - xy[0])
    if not distance > 80:
        raise ValueError("Insufficient eye resolution")
    fits = [measure_rim(rgb, x, distance) for x in xy]
    scale = np.linalg.norm(origins[1] - origins[0]) / np.linalg.norm(
        np.subtract(fits[0]["center"], fits[1]["center"])
    )
    # A thin wet dome magnifies the visible diameter slightly. Keep the
    # correction explicit rather than silently scaling the whole eyeball.
    magnification = 1.052
    result = {}
    for k, (origin, frame), fit in zip((1002, 1004), frames, fits, strict=True):
        center = np.asarray(fit["center"])
        px = fit["radius"]
        stroma, pupil_ratio, coverage = polar_stroma(rgb, center, px)
        radius = px * scale / magnification
        if not 3.0 < radius < 8.0:
            raise ValueError("Implausible iris aperture")
        mask = tiles == k
        prior = np.median(
            colors[mask & (surface.group("irises") > 0.75) & ~pupil], axis=0
        )
        native = stroma_hue(rgb, center, px, pupil_ratio, prior)
        gain = scatter_calibration(native) if regional else (1.72,) * 3
        sclera = np.median(colors[mask & (surface.group("scleras") > 0.8)], axis=0)
        offset = np.maximum(0, np.floor(center - [px * 3.6, px * 1.65]).astype(int))
        end = np.ceil(center + [px * 3.6, px * 1.65]).astype(int)
        crop = rgb[offset[1] : end[1], offset[0] : end[0]].astype("f4")
        index = np.log((crop[:, :, 0] + 10) / (crop[:, :, 1] + 10))
        veins = ramp(
            (index - cv2.GaussianBlur(index, (0, 0), px * 0.063) - 0.01) / 0.14
        )
        veins *= ramp((crop[:, :, 1] - 60) / 55)
        report = {
            "center": center.tolist(),
            "radius_px": px,
            "radius_mm": radius,
            "assumed_magnification": magnification,
            "pupil_ratio": pupil_ratio,
            "rim_rms_px": fit["rms"],
            "rim_support": fit["support"],
            "stroma_support": coverage,
            "axis": frame[2].tolist(),
            "iris_oracle_linear": prior.tolist(),
            "iris_linear": native.tolist(),
            "scatter_gain": list(gain),
            "sclera_linear": sclera.tolist(),
        }
        result[k] = Iris(
            origin,
            frame,
            center - offset,
            px,
            radius,
            stroma,
            pupil_ratio,
            veins,
            native,
            sclera,
            report,
            gain,
        )
    return result

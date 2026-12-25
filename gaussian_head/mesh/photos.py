"""Register optional native portrait detail to the independently solved orbit.

Only band-limited support is used. Geometry, pose, large-scale colour and
low-frequency illumination come from the camera rig and the volumetric probes.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .projection import project, ramp, sample


def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def correspondences(source, target):
    """Forward and reverse flow, with roundtrip, fold and photometric rejection."""
    if source.shape != target.shape or source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("Mismatched portrait and capture")
    a, b = _gray(source), _gray(target)
    h, w = a.shape
    y, x = np.mgrid[:h, :w].astype("f4")
    grid = np.dstack((x, y))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setVariationalRefinementIterations(6)
    fwd = dis.calc(a, b, None)
    rev = dis.calc(b, a, None)
    forward = grid + fwd

    def lookup(image):
        return cv2.remap(image, forward, None, cv2.INTER_LINEAR)

    cycle = np.linalg.norm(fwd + lookup(rev), axis=2)
    dv, du = np.gradient(cv2.GaussianBlur(forward, (0, 0), 2), axis=(0, 1))
    jac = du[:, :, 0] * dv[:, :, 1] - du[:, :, 1] * dv[:, :, 0]
    residual = np.abs(lookup(b).astype("f4") - a)
    confidence = (
        ramp((3.0 - cycle) / 2.25)
        * ramp((jac - 0.35) / 0.45)
        * ramp((2.0 - jac) / 0.6)
        * ramp((52 - residual) / 38)
        * ramp((0.15 * w - np.linalg.norm(fwd, axis=2)) / (0.08 * w))
    )
    return (
        (forward + 0.5).astype("f4"),
        confidence.astype("f4"),
        {
            "cycle_px_p50_p95": np.percentile(cycle, [50, 95]).tolist(),
            "luma_mae_before": float(np.mean(abs(a.astype("f4") - b))),
            "luma_mae_after": float(residual.mean()),
            "trusted_fraction": float((confidence > 0.5).mean()),
        },
    )


def closest(W, frame):
    """The studio basis is right, up, out. OpenCV is right, down, in."""
    toward = np.asarray(frame)[2] * [1, -1, -1]
    cs = -W[:, 2, :3] @ toward
    j = int(np.argmax(cs))
    return j, float(np.degrees(np.arccos(np.clip(cs[j], -1.0, 1.0))))


def register(capture, photos, cameras, out):
    out.mkdir(exist_ok=True, parents=True)
    observations = np.load(capture / "neutral.npy", mmap_mode="r")
    scene = np.load(capture / "scene.npz", allow_pickle=False)
    if len(observations) != len(scene["W"]):
        raise ValueError("Capture row mismatch")
    h, w = observations.shape[1:3]
    stats = {}
    for key, cam in cameras.items():
        file = photos / (key + ".png")
        if not file.is_file():
            continue
        j, angle = closest(scene["W"], cam["frame"])
        if angle > 6:
            continue
        image = cv2.imread(str(file))
        if image is None or image.shape[0] * w != image.shape[1] * h:
            raise ValueError("Expected native photo with same aspect ratio")
        reduced = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        mapping, confidence, summary = correspondences(observations[j], reduced)
        record = dict(frame=j, angle_deg=angle, source=str(file.resolve()), **summary)
        stats[key] = record
        np.savez(
            out / (key + ".npz"),
            W=scene["W"][j],
            K=scene["K"][j],
            xy=mapping,
            confidence=confidence,
        )
    (out / "registration.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8"
    )
    return stats


def detail_channels(rgb):
    """Native pigment and relief cues. A dark pore is ambiguous, never a depth measurement."""
    light = _gray(rgb).astype("f4") / 255
    tone = np.log(np.maximum(light, 0.07)) * 2.1
    low = cv2.GaussianBlur(tone, (0, 0), 6)
    high = cv2.GaussianBlur(tone, (0, 0), 0.75)
    band = np.clip(high - low, -0.23, 0.23)
    # Exclude glints, background, hair and high-contrast anatomical edges.
    sat = (rgb[:, :, 0].astype("f4") - rgb[:, :, 2]) / 255
    weight = (
        ramp((sat - 0.01) / 0.082)
        * ramp((light - 0.16) / 0.14)
        * ramp((0.95 - light) / 0.12)
    )
    grad = np.hypot(cv2.Sobel(low, -1, 1, 0), cv2.Sobel(low, -1, 0, 1))
    weight *= ramp((0.39 - grad) / 0.28)
    return np.dstack((band, weight))


def redness(rgb, *, fine=False):
    """Only local chromatic variation. Multiplicative shading cancels in R/G."""
    ratio = (
        np.log(
            np.maximum(rgb[:, :, 0].astype("f4"), 12)
            / np.maximum(rgb[:, :, 1].astype("f4"), 12)
        )
        * 2.1
    )
    scale = len(rgb) / 4096
    if fine:
        # Isolate spot-sized excursions in the original sensor coordinates.
        # Broad colour and lighting stay with the multi-view solution.
        small = cv2.GaussianBlur(ratio, (0, 0), 1.1 * scale)
        return np.clip(small - cv2.GaussianBlur(ratio, (0, 0), 6 * scale), -0.08, 0.12)
    diff = cv2.GaussianBlur(ratio, (0, 0), 1.35 * scale) - cv2.GaussianBlur(
        ratio, (0, 0), 23 * scale
    )
    # A neutral highlight can also look like a negative redness excursion.
    return np.clip(diff, -0.055, 0.14)


def orientation(normal, light, weight):
    """Estimate the local image-plane response to a change of skin slope.

    The robust fit uses front-facing, unoccluded skin. The camera coordinate
    system is OpenCV (+x right, +y down). Reject sparse or ambiguous support.
    """
    valid = (weight > 0) & np.isfinite(light)
    if valid.sum() < 128:
        return np.zeros(2)
    a = np.column_stack((np.ones(valid.sum()), normal[valid]))
    if np.linalg.matrix_rank(a) < 4:
        return np.zeros(2)
    b = light[valid]
    base = weight[valid]
    w = base
    for _ in range(5):
        lhs = a.T * w
        estimate = np.linalg.solve(
            lhs @ a + np.diag([0, 0.014, 0.014, 0.020]) * base.sum(), lhs @ b
        )
        w = base / (1 + ((b - a @ estimate) / 0.22) ** 2)
    gradient = estimate[1:3]
    return gradient / np.hypot(np.linalg.norm(gradient), 0.18)


def wrinkle_height(log_luma, direction):
    """Bounded signed cue in mm from a registered native still.

    Diffuse log brightness varies as minus the derivative of height along
    the projected light direction. The adjoint is a directional derivative
    with the opposite sign. Use two derivative-of-Gaussian scales so a broad
    shadow cannot accumulate into a large ramp. Retain a shallow recess prior
    for dark creases. This is an appearance prior, not measured depth.
    """
    direction = np.asarray(direction)
    if (
        direction.shape != (2,)
        or not np.isfinite(direction).all()
        or np.linalg.norm(direction) > 1.00001
        or log_luma.ndim != 2
    ):
        raise ValueError("Invalid photometric direction")

    def blur(w):
        return cv2.GaussianBlur(log_luma, (0, 0), w * len(log_luma) / 4096)

    base = blur(15)
    response = np.zeros_like(base)
    for width, factor in ((2.4, 0.38), (5.5, 0.57)):
        band = blur(width) - base
        dx = cv2.Sobel(band, -1, 1, 0, scale=1 / 8)
        dy = cv2.Sobel(band, -1, 0, 1, scale=1 / 8)
        response += (
            factor
            * (width * len(log_luma) / 4096)
            * (float(direction[0]) * dx + float(direction[1]) * dy)
        )
        response += (0.11 * factor) * band
    return (0.080 * np.tanh(response / 0.080)).astype("f4")


def wrinkle_gain(height):
    """Protect coarse, high-contrast patches against exaggerated slopes."""
    rms = np.sqrt(cv2.GaussianBlur(height**2, (0, 0), 17 * len(height) / 4096))
    return 1 - 0.46 * ramp((rms - 0.015) / 0.010)


def lip_furrows(log_luma, points):
    """A local signed height prior along the projected vermilion's minor axis.

    Cancel the broad horizontal seam and recover narrow longitudinal grooves.
    Only the lower bank uses this channel, and only after confidence weighting.
    Suppress it on ambiguous, severely foreshortened or clipped observations.
    """
    result = np.zeros_like(log_luma)
    if len(points) < 24:
        return result
    if points.shape[1:] != (2,) or not np.isfinite(points).all():
        raise ValueError("Invalid lip support")
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 64 or values[1] < 5 * values[0]:
        return result
    major = axes[:, 1]
    basis = np.array([major, [-major[1], major[0]]])
    center = points.mean(0) - 0.5
    local = (points - 0.5 - center) @ basis.T
    span = np.ptp(np.percentile(local[:, 0], [1, 99]))
    if span < 72:
        return result
    half = np.ceil(np.max(abs(local), axis=0) + 0.11 * span).astype(int)
    if np.any(half > max(log_luma.shape)):
        return result
    size = tuple(map(int, 2 * half + 1))
    transform = np.column_stack((basis, half - basis @ center))
    tile = cv2.warpAffine(log_luma, transform, size, borderMode=cv2.BORDER_REFLECT_101)
    # Camera roll and actor size are both removed from the filter footprint.
    pitch = span / 520

    def band(u):
        return cv2.GaussianBlur(tile, (0, 0), u * pitch, sigmaY=7.8 * pitch)

    signal = band(1.75) - band(8.2)
    # Negative excursions dominate. Avoid embossing glints or changing dye.
    cue = np.tanh(signal / 0.137)
    cue *= np.where(cue < 0, 0.071, 0.022)
    return cv2.warpAffine(
        cue,
        transform,
        log_luma.shape[::-1],
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )


class Detail:
    def __init__(self, folder, key, *, spectral=False, relief=False, regional=False):
        data = json.loads((folder / "registration.json").read_text(encoding="utf-8"))[
            key
        ]
        with np.load(folder / (key + ".npz"), allow_pickle=False) as reg:
            self.W, self.K = reg["W"], reg["K"]
            self.xy = reg["xy"]
            self.confidence = reg["confidence"]
        rgb = cv2.imread(data["source"])
        if rgb is None:
            raise ValueError("Missing registered portrait")
        self.channels = detail_channels(rgb[:, :, ::-1])
        if relief:
            y = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY).astype("f4") / 255
            self.log_luma = np.log(np.maximum(y, 0.07)) * 2.1
        self.redness = redness(rgb[:, :, ::-1]) if spectral else None
        self.spots = redness(rgb[:, :, ::-1], fine=True) if regional else None
        self.scale = len(rgb) / len(self.xy)
        # Features finer than the orbit pixel pitch have weak inter-view
        # phase agreement. Filter only the diffuse term at half that pitch.
        self.pigment = cv2.GaussianBlur(
            self.channels[:, :, 0], (0, 0), self.scale * 0.5
        )
        # A calibrated skin mask excludes background motion and moving hair.
        # Local round-trip rejection still applies at each individual sample.
        cycle = data.get("skin_cycle_px_p50_p95")
        if cycle is None:
            cycle = data["cycle_px_p50_p95"]
        if (
            np.shape(cycle) != (2,)
            or not np.isfinite(cycle).all()
            or not 0 <= cycle[0] <= cycle[1]
        ):
            raise ValueError("Invalid registration error percentiles")
        self.reliability = 1 / (0.50 + cycle[0])

    def observe(self, points, normals, rays):
        xy, z, direction = project(points, self.W, self.K)
        weight = ramp((np.sum(normals * direction, axis=1) - 0.36) / 0.47)
        use = np.flatnonzero((weight > 0) & (z > 0))
        use = use[rays.exposed(points[use], direction[use])]
        target = sample(self.xy, xy[use]) * self.scale
        band, support = sample(self.channels, target).T
        w = weight[use] * support * sample(self.confidence, xy[use])
        if self.redness is not None:
            return use, band, w, sample(self.redness, target)
        return use, band, w


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "photos", "studio", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    cameras = json.loads(args.studio.read_text(encoding="utf-8"))["cameras"]
    cv2.setNumThreads(4)
    print(json.dumps(register(args.capture, args.photos, cameras, args.out), indent=2))

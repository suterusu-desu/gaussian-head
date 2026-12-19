"""Camera-space measurements for fitting forehead tissue and reflected radiance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from ..volumetric.optics import anatomy
from .geometry import project


def _unit(p):
    return p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-7)


def _smooth(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def crease_profile(image):
    """Continuous dark valleys below a two-millimetre local vertical envelope."""
    luma = image.astype("f") @ np.array([.299, .587, .114], "f")
    low = gaussian_filter1d(luma, 1.1, axis=0)
    return gaussian_filter1d(gaussian_filter1d(low, 6, axis=0) - low, 4, axis=1)


def measure_forehead(rig, cap, dest):
    """Observe rest-aligned crease profiles for the expression-weighted stage sampler."""
    s = cap.sequence
    v = rig.V_rest_np
    front = v[rig.G["skin_exterior"] & (v[:, 2] < -40) & (np.abs(v[:, 0] - 4) < 48) & (v[:, 1] < 3)]
    if len(front) < 10:
        raise ValueError("Need an aligned neutral forehead in head-local millimetres")
    x, y = np.arange(-24, 32, 1/3), np.arange(-63, -10, 1/3)
    xx, yy = np.meshgrid(x, y)
    zz = LinearNDInterpolator(front[:, :2], front[:, 2])(xx, yy)
    rows = (y > -47) & (y < -29)
    if not np.isfinite(zz[rows]).all():
        raise ValueError("Insufficient forehead coverage at the measured wrinkle bands")
    grid = np.stack([xx, yy, zz], axis=-1)
    gain = np.zeros((s.size, 3), np.float32)
    profiles = np.zeros((s.size, 3, len(y)), np.float32)
    valid = ~s.check.copy()
    for i in np.flatnonzero(valid):
        uv = project(grid, cap.W[i], cap.K[i])
        if (cap.W[i, 2, 2] < .25 or (uv[rows] < 6).any() or (uv[rows] > 713).any()):
            valid[i] = False
            continue
        rgb = s.image(i)
        sample = np.nan_to_num(uv[..., ::-1]).transpose(2, 0, 1)
        view = np.stack([map_coordinates(rgb[..., ch], sample, order=1) for ch in range(3)], -1)
        signal = crease_profile(view)
        for j, center in enumerate((-9, 4, 17)):
            line = np.median(signal[:, np.abs(x - center) < 6], axis=1)
            profiles[i, j] = line
            band = line[rows]
            peaks = find_peaks(band, distance=8)[0]
            gain[i, j] = np.clip(np.sort(band[peaks])[-3:], 0, 30).sum() / 3
    if not valid.any():
        raise ValueError("No visible training forehead observations")
    np.savez(dest, gain=gain, valid=valid, p=profiles, y=y)
    return Path(dest)


def eye_geometry(rig, cap):
    """Anterior cap axes and camera rays for both eyes in the GNM coordinate frame."""
    centers, normal, radii, caps, limit = anatomy(rig)
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("Invalid limbus and corneal apex alignment")
    rot = Rotation.from_rotvec(np.deg2rad(np.c_[cap.g[:, 1], -cap.g[:, 0], np.zeros(len(cap.g))]))
    matrix = rot.as_matrix().transpose(0, 2, 1)
    n = normal @ matrix
    c = centers + (caps - centers) @ matrix
    cam = -(cap.W[:, None, :3, 3] @ cap.W[:, :3, :3])
    view = _unit(cam - c)
    depth = (c @ cap.W[:, :3, :3].transpose(0, 2, 1))[:, :, 2].mean(1) + cap.W[:, 2, 3]
    scale = cap.K[:, 0, 0] / depth
    return n, c, radii[None, :, None], limit[None, :, None], view, scale


def _aperture(x, y, contours, scale):
    top, bottom = [line[np.argsort(line[:, 0])] for line in contours]
    lo = np.interp(x, top[:, 0], top[:, 1])
    hi = np.interp(x, bottom[:, 0], bottom[:, 1])
    return (_smooth(np.minimum(y - np.minimum(lo, hi), np.maximum(lo, hi) - y) / (.55 * scale))
            * _smooth((x - top[0, 0]) / scale) * _smooth((top[-1, 0] - x) / scale))


def find_glint(frame, contours, scale):
    """Find a local bright reflection inside the observed eyelid opening."""
    if not np.isfinite(contours).all() or not 0 < scale < 30:
        return None
    points = contours.reshape(-1, 2)
    left, top = np.floor(points.min(0)).clip(0, 719).astype(int)
    right, bottom = np.ceil(points.max(0)).clip(0, 719).astype(int)
    if right - left < 8 or bottom - top < 3:
        return None
    yy, xx = np.mgrid[top:bottom + 1, left:right + 1] + .5
    roi = frame[top:bottom + 1, left:right + 1].astype(float) / 255
    valid = _aperture(xx, yy, contours, scale)
    luma = roi.mean(-1)
    local = luma - gaussian_filter(luma, 1.05 * scale)
    white = roi.min(-1)
    signal = np.maximum(local, 0) * valid * _smooth((white - .26) / .3)
    if signal.max() < .08:
        return None
    y, x = np.unravel_index(np.argmax(signal), signal.shape)
    center = np.array([xx[y, x], yy[y, x]])
    for _ in range(3):
        distance = np.hypot(xx - center[0], yy - center[1])
        weight = signal * _smooth((1.5 * scale - distance) / scale)
        center = np.array([(weight * xx).sum(), (weight * yy).sum()]) / weight.sum()
    confidence = float(_smooth((signal.max() - .067) / .26))
    return center, confidence


def estimate_specular(cap, geometry):
    """Solve camera/head-relative light direction and first-order corneal tangent offsets."""
    n, center, radius, limit, view, scale = geometry
    s = cap.sequence
    m = s.observed
    ok = ~s.check[:, None] & ~m["eye_closed"].astype(bool)
    if len(getattr(s, "ranges", ())) > 5:
        a, b = s.ranges[5]  # Held closure can confuse the detector with lid highlights.
        ok[a:b] = False
    for i, side in zip(*np.where(ok), strict=True):
        old = m["glint_xy"][i, side]
        if m["glint_conf"][i, side] > .31 and np.isfinite(old).all():
            continue
        found = find_glint(s.image(i), m["eye_xy"][i, side], scale[i])
        if found is not None:
            m["glint_xy"][i, side], m["glint_conf"][i, side] = found
    points = m["glint_xy"]
    confidence = np.nan_to_num(m["glint_conf"]).clip(0, 1)
    valid = ok & (confidence > .31) & np.isfinite(points).all(2)
    if valid.sum() < 8:
        raise ValueError("Need measurable reflections in at least eight open-eye training observations")
    weight = confidence**2 * (1 + 1.4 * (np.linalg.norm(n[..., :2], axis=2) > .3))
    lr = np.broadcast_to(np.array([-1., 1.])[None, :, None], n[:, :, :1].shape)
    features = np.concatenate([n[..., :2], view[..., :2], lr], -1)

    def predict(params):
        source = _unit(np.r_[params[:2], -1.])
        static = (source @ cap.W[:, :3, :3])[:, None]
        H = _unit(view + _unit(params[2] * source + (1 - params[2]) * static))
        tangent = _unit(np.cross(H, np.array([0., 1., 0.])))
        vertical = np.cross(tangent, H)
        delta = features @ params[3:].reshape(-1, 2)
        H = _unit(H + (tangent * delta[..., :1] + vertical * delta[..., 1:]) / radius)
        pix = project(center + radius * H, cap.W, cap.K)
        return pix, H, (n * H).sum(2) - limit[:, :, 0]

    def residual(params):
        pix = predict(params)[0]
        err = (pix - points) / scale[:, None, None]
        return np.r_[(err[valid] * weight[valid, None]).ravel(), 1.5 * params[3:], .8 * params[2]]

    fit = least_squares(residual, np.r_[-.72, -.53, .5, np.zeros(10)],
                        loss="soft_l1", f_scale=.58, max_nfev=70)
    pred, half, visibility = predict(fit.x)
    return {"x": fit.x, "H": half, "pred": pred, "visible": visibility, "scale": scale,
                "selected": valid, "glint_xy": points, "glint_conf": confidence}


def _glow(frame, contours, center, scale):
    """Separate compact specular energy from surrounding visible eye tissue."""
    u, v = np.rint(center).astype(int)
    d = int(np.ceil(4.6 * scale))
    if d <= 1 or min(u, v, 719-u, 719-v) < d or not np.isfinite(contours).all():
        return None
    yy, xx = np.mgrid[v-d:v+d+1, u-d:u+d+1] + .5
    rgb = frame[v-d:v+d+1, u-d:u+d+1].astype(float) / 255.
    visible = _aperture(xx, yy, contours, scale)
    dist = np.hypot(xx - center[0], yy - center[1]) / scale
    sample = (visible > .65) & (dist > 1.47) & (dist < 3.95)
    if sample.sum() < 5:
        return None
    base = np.quantile(rgb[sample], .32, axis=0)
    excess = np.maximum(rgb - base, 0.)
    signal = _smooth((excess.mean(-1) - .025) / .18)
    seed = signal * _smooth((1.9 - dist) / .65) * visible * _smooth((rgb.min(-1) - .22) / .25)
    influence = gaussian_filter(seed, .405 * scale)
    active = signal * visible * _smooth(influence / .105) * _smooth((2.51 - dist) / .59)
    glow = excess * np.maximum(active, .93 * gaussian_filter(active, .4))[..., None]
    luminance = glow.mean(2)
    mass = luminance.sum()
    flux = mass / scale**2
    if not .27 < flux < 7.8 or luminance.max() < .17:
        return None
    coords = np.stack([xx, yy], -1)
    centroid = np.sum(coords * luminance[..., None], axis=(0, 1)) / mass
    local = (coords - centroid) / scale
    width = np.sqrt(np.sum(luminance[..., None] * local**2, axis=(0, 1)) / mass)
    if width.max() > 1.42 or width.min() < .184:
        return None
    w = visible * _smooth((3.12 - dist) / .74)
    w *= 1 - .98 * _smooth((rgb[..., 1] - .30) / .29) * _smooth((dist - 1.42) / .71)
    mask = w > .012
    return coords[mask].astype(np.int32), local[mask], glow[mask], w[mask]


def measure_lighting(cap, spec):
    """Deposit aligned observed glints into the native 36×36 angular illumination table."""
    s = cap.sequence
    grid = np.zeros((36, 36, 4), dtype=float)
    witnesses = {}
    for i, side in zip(*np.where(spec["selected"]), strict=True):
        center = spec["glint_xy"][i, side]
        scale = spec["scale"][i]
        if np.linalg.norm(spec["pred"][i, side] - center) > 4 * scale:
            continue
        samples = _glow(s.image(i), s.observed["eye_xy"][i, side], center, scale)
        if samples is None:
            continue
        xy, local, rgb, w = samples
        confidence = spec["glint_conf"][i, side]
        witnesses.setdefault(int(i), []).append((xy, local, rgb, w, confidence))
        uv = (local / 3.65 + 1) * 17.5
        for dx in (0, 1):
            for dy in (0, 1):
                ij = np.floor(uv).astype(int) + [dx, dy]
                good = (ij.min(1) >= 0) & (ij.max(1) < 36)
                weight = confidence**2 * w * np.prod(1 - np.abs(uv - ij), axis=1)
                deposit = np.c_[rgb, np.ones(len(rgb))] * weight[:, None]
                np.add.at(grid, (ij[good, 1], ij[good, 0]), deposit[good])
    if not witnesses:
        raise ValueError("Could not isolate any visible training glints")
    field = grid[:, :, :3] / np.maximum(1, grid[:, :, 3:])
    probabilities = ((field - .023) * (1.26 / 1.03)).clip(.002, .905)
    logit = np.log(probabilities / (1 - probabilities)).transpose(2, 0, 1)[None]
    return logit.astype("f"), witnesses

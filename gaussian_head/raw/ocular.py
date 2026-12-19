"""Calibrate Gaussian eye materials on a fitted lens and a registered capture.

All witness pixels come from training observations. Compositing and its adjoint
use the actual refracted field at native 720px with all surrounding occluders.
Only per-splat and angular material parameters are retained.
"""

from pathlib import Path

import numpy as np
import torch

from ..volumetric.optics import Sclera, anatomy
from ..volumetric.raster import project
from .ocular_beam import calibrate_beam
from .ocular_material import estimate, fit_irradiance, reliability
from .ocular_samples import frame, limbus, probes


def aperture(seq, i):
    """Photographic evidence inside lid margins, including views without confirmed limbus arcs."""
    if seq.check[i]:
        raise ValueError("Regression view cannot provide training evidence")
    m = seq.observed
    result = []
    for side in (0, 1):
        if m["eye_closed"][i, side] or m["eye_conf"][i, side] < 0.42:
            continue
        span = m["eye_span"][i, side]
        up, lo = m["eye_xy"][i, side]
        if span <= 0 or not np.isfinite([up, lo]).all():
            continue
        left, top = np.floor(up.min(0)).clip(0, 720).astype(int)
        right, bottom = np.ceil(lo.max(0)).clip(0, 720).astype(int)
        if top >= bottom or left >= right:
            continue
        y, x = np.mgrid[top:bottom, left:right]
        margin = np.minimum(np.interp(x, lo[:, 0], lo[:, 1]) - y, y - np.interp(x, up[:, 0], up[:, 1]))
        edge = np.minimum(x - up[0, 0], up[-1, 0] - x)
        wt = np.clip((margin / span - 0.023) * 29, 0, 1) * np.clip((edge / span - 0.062) * 25, 0, 1)
        keep = wt > 0
        x, y = x[keep], y[keep]
        valid = (m["eye_conf"][i, side] * wt[keep]).astype("f")
        rgb = seq.image(i)[y, x].astype("f") / 255.0
        red, green, blue = rgb.T
        catch = ((blue - red > 0.012) & (green > 0.32)) | ((blue > 0.73) & (red < 0.78))
        clean = valid * (~catch)
        result.append((np.stack([x, y], 1), np.c_[clean, clean[:, None] * rgb]))
    if not result:
        return np.empty((0, 2), dtype=int), np.empty((0, 4), "f")
    return tuple(np.vstack(x) for x in zip(*result, strict=True))


def pigment_channels(sample):
    """Separate dark/pale material mass, reflection mass, and per-channel moments."""
    p = sample["region"]
    w, f, z = sample["weight"], sample["photo"], sample["rgb"]
    r, dist = sample["rho"], sample["clearance"]
    red, green, blue = z.T
    inside = ((p == 2) | ((p == 5) & (green < 0.27) & (red < 0.41) & (r < 1.08))) & (blue < red + 0.04)
    outside = ((p == 3) | ((p == 5) & (green > 0.51) & (r > 0.99))) & (red < green + 0.085)
    c = f * (inside | outside) * (0.33 + 0.67 * np.clip((dist.min(1) - 0.022) / 0.054, 0.0, 1.0))
    return np.c_[w * inside, w * outside, w * (p == 4), c, c[:, None] * z, c[:, None] * z**2]


def native_moments(net, cap, sclera, i, sample, broad):
    """One full-resolution render supplies both diffuse features and pigment adjoints.

    The derivative of any auxiliary color channel with respect to its splat
    value equals that splat's visible compositing weight, including occlusion.
    """
    A = net.A
    ids = A.globe
    e, g, W, K = (A.x.new_tensor(value[i]) for value in (cap.e, cap.g, cap.W, cap.K))
    (x, cov, o, rgb), _, _, V, _ = net.field(e, g, W)
    xy, signal = broad
    # Channels 0:10 and 10:14 carry independent adjoints. The same channels
    # carry physical sclera features forward, since all are linear in color.
    count = 0 if sample is None else len(sample["xy"])
    targets = np.zeros((count + len(xy), 14), "f")
    targets[count:, 10:] = signal
    if count:
        targets[:count, :10] = pigment_channels(sample)
        xy = np.vstack((sample["xy"], xy))
    u, v = torch.as_tensor(xy, dtype=torch.long, device=x.device).T
    if count:
        prior = sclera.features(x[ids], V, W)
        membership = sclera.membership
        diagnostic = net.reflection.diagnostic[1]
        data = x.new_zeros((len(x), 26))
        data[ids] = torch.cat([membership, membership * prior, diagnostic], dim=1)
    else:
        data = x.new_zeros((len(x), 14))
    with torch.enable_grad():
        data.requires_grad_()
        _, _, layers, _ = project(x, None, None, o, rgb, W, K, A.bg, 720, A.eps, data, cov=cov)
        adj = torch.autograd.grad(layers[v, u, :14], data, x.new_tensor(targets))[0][ids, :14]
    rays = None
    if count:
        values = layers[v[:count], u[:count]]
        clean = (
            (torch.as_tensor(sample["region"], device=x.device) == 3)
            & (values[:, 0] > 0.44)
            & (values[:, 23:].mean(1) < 0.032)
        )
        y = x.new_tensor(np.c_[sample["eye"], sample["photo"], sample["rgb"]])
        rays = torch.cat([y, values[:, :23]], 1)[clean].cpu()
    return adj, rays


@torch.no_grad()
def collect(net, cap, projection):
    seq = cap.sequence
    A = net.A
    n = len(A.globe)
    sclera = Sclera(A, net.lens, prepare=True)
    stats = A.x.new_zeros((len(seq.ranges), n, 10))
    square = torch.zeros_like(stats)
    confidence = A.x.new_zeros((n, 4))
    rays = []
    used = 0
    r = net.reflection
    was_probe = getattr(r, "probe", None)
    diagnostic = getattr(r, "diagnostic", None)
    r.probe = True
    try:
        for i in np.flatnonzero(~seq.check):
            sample = probes(seq, i, projection)
            broad = aperture(seq, i)
            if sample is None and not len(broad[0]):
                continue
            adj, batch = native_moments(net, cap, sclera, i, sample, broad)
            confidence += adj[:, 10:]
            if batch is not None:
                group = seq.group[i] - 1
                stats[group] += adj[:, :10]
                square[group] += adj[:, :10].square()
                rays.append(batch)
            used += 1
            if used % 150 == 0:
                print("ocular projection", used, "measured", len(rays), flush=True)
    finally:
        if was_probe is None:
            del r.probe
        else:
            r.probe = was_probe
        if diagnostic is None and hasattr(r, "diagnostic"):
            del r.diagnostic
        elif diagnostic is not None:
            r.diagnostic = diagnostic
    if not rays or not torch.isfinite(stats).all() or (stats < 0).any():
        raise ValueError("Insufficient or invalid training-only eye measurements")
    center, normal, *_ = anatomy(A.r)
    side = net.reflection.ids.cpu().numpy()
    x = A.x[A.globe].detach().cpu().numpy()
    local = np.einsum("ij,ijk->ik", x - center[side], frame(normal)[side])
    p = projection[0]
    xy = (local[:, :2] - p[side, :2]) / p[side, 2:4]
    measured = estimate(
        {
            "stats": stats.cpu().numpy(),
            "squares": square.cpu().numpy(),
            "side": side,
            "local": local,
            "xy": xy,
        }
    )
    return measured, reliability(confidence.cpu().numpy()), rays


def calibrate_eyes(net, cap, out) -> dict[str, Path]:
    """Compute the four calibration archives consumed by the angular optical fit."""
    if not hasattr(net, "lens") or getattr(net, "raw_eye", False) or hasattr(net.reflection, "pigment"):
        raise ValueError("Expected an eager fitted lens with first-order reflection, before pigment")
    if torch.is_inference_mode_enabled():
        raise ValueError("Calibration requires a compositing adjoint outside inference mode")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ids = net.A.globe.detach().cpu().numpy()
    if not np.array_equal(ids, net.reflection.idx.detach().cpu().numpy()):
        raise ValueError("Lens and reflection must share the exact globe order")
    calibration = net.reflection.cal.detach().cpu().numpy()
    coeff, factor = calibrate_beam(cap, net.A.r, calibration)
    projection = limbus(cap, net.A.r)
    measured, confidence, rays = collect(net, cap, projection)
    state = fit_irradiance(rays)
    payload = {
        "ocular_pigment": {"ids": ids, "measured": measured},
        "ocular_beam": {"coeff": coeff},
        "ocular_beam_trust": {"factor": factor},
        "ocular_irradiance": dict(index=ids, confidence=confidence, **state),
    }
    if not all(np.isfinite(value).all() for row in payload.values() for value in row.values()):
        raise ValueError("Non-finite ocular fit")
    paths = {}
    for name, row in payload.items():
        path = out / (name + ".npz")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **row)
        tmp.replace(path)
        paths[name] = path
    return paths

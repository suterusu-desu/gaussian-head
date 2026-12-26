"""Calibrate eyelids and globe materials on a restored, registered response field."""

from pathlib import Path

import numpy as np
import torch

from ..volumetric.raster import project
from .likeness_transport import Transport
from .wet_lids import build_lids, field
from .wet_light import Glint, fit_light
from .wet_rest import bake_rest
from .wet_stroma import fit_stroma, record


def _glints(seq, i, scale):
    from .appearance_calibration import _glow

    obs = seq.observed
    samples = []
    for k in (0, 1):
        c = obs["glint_conf"][i, k]
        q = obs["glint_xy"][i, k]
        if not c > 0.2 or obs["eye_closed"][i, k] or not np.isfinite(q).all():
            continue
        sample = _glow(seq.image(i), obs["eye_xy"][i, k], q, scale)
        if sample is not None and len(sample[0]) > 8:
            samples.append((k, c, sample))
    return samples


@torch.no_grad()
def gather(net, cap, projection, transport):
    """Record glint and pigment rays from the same full-camera Gaussian passes."""
    from .appearance_calibration import eye_geometry
    from .ocular_samples import probes

    seq = cap.sequence
    A = net.A
    scale = eye_geometry(A.r, cap)[-1]
    chart = A.x.new_tensor(projection[0])
    glints, frames = [], []
    emission = None
    for step, i in enumerate(np.flatnonzero(~seq.check)):
        highlights = _glints(seq, i, scale[i])
        sample = probes(seq, i, projection)
        if sample is None and not highlights:
            continue
        values, V, W, K = field(net, cap, i)
        x, cov, o, rgb = values
        geo, env, weights = net.reflection.packet
        if emission is None:
            # The live packet has already converted the spectral logits to bounded radiance.
            emission = env.clone()
        labels = x.new_zeros(len(x), 6)
        labels[A.globe] = torch.cat([weights, torch.ones_like(weights[:, :1]), rgb[A.globe]], 1)
        image, _, aux, meta = project(x, None, None, o, rgb, W, K, A.bg, 720, A.eps, labels, cov=cov)
        for side, c, patch in highlights:
            glints.append(Glint.measured(side, c, patch, seq.image(i), image, aux, geo, W, K))
        if sample is not None:
            prob = 1.0 + min(2.1, (np.linalg.norm(cap.g[i]) / 18.0) ** 2) + 0.44 * (i >= seq.dyn_size)
            frame = record(net, sample, values, V, W, K, image, aux, meta, transport, chart, prob)
            if frame is not None:
                frames.append(frame)
        if step % 200 == 0:
            print(
                "optical observations", step, "glints", len(glints), "diffuse views", len(frames), flush=True
            )
    if emission is None or not frames or not glints:
        raise ValueError("Insufficient binocular training evidence")
    print(
        "registered ocular views",
        len(frames),
        "pixels",
        sum(len(f.truth) for f in frames),
        "contributions",
        sum(len(f.alpha) for f in frames),
        flush=True,
    )
    return glints, emission, frames, chart


def calibrate(net, cap, out):
    """Return loader extension keys, archive paths and model flags. Keep modules installed."""
    from .ocular_samples import limbus

    r = net.reflection
    if not all(hasattr(r, k) for k in ("pigment", "scatter", "incident", "attenuation", "scleral")):
        raise ValueError("Calibrated directional illumination required before eyelid fitting")
    if any(hasattr(r, k) for k in ("sky", "prism", "stroma", "rest_light")) or hasattr(net, "planes"):
        raise ValueError("Expected the base response before ocular extensions")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    projection = limbus(cap, net.A.r)
    transport = Transport(net.A, net.A.globe)
    x = net.A.x
    devices = [x.device] if x.is_cuda else []
    flags = {"exposure_limit": 0.64, "scatter": 1, "pupil_light": 1}
    state = [
        (owner, name, hasattr(owner, name), getattr(owner, name, None))
        for owner, name in ((net.tissue, "effort"), (net, "torso"), (r, "packet"))
    ]
    try:
        spec, paths = build_lids(net, cap, out, projection)
        path, rest, _ = bake_rest(net, cap, out, transport)
        paths["ocular_rest_light"] = path
        glints, emission, frames, chart = gather(net, cap, projection, transport)
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            torch.random.default_generator.manual_seed(963)
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    torch.cuda.manual_seed(963)
            r.sky, r.prism = fit_light(r, glints, emission)
            del glints
            r.stroma = fit_stroma(r, frames, chart)
        for layer in (r.sky, r.prism, r.stroma):
            layer.requires_grad_(False)
            if not all(torch.isfinite(t).all() for t in layer.state_dict().values()):
                raise ValueError("Nonfinite ocular extension coefficients")
        spec.update({"sky": True, "prism": True, "stroma": {"mode": r.stroma.mode}, "rest_light": rest})
        net.fmt.update(flags)
        return spec, paths, flags
    finally:
        for owner, name, present, value in state:
            if present:
                setattr(owner, name, value)
            elif hasattr(owner, name):
                delattr(owner, name)

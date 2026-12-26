"""MIT. Training entry point for source-calibrated eyelid and corneal optics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse as sp

from .angular_fit import fit_angular
from .basis import Layout, Regressor, ramp
from .calibrate import (
    correct_emitter,
    emission_field,
    entrance_shape,
    learn_beam,
    transport,
)
from .contact import Contact, capacity, emission
from .entrance import protect, radius_on_ray, smooth
from .photo import capture, unit


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cpu")


def carriers(d, layout, params, pigment):
    """Linearize the source-constrained material after pupil excess removal."""
    W = tensor(d.W)
    cam = -W[:3, :3].T @ W[:3, 3]
    x = tensor(d.xyz)
    v = tensor(d.v)
    side = torch.as_tensor(layout.side, dtype=torch.long)
    is_globe = torch.as_tensor(layout.role == 0)
    chart = tensor(d.chart)
    rho, cos, depth = radius_on_ray(x, v, cam, side, tensor([0.0, 1.0, 0.0]), chart, tensor(params))
    table = tensor(pigment).unsqueeze(0).expand(2, -1, -1, -1)
    fc, _ = protect(tensor(d.color), rho, cos, depth, is_globe, side, table, tensor([1.0, 1.0]))
    core = smooth((1.06 - rho) / 0.52) * smooth((cos + 0.12) / 0.35)
    permit = 1.0 - core * torch.where(is_globe, 0.84, 0.20)
    lum = ((fc.mean(1) + 0.028) / 0.139).clamp(0.28, 1.0)
    center = v[:, 18:20].mean(1)
    radius = chart[:, 2:4].prod(1).sqrt()
    height = (x[:, 1] - center[side, 1]).abs() / radius[side]
    gain = permit * torch.where(is_globe, lum, 1.0) * smooth((2.62 - height) / 0.31)
    return fc.numpy(), gain.numpy()


@dataclass(frozen=True)
class Linearization:
    diffuse: np.ndarray
    geometry: np.ndarray
    gain: np.ndarray
    basis: np.ndarray

    def lighting(self, d, incident):
        env = emission(tensor(d.geo), tensor(d.env), tensor(incident[None]), tensor([[1.0, 1.0]])).numpy()
        return d.flux(self.geometry, env)


def linearize(d, layout, shape, profile, beam, coeff=None):
    color, gain = carriers(d, layout, shape, profile)
    origin = -d.W[:3, :3].T @ d.W[:3, 3]
    v = unit(origin - d.v[:, 18:20].mean((0, 1)))
    basis = np.array([1.0, v[0], 1.0 + v[2], v[1]], "f")
    if coeff is not None:
        change = gain[:, None] * np.einsum("nsc,s->nc", coeff, basis)
        # The shared linear solve uses the mean of the three channel slopes.
        # Keep a small gradient on saturated carriers so that updates are reversible.
        limit = np.where(change > 0.0, 1.08 - color, color).clip(0.012, 0.83)
        fraction = np.abs(change) / limit
        slope = 1.0 - np.tanh(np.maximum(0.0, fraction - 0.65) / 0.35) ** 2
        gain = gain * np.maximum(0.12, slope.mean(1))
        color = capacity(tensor(color), tensor(change)).numpy()
    diffuse = d.primary - d.light + d.response @ (color - d.color)
    return Linearization(diffuse, transport(d, beam), gain, basis)


def material(group, frames, dictionary, incident, correction=None):
    scale = np.array([1.0, 1.60, 1.75, 1.16], "f")
    matrices = []
    views = []
    targets = []
    strength = []
    for d, frame in zip(group, frames, strict=True):
        light = frame.lighting(d, incident)
        targets.append(d.source - (frame.diffuse + light))
        if correction is None:
            trust = 1.0 - 0.41 * ramp((light.mean(1) - 0.065) / 0.18)
        else:
            trust = 1.0 - 0.57 * ramp((light.mean(1) - 0.03) / 0.20)
        strength.append(d.weight * trust)
        rays = d.response.copy()
        rays.data *= frame.gain[rays.indices]
        M = rays @ dictionary
        M.data[M.data < (0.00075 if correction is None else 0.00057)] = 0.0
        M.eliminate_zeros()
        matrices.append(M)
        views.append(np.broadcast_to(frame.basis * scale, (len(d.pixels), 4)))
    matrix = sp.vstack(matrices, format="csr")
    del matrices
    seen = np.flatnonzero(np.asarray(matrix.sum(0)).ravel() > 0.01)
    if not len(seen):
        raise ValueError("No observed carriers")
    reg = Regressor(matrix[:, seen], np.vstack(views))
    del matrix
    target = np.vstack(targets)
    confidence = np.concatenate(strength)
    damping, iters = (0.072, 20) if correction is None else (0.115 + 0.05 * correction, 15)
    solution = reg.solve(target, confidence, damping=damping, iters=iters)
    if not np.isfinite(solution).all():
        raise ValueError("Nonfinite angular response")
    coeff = (dictionary[:, seen] @ solution.reshape(len(solution), -1)).reshape(dictionary.shape[0], 4, 3)
    coeff = coeff * scale[None, :, None]
    if np.max(abs(coeff)) > 10.0:
        raise ValueError("Unstable angular coefficients")
    return coeff.astype("f")


def reconstruct(group, layout, basis, fine_basis, shape, profile, beam):
    """Alternate two bounded updates of the incident chart and the diffuse field.

    Calibration uses exactly the intensity limits of the runtime shader. A step
    only survives if it reduces error on the admitted views.
    """

    def evaluate(coeff):
        return [linearize(d, layout, shape, profile, beam, coeff) for d in group]

    def measure(frames, incident):
        residuals = []
        scores = []
        for d, frame in zip(group, frames, strict=True):
            error = d.source - (frame.diffuse + frame.lighting(d, incident))
            residuals.append(error)
            scores.append(np.average(abs(error).mean(1), weights=d.weight))
        return residuals, float(np.mean(scores))

    incident = np.stack([emission_field(group, shape, profile, beam, s) for s in (0, 1)])
    coeff = material(group, evaluate(None), basis, incident)
    frames = evaluate(coeff)
    residuals, previous = measure(frames, incident)
    trace = [previous]
    for i in range(2):
        proposal = correct_emitter(group, frames, residuals, incident, shape, damping=0.29 + 0.23 * i)
        if np.max(abs(proposal)) > 8.0:
            break
        update = coeff + material(group, frames, fine_basis, proposal, correction=i)
        if np.max(abs(update)) > 10.0:
            break
        trial = evaluate(update)
        err, cost = measure(trial, proposal)
        if not np.isfinite(cost) or cost >= previous:
            break
        trace.append(cost)
        frames, residuals, previous = trial, err, cost
        coeff, incident = update, proposal
    return coeff, incident, trace


def validate_groups(sweeps, groups):
    if len(groups) != len(sweeps) or not 1 <= len(sweeps) <= 32:
        raise ValueError("Inconsistent sweep count")
    for samples, group in zip(sweeps, groups, strict=True):
        if len(group) < 6:
            raise ValueError("Insufficient viewpoints")
        ids = np.asarray([d.index for d in group])
        if (
            len(np.unique(ids)) != len(ids)
            or np.any(ids < 0)
            or np.any(ids >= len(samples.rgb))
            or np.any(samples.held[ids])
            or not samples.training[ids].all()
        ):
            raise ValueError("Invalid, duplicate or reserved angular row")
        for d in group:
            i = d.index
            if not np.allclose(d.W, samples.W[i]) or not np.allclose(d.K, samples.K[i]):
                raise ValueError("Mismatched native cameras")
            if np.max(abs(group[0].v - d.v)) > 0.05:
                raise ValueError("The physical gaze or aperture varies in a static sweep")
            x, y = d.pixels.T
            if not np.array_equal(np.rint(255.0 * d.source).astype("u1"), samples.rgb[i, y, x]):
                raise ValueError("Mismatched source photograph")


@torch.no_grad()
def solve(layout, sweeps, groups):
    validate_groups(sweeps, groups)
    shape, profiles = entrance_shape(groups)
    beam, count = learn_beam(groups, sweeps)
    basis = layout.dictionary(0.59)
    fine_basis = layout.dictionary(0.49)
    values = []
    lobes = []
    report = []
    for group, profile in zip(groups, profiles, strict=True):
        coeff, incident, trace = reconstruct(group, layout, basis, fine_basis, shape, profile, beam)
        lobes.append(incident)
        values.append(coeff)
        report.append(
            {
                "rows": [int(d.index) for d in group],
                "rays": sum(len(d.pixels) for d in group),
                "admitted_mae": trace,
                "trusted": sum(int(np.sum(d.weight > 0.3)) for d in group),
            }
        )
    params = {
        "ids": layout.ids,
        "side": layout.side,
        "poses": np.stack([group[0].v for group in groups]).astype("f"),
        "shape": shape,
        "profiles": profiles,
        "emission": np.stack(lobes),
        "coeff": np.stack(values),
        **beam,
    }
    return params, {"observations": report, "highlights": count, "ellipse": shape.tolist()}


def fit_contact(stage, seq, takes, ocular, *, learn_follow=True, limit=28, extract=None):
    """Use the eager stage's complete physical control vector for each static pose."""
    if stage.net.training or stage.graph is not None or hasattr(stage, "deploy"):
        raise ValueError("Expected an unaccelerated evaluation stage")
    receipt = {"sources": [t.receipt() for t in takes]}
    follow = None
    if learn_follow:
        from .actuation import fit_follow
        from .limbus import refine

        takes, receipt["gaze"] = refine(stage.net, takes)
        bank, sweeps, receipt["actuation"] = fit_follow(stage, seq, takes)
        follow = {"prior": stage.control.d["gaze_follow"], "bank": bank}
    else:
        sweeps = tuple(t.samples for t in takes)
    layout = Layout.actor(stage.net)
    schedule = [sweep.samples(limit).tolist() for sweep in sweeps]
    if extract is None:
        groups = [
            [capture(stage, ocular, layout, sweep, i) for i in ids]
            for sweep, ids in zip(sweeps, schedule, strict=True)
        ]
    else:
        groups = extract(layout, sweeps, schedule)
    if [[d.index for d in group] for group in groups] != schedule:
        raise ValueError("Changed angular training schedule")
    params, receipt["optics"] = solve(layout, sweeps, groups)
    # Only the same already-validated training exposures can enter this pass.
    params.update(fit_angular(Contact(stage.net, params), groups))
    receipt["optics"]["angular_carriers"] = len(params["angular_rows"])
    Contact(stage.net, params)
    return params, follow, receipt

# SPDX-License-Identifier: MIT
"""Fit the semantic jaw/smile surface from calibrated nonreserved GNM samples."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import brentq

from gaussian_head_actor.raw.lower import solve
from gaussian_head_actor.raw.lower_contact import body, measure
from gaussian_head_actor.volumetric.controls import _hinge_amount, _signed_smile

from .reference import Pressure


def smooth(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def descriptors(n, v, origin=None):
    """Millimetres in the upper and lower rigid frames. Lower z is not a camera coordinate."""
    arch = v[:, n.arch]
    ctr = arch.mean(1)
    R = n.localfit @ (arch - ctr[:, None])
    f = n.enamel_finish.contact
    rim = v[:, f.lower_rim].mean(1)
    upr = v[:, f.upper_rim].mean(1)
    local = ((rim - ctr)[:, None] @ R.transpose(1, 2))[:, 0] + n.arch_c
    inc = ((n.inc0 if origin is None else origin) - n.arch_c) @ R + ctr
    initial = measure(n, v)
    observation = initial if origin is None else torch.cat([inc[:, 1:3], initial[:, 2:]], 1)
    return torch.cat([observation, local, inc, rim, upr, (rim[:, 1] - upr[:, 1])[:, None], R.flatten(1)], 1)


@torch.no_grad()
def measured(n, cap, evaluation=False, origin=None):
    seq = cap.sequence
    idx = np.flatnonzero(seq.check == evaluation)
    values = np.full((seq.size, 31), np.nan, "f")
    e = torch.as_tensor(cap.e[idx, :383], dtype=torch.float32)
    if not len(idx):
        raise ValueError("Missing registered observations")
    values[idx] = np.vstack([descriptors(n, body(n, z), origin).numpy() for z in e.split(12)])
    if not np.isfinite(values[idx]).all():
        raise FloatingPointError("Nonfinite GNM measurement")
    return values


def geometry(m, cap):
    middle = 0.5 * (m[:, 15:18] + m[:, 18:21])
    xc = np.einsum("nij,nj->ni", cap.W[:, :3, :3], middle) + cap.W[:, :3, 3]
    scale = cap.K[:, 0, 0] / xc[:, 2]
    return scale, cap.W[:, 2, :3]


def chin_mask(n, origin=None):
    r = n.A.r
    x, y, z = r.V_rest_np.T
    centre = np.mean(x[r.G["lower_lip"]])
    inc = (n.inc0 if origin is None else origin).detach().cpu().numpy()
    return r.G["skin_exterior"] & (np.abs(x - centre) < 13.0) & (y > inc[1] + 24.0) & (z < inc[2] + 26.0)


def local_weights(current, prior):
    # Nearest measured poses are defined in physical width, aperture, incisor and lip space.
    index = [0, 2, 3, 4, 5, 6, 7, 8]
    scales = np.array([8.0, 3.0, 4.0, 3.5, 3.5, 3.5, 4.0, 4.0]) * 0.83
    delta = (current[:, None, index] - prior[None, :, index]) / scales
    cost = np.sum(delta * delta, 2)
    weight = np.exp(-0.75 * (cost - cost.min(1, keepdims=True)))
    return weight / weight.sum(1, keepdims=True)


@torch.no_grad()
def fit(st, cap, measurements, steps=70, split_hinge=True, origin=None):
    n = st.net.requires_grad_(False)
    c = st.control
    r = n.A.r
    d = c.d
    if not {"jaw_knots", "smile_knots", "jaw_surface"}.issubset(d):
        raise ValueError("Requires a calibrated GNM jaw/smile control surface")
    base = d["jaw_surface"].copy()
    tj, ts = d["jaw_knots"], d["smile_knots"]
    if base.shape != (len(tj), len(ts), 182) or not (np.diff(tj) > 0).all() or not (np.diff(ts) > 0).all():
        raise ValueError("Unexpected control surface")
    a, b = np.flatnonzero(tj > 0.54001), np.flatnonzero(ts > 0.10501)
    if min(len(a), len(b)) < 3:
        raise ValueError("Insufficient positive smile and jaw knots")
    i, j = np.meshgrid(a, b, indexing="ij")
    ii, jj = i.ravel(), j.ravel()
    jaws, smiles = tj[ii], ts[jj]

    def inverse(q, s):
        return brentq(lambda v: _signed_smile(q, v) - s, 0.0, 1.0) if d.get("signed_effort", False) else s

    controls = [{"jaw": float(q), "smile": float(inverse(q, s))} for q, s in zip(jaws, smiles, strict=True)]

    def actuate():
        return torch.tensor(np.stack([c(row)[0][:383] for row in controls]), dtype=torch.float32)

    e0 = actuate()
    v0 = body(n, e0)
    m0 = descriptors(n, v0, origin)
    sel = (~cap.sequence.check) & (measurements[:, 21] > 5.0)
    if not np.isfinite(measurements[sel]).all() or sel.sum() < 12:
        raise ValueError("Missing nonreserved open-mouth samples")
    w = local_weights(m0.numpy(), measurements[sel])
    projected = w @ cap.e[sel, 200:382]
    alpha = smooth((jaws - 0.54) / 0.23) * smooth((smiles - 0.105) / 0.47)
    alpha *= 0.57 + 0.43 * smooth((jaws - 0.79) / 0.21)
    u = torch.tensor((projected - e0[:, 200:382].numpy()) * alpha[:, None], dtype=torch.float32)
    proposal = e0 + F.pad(u, (200, 1))
    v1 = body(n, proposal)
    m1 = descriptors(n, v1, origin)
    crown = Pressure(n, origin)
    initial_pressure = crown.violation(v0)
    chin = chin_mask(n, origin)
    _, y, z = r.V_rest_np.T
    iy, iz = (n.inc0 if origin is None else origin)[1:].tolist()
    ext = r.G["skin_exterior"]
    lips = r.G["lower_lip"] | r.G["upper_lip"]
    face = ext & ~lips & ~chin & (y > iy - 47.0) & (y < iy + 18.0)
    high = ext & (y < iy - 36.0)
    tips = r.G["tongue"] & (z < iz + 16.0)
    if not all(np.any(mask) for mask in (chin, high, face, tips)):
        raise ValueError("Insufficient support for inverse articulation")
    target = m0[:, :9].clone()
    target[:, :2] = m1[:, :2]
    tracking = torch.tensor([0.11, 0.06, 2.4, 0.87, 1.03, 0.86, 0.42, 0.18, 0.22])
    registration = torch.tensor([0.12, 1.85, 0.54])
    gain = torch.tensor(np.sqrt(alpha), dtype=torch.float32)[:, None]

    def loss(variable):
        expr = proposal + F.pad(gain * variable, (200, 1))
        v = body(n, expr)
        metric = descriptors(n, v, origin)
        dv = v - v0
        track = ((metric[:, :9] - target).square() * tracking).sum()
        register = ((metric[:, 9:12] - m1[:, 9:12]).square() * registration).sum()
        chin_loss = (
            4.0 * dv[:, chin, 1].mean(1).square().sum() + 0.36 * dv[:, chin].square().mean((1, 2)).sum()
        )
        outside = (
            16.0 * dv[:, high].square().mean((1, 2)).sum() + 0.62 * dv[:, face].square().mean((1, 2)).sum()
        )
        tongue = 0.17 * (v[:, tips] - v1[:, tips]).square().mean((1, 2)).sum()
        collision = 1.5 * (crown.violation(v) - initial_pressure).relu().sum()
        prior = 0.66 * variable[:, :150].square().sum() + 0.8 * variable[:, 150:].square().sum()
        grid = (expr[:, 200:382] - e0[:, 200:382]).reshape(*i.shape, 182)
        roughness = 0.15 * grid.diff(n=2, dim=0).square().sum() + 0.10 * grid.diff(n=2, dim=1).square().sum()
        limits = 35.0 * (expr[:, 200:350].abs() - 3.47).relu().square().sum()
        return track + register + chin_loss + outside + tongue + collision + prior + roughness + limits

    solution = solve(loss, (len(controls), 182), steps)
    desired = proposal + F.pad(gain * solution, (200, 1))
    delta = (desired - e0)[:, 200:382].numpy()
    output = {"surface": np.zeros_like(base)}
    if split_hinge and "jaw_companion" in d:
        # Preserve the actor's independent pucker and tongue authority by applying
        # the peak correction through the same physical jaw companion pathway.
        hinge = np.asarray(
            [_hinge_amount(float(q), float(s)) for q, s in zip(jaws, smiles, strict=True)], "f"
        )
        if np.max(hinge) > 0.95:
            peak = int(np.argmax(hinge))
            axis = delta[peak] / hinge[peak]
            output["companion"] = axis.astype(d["jaw_companion"].dtype)
            delta = delta - hinge[:, None] * axis
    output["surface"][ii, jj] = delta
    old_axis = d.get("jaw_companion")
    try:
        d["jaw_surface"] = base + output["surface"]
        if "companion" in output:
            d["jaw_companion"] = old_axis + output["companion"]
        actual = actuate()
        v = body(n, actual)
        metric = descriptors(n, v, origin)
        diff = metric - m0
        err = float((actual - desired).abs().max())
        if err > 0.003 or not np.isfinite(err):
            raise ValueError(f"Control coupling changed under installation: {err}")
        stats = np.column_stack(
            [
                jaws,
                smiles,
                diff[:, [0, 2, 3, 4]],
                (v - v0)[:, chin, 1].mean(1),
                m0[:, 10],
                metric[:, 10],
                initial_pressure,
                crown.violation(v),
            ]
        )
    finally:
        d["jaw_surface"] = base
        if old_axis is not None:
            d["jaw_companion"] = old_axis
    print(
        "jaw knots",
        len(controls),
        "peak incisor/aperture/width/corner/chin deltas mm",
        stats[-1, 2:7].round(3),
        "wet rim mm",
        stats[-1, 7:9].round(3),
        "control error",
        err,
        flush=True,
    )
    return output, stats

# SPDX-License-Identifier: MIT
"""Smooth one-dimensional correction through the existing free-jaw hinge."""

import numpy as np
import torch
import torch.nn.functional as F

from gaussian_head_actor.raw.lower import solve
from gaussian_head_actor.raw.lower_contact import body
from gaussian_head_actor.volumetric.controls import _hinge_amount, _signed_smile

from .jaw import chin_mask, descriptors
from .reference import Pressure


@torch.no_grad()
def refine(st, cap, m, fit, steps=55, origin=None):
    if "companion" not in fit:
        raise ValueError("Hinge calibration requires an existing jaw companion")
    c, n = st.control, st.net
    n.requires_grad_(False)
    q = [{"jaw": j, "smile": s} for j in (0.87, 0.94, 1.0) for s in (0.25, 0.45, 0.6, 0.78, 0.90, 1.0)]
    peak = len(q) - 1
    q += [{"jaw": j, "smile": 1.0, "nose": 1.0, "brow": -0.6, "squint": 1.0} for j in (0.92, 1.0)]
    coefficients = torch.tensor(
        [_hinge_amount(t["jaw"], _signed_smile(t["jaw"], t["smile"])) for t in q], dtype=torch.float32
    )[:, None]
    baseline = torch.tensor(np.stack([c(t)[0][:383] for t in q]))
    v0 = body(n, baseline)
    m0 = descriptors(n, v0, origin)
    # An aperture corridor from actual registered wide smiles. A single incisal displacement
    # must work continuously from relaxed to peak smile, including positive cheek pressure.
    nominal = m0[peak].numpy()
    keep = (
        (~cap.sequence.check)
        & (m[:, 3] > nominal[3] - 2.5)
        & (np.abs(m[:, 4] - nominal[4]) < 2.8)
        & (m[:, 2] > 0.78 * nominal[2])
    )
    if np.sum(keep) < 8:
        raise ValueError("Insufficient support for a measured smile-opening corridor")
    aperture = float(np.percentile(m[keep, 2], 90))
    grow = float(np.clip(aperture - nominal[2], 0.0, 2.4))
    old = c.d["jaw_companion"]
    start = torch.tensor(fit["companion"], dtype=torch.float32)

    def evaluate(axis):
        # Evaluate the exact controller, including saturation under nose compression.
        # The free hinge is affine before componentwise clipping for these controls.
        try:
            c.d["jaw_companion"] = old + axis.detach().numpy()
            native_e = torch.tensor(np.stack([c(t)[0][:383] for t in q]))
        finally:
            c.d["jaw_companion"] = old
        bound = torch.tensor([3.5] * 150 + [14.0] * 32)
        active = (native_e[:, 200:382].abs() < bound - 1.0e-6).to(torch.float32)
        e = native_e + F.pad(coefficients * active * (axis - axis.detach()), (200, 1))
        v = body(n, e)
        return e, v, descriptors(n, v, origin)

    _, v1, m1 = evaluate(start)
    crown = Pressure(n, origin)
    native = crown.violation(v0)
    chin = chin_mask(n, origin)
    x, y, z = n.A.r.V_rest_np.T
    ix, iy, iz = (n.inc0 if origin is None else origin).numpy()
    skin = n.A.r.G["skin_exterior"]
    jawband = skin & (np.abs(x - ix) < 16.0) & (y > iy + 21.0) & (y < iy + 42.0) & (z < iz + 21.0)
    cheek = (
        skin
        & (np.abs(x - ix) > 21.0)
        & (np.abs(x - ix) < 53.0)
        & (y > iy - 48.0)
        & (y < iy - 13.0)
        & (z < iz + 22.0)
    )
    high = skin & (y < iy - 36.0)
    # Avoid overexpressing a held smile with the nose wrinkled. A healthy contact margin
    # should coexist with jaw opening and a stationary upper reference.
    target = m0[:, :9].clone()
    target[:, 0:2] = m1[:, 0:2]
    target[:, 2] += coefficients[:, 0] * grow
    target[:, 5] -= coefficients[:, 0] * grow * 0.62
    target[:, 6] += coefficients[:, 0] * grow * 0.38
    weights = torch.tensor([0.28, 0.1, 3.2, 1.3, 1.5, 1.05, 0.67, 0.27, 0.28])

    def loss(u):
        e, v, b = evaluate(start + u)
        dv = v - v0
        follow = ((b[:, :9] - target).square() * weights).sum()
        edge = 1.9 * (b[:, 10] - m1[:, 10]).square().sum() + 0.3 * (b[:, 11] - m1[:, 11]).square().sum()
        outside = (
            10.0 * dv[:, high].square().mean((1, 2)).sum() + 0.5 * dv[:, cheek].square().mean((1, 2)).sum()
        )
        guard = 2.8 * dv[:, chin, 1].mean(1).square().sum() + 1.3 * dv[:, jawband, 1].mean(1).square().sum()
        solid = 6.7 * (crown.violation(v) - native).relu().sum()
        limits = 50.0 * (e[:, 200:350].abs() - 3.47).relu().square().sum()
        return follow + edge + outside + guard + solid + limits + 0.34 * u.square().sum()

    axis = start + solve(loss, (182,), steps)
    e, v, b = evaluate(axis)
    try:
        c.d["jaw_companion"] = old + axis.numpy()
        actual = torch.tensor(np.stack([c(t)[0][:383] for t in q]))
    finally:
        c.d["jaw_companion"] = old
    err = float((actual - e).abs().max())
    if err > 0.004:
        raise ValueError("Hinge interaction changed under installation")
    diff = b - m0
    values = np.column_stack(
        [
            [t["jaw"] for t in q],
            [t["smile"] for t in q],
            [t.get("nose", 0.0) for t in q],
            coefficients[:, 0],
            m0[:, 2],
            m1[:, 2],
            b[:, 2],
            m0[:, 10],
            m1[:, 10],
            b[:, 10],
            diff[:, 3],
            diff[:, 4],
            (v - v0)[:, chin, 1].mean(1),
            native,
            crown.violation(v1),
            crown.violation(v),
        ]
    )
    print(
        "hinge support",
        int(np.sum(keep)),
        "p90 opening",
        round(aperture, 3),
        "peak old/proposal/refined",
        values[peak, 4:10].round(3),
        "contact penalty",
        values[peak, -3:].round(4),
        flush=True,
    )
    return axis.numpy(), values

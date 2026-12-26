# SPDX-License-Identifier: MIT
"""Optional CPU calibration for the cheek, lower lid and smile fold.

The first positive jaw knot in the canthus bank comes from a held grin.
At that knot a moving broad smile can carry substantially more cheek lift.
Fit the material and motion from one shared moving-grin donor, with separate
protection for the lid rim, upper face and mouth. Existing runtime fields only.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import minimize

from ..volumetric.controls import _ease_f
from ..volumetric.hooks import _canthus_recipe
from .actuation_motion import _smooth
from .lower import _controller
from .lower_contact import body, measure
from .upper import witnesses


def _active_grin(evidence, sequence, *, net=None, bounds=None):
    """Use the same training-only table as the rest of the mouth controls."""
    if evidence is None:
        raise ValueError("Expected complete head performance evidence")
    e = evidence
    valid = e.open & (np.abs(e.turn) < .18) & (e.gap > .125) & (e.width > .65) & (e.eye > .10)
    score = (np.abs(e.gap - .17) - .2 * e.width - .18 * e.rise +
             .1 * np.abs(e.turn) + .28 * np.abs(e.lift))
    eligible = np.flatnonzero(valid)
    if len(eligible) < 2 or not np.isfinite(score[eligible]).all():
        raise ValueError("Insufficient open-eyed smiling views")
    ranked = eligible[np.argsort(score[eligible], kind="stable")]
    primary = e.rows[ranked[e.take[ranked] < 5]]
    if sequence.check[primary].any():
        raise ValueError("Held smile donor")

    def mean(selected):
        expr = e.e[selected]
        weight = 1 / (.75 + np.linalg.norm(expr - np.median(expr, axis=0), axis=1))
        pose = np.average(np.c_[expr, e.g[selected]], axis=0, weights=weight).astype("f")
        if pose.shape != (385,) or not np.isfinite(pose).all():
            raise ValueError("Invalid moving grin")
        return pose

    selected = ranked[:8]
    witness = mean(selected)
    if bounds is not None:
        # A similar projected gap can describe quite different 3D mouth
        # openings. If the image-ranked donor misses this subject's interval,
        # select again within it using only the same training table.
        held, laugh = bounds
        if not held < _aperture(net, witness[None, :383])[0] < laugh:
            gaps = _aperture(net, e.e[ranked])
            selected = ranked[(gaps > held) & (gaps < laugh)][:8]
            if len(selected) < 2:
                raise ValueError("No training grin between quiet and laughing openings")
            witness = mean(selected)
    return witness, [[e.names[e.take[i]], int(e.f[i])] for i in selected]


def _regions(rig):
    x, y, z = rig.V_rest_np.T
    g = rig.G
    side = np.abs(x - x[g["lower_lip"]].mean())

    def band(a, b, left=21., right=48., depth=-50.):
        return g["skin_exterior"] & (side > left) & (side < right) & (y > a) & (y < b) & (z < depth)

    return {
        "high": np.concatenate([upper for upper, _ in rig.eye_rims]),
        "low": np.concatenate([lower for _, lower in rig.eye_rims]),
        "lid": band(8, 18), "malar": band(15, 32), "cheek": band(32, 53),
        "brow": band(-31, -12, 12, 49), "upper": band(-6, 3), "chin": band(103, 118, 0, 16, -60),
        "arch": g["lower_teeth_and_gums"], "lips": g["upper_lip"] | g["lower_lip"],
        "tongue": g["tongue"], "sock": g["mouth_sock"], "rest": g["skin_exterior"],
        "neck": g["skin_exterior"] & (y > 83), "bridge": band(-4, 42, 0, 10),
        "eye": band(-8, 12, 10, 55, np.inf),
        "inner": band(18, 37, 14, 26), "fold": band(34, 65, 18, 36, -61),
        "wet": np.r_[rig.sticky_up.numpy(), rig.sticky_lo.numpy()].ravel(),
    }


def _metric(rig, rows, bands, weights):
    basis = rig.B_exp[rows].reshape(-1, len(rig.V_rest_np), 3).numpy().astype(float)
    result = np.zeros((len(basis), len(basis)))
    for key, weight in weights.items():
        block = basis[:, bands[key]].reshape(len(basis), -1)
        if not block.shape[1]:
            raise ValueError(f"Missing smile region {key}")
        result += weight * (3. / block.shape[1]) * (block @ block.T)
    return result


def _pressure(rig, bands, base, active):
    """Project the open-smile pressure while protecting brow, upper lid and cheek travel at closure."""
    match = _metric(rig, slice(0, 200), bands, {"lid": 4, "low": 10})
    lock = _metric(rig, slice(0, 200), bands, {
        "brow": 32, "high": 160, "upper": 20, "bridge": 5, "eye": 1., "rest": 2, "malar": 22, "cheek": 8})
    normal = match + (lock + np.eye(200) * .07)
    rhs = match @ (active[:200] - base)

    def objective(x):
        return .5 * x @ normal @ x - rhs @ x, normal @ x - rhs

    init = np.linalg.solve(normal, rhs)
    result = minimize(objective, init, jac=True, method="L-BFGS-B",
                      bounds=list(zip(-3.485 - base, 3.485 - base, strict=True)),
                      options={"maxiter": 1024, "ftol": 1e-11, "gtol": 1e-8})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Open-smile pressure fit failed")
    return np.clip(result.x + base, -3.49, 3.49).astype("f")


def _curl(difference, prior, knots, match, lock, tangent):
    """Keep the whole path on the same set of unsaturated coefficients."""
    normal = match + lock + np.eye(len(match)) * .05
    smooth = _smooth(len(knots), .06)
    envelope = np.array([_ease_f(j / .55) for j in knots])[:, None]
    free = np.ones(len(match), dtype=bool)
    while np.any(free):
        system = normal[np.ix_(free, free)]
        gain = np.linalg.solve(system, match[free]).T
        # Minimum-energy displacement in the nullspace of the deployed wet
        # aperture and incisor witnesses. Drop any duplicate constraints.
        jac = tangent[:, free]
        adjoint = np.linalg.solve(system, jac.T)
        complement = np.linalg.pinv(jac @ adjoint, rcond=1e-7, hermitian=True)
        gain -= (gain @ jac.T) @ complement @ adjoint.T
        shift = np.zeros_like(difference, dtype=float)
        shift[:, free] = difference @ gain
        shift = (smooth @ shift) * envelope
        saturated = free & np.any(np.abs(prior + shift) > 3.49, axis=0)
        if not saturated.any():
            return shift
        free[saturated] = False
    raise ValueError("No free cheek channels")


def _aperture(net, poses):
    poses = torch.tensor(poses, dtype=torch.float32)
    return torch.cat([measure(net, body(net, row))[:, 2] for row in poses.split(12)]).numpy()


@torch.enable_grad()
def _mouth_tangent(net, expressions):
    poses = torch.tensor(expressions, dtype=torch.float32, requires_grad=True)
    landmarks = measure(net, body(net, poses))
    rows = [
        torch.autograd.grad(landmarks[:, k].sum(), poses, retain_graph=True)[0][:, 200:350]
        for k in (0, 2, 3, 4, 5)
    ]
    return torch.cat(rows).numpy().astype(float)


def _cheek_surface(net, actions, bands, held, finish):
    """Project the moving-smile correction onto cheek skin, holding jaw, mouth and tongue."""
    rig = net.A.r
    c = _controller(actions)
    knots = actions["jaw_knots"]
    drives = np.stack([c(jaw=j, smile=1.)[0] for j in knots])
    captures = actions["canthus_poses"][[0, 2, 3], :383]
    aperture = _aperture(net, np.vstack([captures, drives]))
    if not (np.diff(aperture[:3]) > 0.).all():
        raise ValueError("Need ordered closed, smiling and laughing apertures")
    match = _metric(rig, slice(200, 350), bands, {"malar": 2, "cheek": 12, "fold": 4, "inner": 2})
    lock = _metric(rig, slice(200, 350), bands, {
        "arch": 200, "lips": 200, "wet": 250, "tongue": 18, "sock": 30, "neck": 30, "bridge": 2, "rest": 2, "chin": 32})
    donors = np.stack([np.interp(aperture[3:], aperture[:3], v) for v in captures[:, 200:350].T], 1)
    base = drives[:, 200:350]
    opening = int(np.argmin(np.abs(aperture[3:] - finish)))
    jac = _mouth_tangent(net, drives[[opening, -1]])
    shift = _curl(donors - base, base, knots, match, lock, jac)
    # Recruit extra curl between quiet and active grins. Diffusion preserves the endpoints.
    phase = (aperture[3:] - held) / (finish - held)
    gate = _smooth(len(knots), .046) @ np.array([_ease_f(t) for t in phase])
    shift *= gate[:, None]
    strength = np.array([s * _ease_f(s) for s in actions["smile_knots"]])
    table = actions["jaw_surface"].copy()
    table[:, :, :150] += shift[:, None, :] * strength[None, :, None]
    return table


def _phased(net, poses, active, base):
    """Quiet opening, moving grin and full laugh form three measured effort landmarks."""
    held, grin, laugh = _aperture(net, np.stack([poses[1, :383], active[:383], poses[3, :383]]))
    if not held < grin < laugh:
        raise ValueError("Moving grin must lie between quiet grin and full laugh")
    share = float((grin - held) / (laugh - held))
    targets = poses.copy()
    # Use the existing fixed canthus curve. Transport its first shoulder from
    # the aligned expression and preserve the original closed, laugh and squint donors.
    coeff, _, _ = _canthus_recipe(torch.tensor([1., .30, 0., 0.]), aligned=True)
    targets[1] = coeff[0, :4].numpy() @ poses[:4]
    targets[2] = poses[1] + share * (active - poses[1])
    lid = base + share * (active[:200] - base)
    return targets, lid, held, float(grin), float(laugh)


def _drive_landmarks(net, actions):
    control = _controller(actions)
    poses = [control(jaw=j, smile=s)[0] for j in actions["jaw_knots"] for s in (.5, .75, 1.)]
    x = torch.tensor(np.stack(poses), dtype=torch.float32)
    return torch.cat([measure(net, body(net, row)) for row in x.split(12)]).numpy()


@torch.no_grad()
def fit_cheek(net, cap, actions, evidence):
    """Return changes for one actor and a receipt. Never modify the source bank."""
    if evidence is None:
        raise ValueError("Expected complete head performance evidence")
    aligned = np.asarray(actions.get("canthus_aligned"))
    if aligned.ndim or aligned.dtype.kind != "b" or not aligned.item():
        raise ValueError("Expected unmodified aligned canthus controls")
    shapes = {"canthus_poses": (8, 385), "smile_pressure": (200,), "jaw_surface": (81, 81, 182),
              "jaw_knots": (81,), "smile_knots": (81,)}
    for key, shape in shapes.items():
        v = np.asarray(actions.get(key))
        if v.shape != shape or v.dtype.kind != "f" or not np.isfinite(v).all():
            raise ValueError(f"Missing or invalid smile controls in {key}")
    for key in ("smile_knots", "jaw_knots"):
        if not np.allclose(actions[key], np.linspace(0., 1., 81)):
            raise ValueError(f"Expected regularized {key}")
    poses = actions["canthus_poses"]
    base = actions["smile_pressure"]
    # Reconstruct all upper-face donors from this registered split, including
    # the quiet held grin. Never let a foreign bank set the response endpoints.
    expected = witnesses(cap, evidence=evidence)["canthus_poses"]
    if not np.allclose(poses, expected, atol=1e-6, rtol=0.):
        raise ValueError("Actor cheek controls do not match registered training donors")
    bounds = _aperture(net, poses[[1, 3], :383])
    active, rows = _active_grin(evidence, cap.sequence, net=net, bounds=bounds)
    targets, lid, held, grin, laugh = _phased(net, poses, active, base)
    bands = _regions(net.A.r)
    fields = {
        "canthus_poses": targets,
        "canthus_aligned": np.bool_(False),
        "smile_pressure": _pressure(net.A.r, bands, base, lid),
        "jaw_surface": _cheek_surface(net, actions, bands, held, grin),
    }
    if not all(np.isfinite(value).all() for value in fields.values()):
        raise ValueError("Nonfinite cheek response")
    # Re-evaluate after interpolation, clipping, and the articulated jaw.
    # The tangent only constrains the first derivative at two openings.
    before = _drive_landmarks(net, actions)
    after = _drive_landmarks(net, dict(actions, **fields))
    peak = np.abs(after - before).max(0)
    if not np.isfinite(peak).all() or peak[2] > .5:
        raise ValueError("Cheek correction did not preserve wet lip aperture")
    return fields, {
        "donors": rows,
        "opening_mm": {"held": float(held), "moving": grin, "laugh": laugh},
        "peak_aperture_change_mm": float(peak[2]),
        "peak_incisor_change_mm": float(peak[0]),
    }

"""Lower-face calibration from the registered nine-take protocol and the learned Dental response.

All sample numbers are relative to their take. No controller field refers back to video,
driver rows or a checkpoint at playback time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from ..volumetric.controls import VolumetricController
from .lower_contact import Bite, Crown, body, measure


def bank(cap, take, start, end=None):
    """Mean of a known, inclusive calibration interval. Never interpolate across validation."""
    if not 1 <= take <= len(cap.sequence.ranges):
        raise ValueError(f"Missing calibration take {take}")
    a, b = cap.sequence.ranges[take - 1]
    end = start if end is None else end
    if not 0 <= start <= end < b - a:
        raise ValueError(f"Missing calibration interval {(take, start, end)}")
    section = slice(a + start, a + end + 1)
    if cap.sequence.check[section].any():
        raise ValueError(f"Held-out lower control donor {(take, start, end)}")
    return cap.e[section, :383].mean(0).astype("f")


def _controller(actions):
    # The public controller constructor opens the final actions file, which does not
    # yet exist while calibrating. Use the identical command and bound functions.
    c = VolumetricController.__new__(VolumetricController)
    c.muscles = False
    c.d = dict(actions)
    c.xr = actions["xr"]
    c.names = actions["names"].tolist()
    c.zero = np.zeros(383, "f")
    c.both = c.xr[:-1] + c.xr[1:]
    return c


def gram(matrix, weight=1.):
    rows = matrix.reshape(len(matrix), -1)
    if not rows.shape[1]:
        raise ValueError("Missing anatomical support in GNM neutral mesh")
    return (3. * weight / rows.shape[1]) * (rows @ rows.T)


def solve(loss, shape, steps, *, tol=1e-7):
    """Differentiate with respect to calibration parameters only, leaving model state alone."""
    @torch.enable_grad()
    def value(x):
        z = torch.tensor(x, dtype=torch.float32).reshape(shape).requires_grad_()
        objective = loss(z)
        grad, = torch.autograd.grad(objective, z)
        if not (torch.isfinite(objective) and torch.isfinite(grad).all()):
            raise FloatingPointError("Non-finite lower-face constraint")
        return objective.item(), grad.detach().flatten().numpy().astype(float)

    result = minimize(value, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"maxiter": steps, "ftol": tol, "gtol": 1e-4})
    if not np.isfinite(result.fun):
        raise FloatingPointError("Lower-face calibration diverged")
    return torch.tensor(result.x.reshape(shape), dtype=torch.float32)


def _jaw_surface(net, c, crown, steps):
    jaws = np.array([0., .16, .30, .44, .54, .605, .665, .727, .79, .90, 1.])
    smiles = np.array([.105, .25, .5, .75, 1.])
    mapped = [0., .029, .09, .216, .353, .446, .53, .605, .681, .765, .856]
    j, s = (x.ravel() for x in np.meshgrid(jaws, smiles, indexing="ij"))
    base = np.stack([c(jaw=t)[0] for t in j])
    seed = np.stack([c(jaw=t, smile=u)[0] for t, u in zip(j, s)])
    full = np.stack([c(jaw=t, smile=1.)[0] for t in np.interp(j, jaws, mapped)])
    seed[:, 200:382] = (base + s[:, None] * (full - base))[:, 200:382]
    base, seed = torch.from_numpy(base), torch.from_numpy(seed)
    # Design targets are physical distances in the canonical frame, relative to the
    # actor's reference incisor and the measured opening of the closed smile.
    incisal_lift = [.70, .70, .85, 1.02, 1.27, 1.48, 1.80, 2.25, 3.14, 5.90, 10.25]
    opening = [0., .30, 1.15, 4.15, 7.45, 9.65, 11.75, 13.90, 15.75, 18.30, 21.65]
    inc = net.inc0[1] + torch.tensor(np.interp(j, jaws, incisal_lift), dtype=torch.float32)
    h0 = measure(net, body(net, seed))
    h = h0[len(smiles) - 1, 2].clamp(.5, 2.5) + torch.tensor(np.interp(j, jaws, opening), dtype=torch.float32)
    rest = measure(net, body(net, base[::len(smiles)])).repeat_interleave(len(smiles), 0)
    j, s = (torch.tensor(t, dtype=torch.float32) for t in (j, s))
    goal = h0.clone()
    goal[:, 0] = torch.lerp(rest[:, 0], inc, s) + (1.4 * j**4 - .18) * (4 * s * (1 - s))
    goal[:, 2] = torch.lerp(rest[:, 2], h, s) - 4.4 * j**6 * (4 * s * (1 - s))
    goal[:, 3] += 2.3 * s * j**4
    goal[:, 4] -= 1.8 * s * j**4
    goal[:, 7] += .25 * (goal[:, 2] - h0[:, 2])
    goal[:, 8] += .85 * (goal[:, 2] - h0[:, 2])
    shift = 2. * s.square() * torch.exp(-((j - .79) / .143).square())
    goal[:, 5] += shift
    goal[:, 7] += .79 * shift
    goal[:, 8] += .90 * shift
    r = net.A.r
    basis = r.B_exp[200:382].reshape(182, -1, 3).numpy()
    prior = np.eye(182)
    for name, w in (("upper_lip", .45), ("lower_lip", .15), ("mouth_sock", .12), ("tongue", .13)):
        prior += gram(basis[:, r.G[name]].astype(float), w)
    prior += gram(basis[:, r.G["skin_exterior"] & (r.V_rest_np[:, 1] > 18.)].astype(float), .32)
    transform = torch.tensor(np.linalg.inv(np.linalg.cholesky(prior)), dtype=torch.float32)
    bite = Bite(net, crown)
    weights = torch.tensor([1., .04, 1.25, .14, .11, .25, 0., .10, .10])

    def loss(z):
        e = seed + F.pad(z @ transform, (200, 1))
        v = body(net, e)
        grid = z.reshape(len(jaws), len(smiles), -1)
        bend = .21 * grid.diff(n=2, dim=0).square().sum()
        bend += .35 * F.pad(grid, (0, 0, 1, 0)).diff(n=2, dim=1).square().sum()
        fit = ((measure(net, v) - goal).square() * weights).sum()
        limit = 50. * (e[:, 200:350].abs() - 3.43).relu().square().sum()
        return (.135 * z.square().sum() + bend + fit + limit
                + crown.violation(v).sum() + 1.6 * bite.cost(v).sum())

    delta = solve(loss, (len(j), 182), steps) @ transform
    grid = (seed[:, 200:382] - base[:, 200:382] + delta).view(len(jaws), len(smiles), 182)
    return {"jaw_from_rest": np.float32(1), "jaw_surface": F.pad(grid, (0, 0, 1, 0)).numpy(),
                "jaw_knots": jaws, "smile_knots": np.r_[0., smiles]}


def _open_wet_line(net, grid):
    """Allow lip clearance on the last two jaw knots without translating the teeth."""
    r, g = net.A.r, net.A.r.G
    x, y, z = r.V_rest_np.T
    b = r.B_exp[200:350].reshape(150, -1, 3).numpy().astype(float)
    jaw = b[:, g["lower_teeth_and_gums"]].reshape(150, -1)
    _, vectors = np.linalg.eigh(jaw @ jaw.T)
    null = vectors[:, :-7]
    q, rhs = .018 * np.eye(150), np.zeros(150)
    for mask, w in [(g["skin_exterior"] & (y > 19), .29), (g["upper_lip"], 1.1), (g["tongue"], .48),
                    (g["mouth_sock"], .26), (r.sticky_up.numpy().ravel(), .55)]:
        q += gram(b[:, mask], w)
    # Use the actual painted lower lip triangles. Sparse rest fields may lack enough
    # anterior samples, in which case the model's own central wet rim defines the target.
    a = net.A
    xyz = a.x.detach().numpy()
    keep = (a.part.numpy() == 5) & (abs(xyz[:, 0] - 5.) < 6) & (xyz[:, 2] < -94) & (xyz[:, 1] < 76)
    strip = r.F_np[a.b[keep].numpy()].ravel() if keep.any() else r.sticky_lo.reshape(5, 19)[:, 7:12].numpy().ravel()
    for mask, w, dy in [(g["lower_lip"], 1.6, .95), (r.sticky_lo.numpy().ravel(), 1.24, .95),
                        (g["mouth_sock"] & (y > 74.1) & (z < -79), .48, .83), (strip, 2.6, 1.)]:
        t = ((abs(x[mask] - 5.) - 5.) / 17.).clip(0, 1)
        taper = 1 - t * t * (3 - 2 * t)
        scale = np.asarray([.68, 1., .85])
        u = (b[:, mask] * scale).reshape(150, -1)
        if not u.shape[1]:
            continue
        goal = taper[:, None] * [0., dy, .14] * scale
        q += gram(u, w)
        rhs += (3 * w / u.shape[1]) * (u @ goal.ravel())
    direction = null @ np.linalg.solve(null.T @ q @ null, null.T @ rhs)
    gain = direction @ b[:, strip, 1].mean(1)
    if gain < .05:
        raise ValueError("Unable to isolate lower wet rim from jaw motion")
    profile = np.array([[0., .46, .98, 1.19, .84, 0.], [0., 1.21, 2.72, 3.21, 1.94, 0.]])
    grid[-2:, :, :150] += profile[:, :, None] * (direction / gain)


def _companion(net, cap, *, evidence=None):
    """Measured arch depth per millimetre across four takes plus coordinated tongue retreat."""
    if evidence is not None:
        # Measure the same jaw-depth axis independently across jaw, rounded,
        # smiling and held poses. Unchanged arch height receives zero weight.
        mean = evidence.mean

        def held(k):
            return cap.e[cap.sequence.training(k)].mean(0)

        poses = np.stack([mean("jaw_full"), mean("jaw_mid"), mean("deep"), mean("hold"),
                          mean("laugh"), mean("teeth"), held(8), held(7)])
    else:
        pairs = [((2, 77), (2, 79)), ((4, 90), (4, 94)), ((5, 182), (5, 184)), ((8, 37), (7, 32))]
        poses = np.stack([bank(cap, *p) for pair in pairs for p in pair])
    height = measure(net, body(net, torch.from_numpy(poses)))[:, 0].numpy()
    span = height[::2] - height[1::2]
    weights = np.array([.34, .19, .26, .21]) * (np.abs(span) > .25)
    if not weights.sum():
        raise ValueError("No measured incisal separation in lower jaw calibration takes")
    diff = (poses[::2, 200:350] - poses[1::2, 200:350]).astype(float)
    axis = (weights / weights.sum()) @ (diff / np.where(weights, span, 1.)[:, None])
    r = net.A.r
    b = r.B_exp[200:350].reshape(150, -1, 3).numpy().astype(float)
    field = (axis @ b.reshape(150, -1)).reshape(-1, 3)
    q, rhs = .018 * np.eye(150), .011 * axis
    g = r.G
    x, y, z = r.V_rest_np.T
    face, lower = g["skin_exterior"], g["lower_lip"]
    u = r.sticky_up.reshape(5, 19).numpy()
    l = r.sticky_lo.reshape(5, 19).flip(1).numpy()

    def match(mask, weight, delta=None, scale=(1., 1., 1.)):
        if mask.dtype == bool and not mask.any():
            return
        a = (b[:, mask] * scale).reshape(150, -1)
        q[:] += gram(a, weight)
        goal = field[mask] if delta is None else np.broadcast_to(delta, field[mask].shape)
        rhs[:] += (3. * weight / a.shape[1]) * (a @ (goal * scale).ravel())

    match(g["lower_teeth_and_gums"], 24.)
    match(face & (abs(x - 5) < 12) & (y > 96) & (z < -63), 2.7, scale=(.4, 1., .9))
    match(g["tongue"], 1.)
    match(face & (y > 86) & (z < -35), 1.7)
    match(g["mouth_sock"], .32)
    for ids, w in [(g["upper_lip"], 3.4), (u.ravel(), 1.8), (face & (y < 73), 1.4),
                   (face & (y < 94) & (abs(x - 5) > 21), 1.)]:
        match(ids, w, 0.)
    match(np.r_[u[:, [0, -1]].ravel(), l[:, [0, -1]].ravel()], 8., 0., (.86, 1., .68))
    for ids, w in [(lower, 2.8), (l.ravel(), 2.1), (lower & (abs(x - 5) < 7) & (z < -86), 5.3)]:
        t = ((abs(x[ids] - 5) - 5) / 14).clip(0, 1)
        goal = (1 - t * t * (3 - 2 * t))[:, None] * [0., .72 * .28 + .28 * .50, .22]
        match(ids, w, goal, (.45, 1., .83))
    jaw = np.linalg.solve(q, rhs)
    tongue = g["tongue"]
    r0 = np.hypot(x[tongue] - 5, z[tongue] + 49)
    t = ((r0 - 8) / 16).clip(0, 1)
    depth = .19 + .81 * t * t * (3 - 2 * t)
    a = r.B_exp[350:382].view(32, -1, 3).numpy()[:, tongue].reshape(32, -1).astype(float)
    retract = np.linalg.solve(a @ a.T + .22 * np.eye(32), a[:, 2::3] @ depth)
    return np.r_[jaw * 4.3, retract * 2.5].astype("f")


@torch.no_grad()
def balance_opening(net, c, crown, steps=60):
    """Balance mandibular excursion against the wet opening during a broad smile."""
    from ..volumetric.controls import _hinge_amount, _signed_smile

    # Evaluate with the same signed effort and attenuation as the live rig.
    probes = [(a, b) for a in (0.84, 0.90, 0.95, 1.0) for b in (0.25, 0.5, 0.75, 1.0)]
    gain = torch.tensor([_hinge_amount(a, _signed_smile(a, b)) for a, b in probes], dtype=torch.float32)[
        :, None
    ]
    base = torch.from_numpy(np.stack([c(jaw=a, smile=b)[0][:383] for a, b in probes]))
    ref = body(net, base)
    init = measure(net, ref)
    extremes = body(net, torch.from_numpy(np.stack([c(jaw=t)[0][:383] for t in (0.0, 1.0)])))
    target = measure(net, extremes)[:, 0]
    drop = target[1] - target[0]
    # For the fully open command keep roughly seven tenths of the measured
    # lower incisor travel. This is a design target. Do not force a fixed
    # mandible, change a smaller smile opening, or add more than 6 mm.
    correction = (0.72 * drop + target[0] - init[-1, 0]).clamp(0.0, 6.0)
    if correction < 0.1:
        return c.d["jaw_companion"].copy()
    r = net.A.r
    x, y, z = r.V_rest_np.T
    chin = r.G["skin_exterior"] & (abs(x - np.mean(x[r.G["lower_lip"]])) < 13) & (y > 96) & (z < -63)
    if not chin.any():
        raise ValueError("No lower chin vertices")
    jaw = torch.from_numpy(c.d["jaw_companion"])
    # Keep corner, lip and aperture targets unchanged as the mandible descends.
    # Only the 150 lower-expression modes can change. The tongue has separate controls.
    targets = init.clone()
    targets[:, 0] += correction * gain[:, 0]
    targets[:, 1] += correction * gain[:, 0] * 0.30
    chin_target = ref[:, chin, 1].mean(1) + 0.79 * correction * gain[:, 0]
    weights = torch.tensor([1.9, 0.15, 1.05, 0.29, 0.49, 0.58, 0.28, 0.14, 0.18])
    envelope = crown.violation(ref)
    exterior = r.G["skin_exterior"] & (y < 77)

    def loss(delta):
        pose = base + F.pad(gain * delta, (200, 33))
        v = body(net, pose)
        metric = measure(net, v)
        fit = ((metric - targets).square() * weights).sum()
        face = (v[:, exterior] - ref[:, exterior]).square().mean((1, 2))
        tracking = (v[:, chin, 1].mean(1) - chin_target).square().sum()
        limits = (pose[:, 200:350].abs() - 3.48).relu().square().sum()
        tongue = (v[:, r.G["tongue"]] - ref[:, r.G["tongue"]]).square().mean((1, 2))
        pressure = (crown.violation(v) - envelope).relu()
        return (
            fit
            + tracking
            + 6.0 * face.sum()
            + 0.09 * tongue.sum()
            + 0.042 * delta.square().sum()
            + 52.0 * limits
            + 2.5 * pressure.sum()
        )

    axis = solve(loss, (150,), steps)
    return (jaw + F.pad(axis, (0, 32))).numpy()


@torch.no_grad()
def lower_controls(ctx, cap, actions, *, evidence=None, net=None, jaw_steps=82, bridge_steps=75, lateral_steps=5):
    """Fit the nine lower-control arrays. Pass a restored CPU Dental model to reuse its weights."""
    from .lower_purse import purse
    from .lower_side import lateral

    if net is None:
        from ..volumetric.loader import restore_volumetric_model
        net = restore_volumetric_model(ctx, device="cpu")
    if not hasattr(net, "articulate") or net.A.r.V_rest.device.type != "cpu":
        raise ValueError("Lower controls require a CPU Dental checkpoint")
    if min(jaw_steps, bridge_steps, lateral_steps) < 1:
        raise ValueError("All lower-face calibration passes must be enabled")
    c = _controller(actions)
    pressure = (evidence.mean("hold") if evidence is not None else bank(cap, 1, 154, 169))[200:382].copy()
    crown = Crown(net)
    fields = _jaw_surface(net, c, crown, jaw_steps)
    c.d.update(fields)
    fields.update(purse(net, c, cap, crown, bridge_steps, evidence=evidence))
    _open_wet_line(net, fields["jaw_surface"])
    fields.update(lip_pressure=pressure, jaw_companion=_companion(net, cap, evidence=evidence))
    c.d.update(fields, signed_effort=True)
    fields["lateral_axes"] = lateral(net, c, cap, crown, lateral_steps)
    fields["jaw_companion"] = balance_opening(net, c, crown)
    if not all(np.isfinite(a).all() for a in fields.values()):
        raise FloatingPointError("Non-finite lower-face controller")
    return fields

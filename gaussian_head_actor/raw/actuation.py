"""Fit the full-head command surface in the final Dental response, in mm."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.loader import restore_volumetric_model
from .pipeline import _write
from .lower import _controller, gram, solve
from .lower_contact import Bite, Crown, body, measure


def _ease(x):
    y = np.clip(x, 0., 1.)
    return y * y * (3. - 2. * y)


def smile_motion(net, actions, steps=76):
    """Restore upper-lip eversion before full jaw extension.

    A wet opening constraint alone allows both lips to descend together.
    Recover the trajectory of the *upper* lip from this subject's tooth
    display and laugh. Preserve the hinge path and check both arches in
    the deformed field. The fit modifies only the existing jaw-smile table.
    """
    c = _controller(actions)
    J, S = actions["jaw_knots"], actions["smile_knots"]
    rows, cols = np.flatnonzero(J >= .44), np.flatnonzero(S >= .25)
    j, s = [a.flatten() for a in np.meshgrid(J[rows], S[cols], indexing="ij")]
    input_e = torch.from_numpy(np.stack([c(jaw=a, smile=b)[0][:383] for a, b in zip(j, s)]))
    anchors = torch.from_numpy(np.stack([actions[key] for key in ("teeth", "laugh")]))
    motion = body(net, input_e)
    target = body(net, anchors)
    current = measure(net, motion)
    r = net.A.r
    region = r.G["upper_lip"]
    # Aim for the photographed smile at the same jaw effort. A signed
    # smile contracts at low effort, so fade away before the neutral axis.
    transition = torch.tensor(_ease((j - .46) / .32), dtype=torch.float32)[:, None, None]
    desired = torch.lerp(target[:1, region], target[1:, region], transition)
    driver = torch.tensor(_ease((j - .37) / .34) * _ease((s - .20) / .70), dtype=torch.float32)
    lip = torch.lerp(motion[:, region], desired, driver[:, None, None])
    heights = torch.lerp(measure(net, target)[0, 5], measure(net, target)[1, 5], transition[:, 0, 0])
    level = torch.lerp(current[:, 5], heights, driver)
    basis = r.B_exp[200:382].reshape(182, -1, 3).numpy().astype(float)
    prior = np.eye(182)
    for name, w in (("upper_lip", .13), ("lower_lip", .42), ("mouth_sock", .15), ("tongue", .35)):
        prior += gram(basis[:, r.G[name]], w)
    prior += gram(basis[:, r.G["skin_exterior"] & (r.V_rest_np[:, 1] > 18.)], .42)
    transform = torch.tensor(np.linalg.inv(np.linalg.cholesky(prior)), dtype=torch.float32)
    crown = Crown(net)
    bite = Bite(net, crown)

    def loss(z):
        e = input_e + F.pad(z @ transform, (200, 1))
        v = body(net, e)
        grid = F.pad(z.reshape(len(rows), len(cols), -1), (0, 0, 1, 0, 1, 0))
        bend = .27 * grid.diff(n=2, dim=0).square().sum()
        bend += .22 * grid.diff(n=2, dim=1).square().sum()
        stats = measure(net, v)
        delta = stats - current
        fit = ((v[:, region] - lip).square().sum(-1).mean(1) * 1.8).sum()
        fit += (stats[:, 5] - level).square().sum() * 2.5
        fit += (delta.square() * delta.new_tensor([1.2, .3, .11, .18, .16, 0., .15, .0, .03])).sum()
        limit = 50. * (e[:, 200:350].abs() - 3.43).relu().square().sum()
        return (.10 * z.square().sum() + bend + fit + limit
                + crown.violation(v).sum() + 1.6 * bite.cost(v).sum())

    correction = solve(loss, (len(j), 182), steps) @ transform
    grid = actions["jaw_surface"].copy()
    grid[np.ix_(rows, cols)] += correction.numpy().reshape(len(rows), len(cols), 182)
    return grid


def aperture(upper, lower):
    """Median central wet opening at matched horizontal locations, millimetres."""
    left = max(upper[:, 0].min(), lower[:, 0].min())
    right = min(upper[:, 0].max(), lower[:, 0].max())
    if not left < right:
        raise ValueError("Disjoint eye rims")
    x = left + np.linspace(.35, .65, 11) * (right - left)

    def at(rim):
        order = np.argsort(rim[:, 0])
        return np.interp(x, rim[order, 0], rim[order, 1])

    return np.median(at(lower) - at(upper))


def iris_clearance(shape, follow):
    """Limit lid occlusion at the six open-gaze knots, independently per eye.

    Foreshortening and incipient blinks in the gaze studies can close the far
    eye. Use each eye's neutral aperture to bound that bias. Preserve the
    observed asymmetric roll, brow and cheek, and the requested globe rotation.
    """
    basis = shape.b.numpy()
    rims = shape.r.eye_rims

    def opening(e):
        delta = shape.geometry(torch.tensor(e[:200]))[0]
        v = (shape.V + delta).numpy()
        return np.array([aperture(v[u], v[l]) for u, l in rims])

    rest = opening(np.zeros(200, "f"))
    if not np.isfinite(rest).all() or min(rest) <= 0:
        raise ValueError("Invalid neutral aperture")
    # Design lower bounds as fractions of neutral opening. Downward gaze
    # still narrows both lids. Do not enlarge an already open eye.
    minimum = np.array([1.23, .73, .98, .98, .73, .73])
    gaps = np.stack([opening(e) for e in follow])
    shortage = np.clip(minimum[:, None] * rest - gaps, 0., .40 * rest)

    def covariance(x):
        b = x.reshape(200, -1).astype(float)
        return b @ b.T / b.shape[1]

    # Minimum-change GNM solve, keeping depth, lateral motion and tissue
    # outside the lid margin close to the tracked response.
    lhs = .0015 * np.eye(200) + 1.2 * covariance(basis[:, shape.hi][:, :, [0, 2]])
    for ids, w in ((shape.lo, 2.1), (shape.lids, .3), (shape.brow, 7.),
                   (shape.inner, 4.), (shape.face, 2.5)):
        lhs += w * covariance(basis[:, ids])
    rhs = np.zeros((200, len(follow)))
    for side, (upper, lower) in enumerate(rims):
        for ids, gain in ((upper, -1.), (lower, 0.)):
            columns = basis[:, ids, 1].astype(float)
            taper = np.sin(np.linspace(0., np.pi, len(ids))) ** .65
            lhs += 3. * covariance(columns)
            rhs += np.outer(columns @ taper, shortage[:, side] * gain * 3. / len(ids))
    result = follow.copy()
    result[:, :200] = np.clip(follow[:, :200] + np.linalg.solve(lhs, rhs).T, -3.49, 3.49)
    return result


def final_controls(net, actions, *, steps=76):
    """Fit the live controller without changing any appearance or capture weights."""
    from .eyelids_fit import Shape

    # Single-frame aperture matches are not a time-ordered closure arc.
    # Keep the measured bilateral endpoints and the fitted easing, pressure
    # and lash curves. The two residual tables can reverse one lid or roll
    # through a down-gaze pose before contact in a free performance.
    result = {k: v for k, v in actions.items() if k not in ("blink_arc", "blink_contact")}
    result["gaze_follow"] = iris_clearance(Shape(net), actions["gaze_follow"])
    result["jaw_surface"] = smile_motion(net, actions, steps)
    result["guard_lid_travel"] = np.bool_(True)
    return result


def calibrate(actor, out):
    from .controls import verify

    actor, out = Path(actor).resolve(), Path(out).resolve()
    ctx = AssetContext.from_json(actor)
    parent = json.loads(actor.with_name("fit.json").read_text(encoding="utf-8"))
    source = dict(checkpoint=file_sha256(ctx.checkpoint), actions=file_sha256(ctx.actions))
    if (parent["checkpoint_sha256"] != source["checkpoint"]
            or parent["source"]["actions"] != source["actions"]):
        raise ValueError("Controller or fitted checkpoint changed since eye refinement")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    net = restore_volumetric_model(ctx, device="cpu").eval().requires_grad_(False)
    with np.load(ctx.actions, allow_pickle=False) as bank:
        actions = final_controls(net, dict(bank))
    tmp = out / "actions.pending.npz"
    np.savez(tmp, **actions)
    count = verify(tmp)
    bank = tmp.replace(out / "actions.npz")
    _write(out / "controls.json", dict(source=source, arrays=count, actions_sha256=file_sha256(bank)))
    _write(out / "actor.json", asdict(replace(ctx, actions=bank)))
    return out / "actor.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(calibrate(args.actor, args.out))

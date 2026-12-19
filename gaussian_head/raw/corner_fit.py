"""Fit depression to projected motion, then protect the inner lip lining and teeth in 3D."""

from __future__ import annotations

from copy import copy

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

from ..volumetric.corner_motion import _ease as ease
from ..volumetric.corner_motion import add_companion, corner_command, support
from .lower import solve as optimize
from .lower_contact import Crown, body, measure


def tensor(value):
    return torch.as_tensor(value, dtype=torch.float32)


def evaluate(net, e):
    r = net.A.r
    base = r.V_rest + (e @ r.B_exp).reshape(-1, 3)
    offsets = torch.zeros_like(base)
    codes = []
    pre = []
    for part, b in zip(net.parts, net.codes(base, e)):
        m = part.mapper
        a, d = m.hidden(torch.stack([b, m.neutral])).unbind(0)
        raw = m.direct(b) + a - d
        w = 1.4 * raw.tanh()
        dv = (w @ part.offset).view(-1, 3) * part.wv
        offsets = offsets.index_add(0, part.vertices, dv)
        codes.append(w)
        pre.append(raw)
    offsets = net.disp_scale * offsets.tanh()
    for _ in range(2):
        offsets = torch.lerp(offsets, (offsets[net.adj] * net.wt).sum(1), 0.43)
    return base + offsets, torch.cat(codes), torch.cat(pre)


def wet(r, v):
    u = v[r.sticky_up.reshape(5, 19)]
    l = v[r.sticky_lo.reshape(5, 19)].flip(1)
    return (u + l) * 0.5, l - u


def arc(r, v):
    c, gap = wet(r, v)
    center = c[2, 7:12].mean(0)
    corners = c[2, [0, -1]]
    return torch.stack(
        [
            corners[:, 1].mean() - center[1],
            corners[:, 0].diff().abs()[0],
            gap[2, 7:12, 1].mean(),
            corners[:, 1].mean(),
            center[1],
            center[0],
            corners[1, 1] - corners[0, 1],
        ]
    )


def projection(ref, data, W, K):
    # Evaluate true perspective differential at the calibration segment's first neutral.
    X = ref[data["lm"]].detach().numpy()
    target = data["rest"]
    cam = X @ W[:3, :3].T + W[:3, 3]
    raw = cam @ K.T
    uv = raw[:, :2] / raw[:, 2:]
    A = uv - uv.mean(0)
    b = target - target.mean(0)
    U, D, V = np.linalg.svd(A.T @ b)
    sim = U @ V * D.sum() / (A**2).sum()
    jac = ((K[:2][None, :, :] - uv[:, :, None] * K[2]) @ W[:3, :3]) / cam[:, 2:, None]
    return torch.as_tensor(jac.transpose(0, 2, 1) @ sim, dtype=torch.float32)


def fit(net, controller, data, W, K, *, lower):
    """Start at the live action and match observed displacements in the actor's own units."""
    effort = 1.12 if lower else 1.0
    cycles = 82
    r = net.A.r
    ix = data["lm"]
    target = tensor(data["shift"]).clone()
    noise = tensor(data["noise"]).clamp(0.35, 4.0)
    uv = tensor(data["rest"])
    ab = uv[:, 0].abs()
    y = uv[:, 1]
    m = tensor(data["target"])
    old = tensor(controller(smile=-1.0)[0][:383])
    sl = slice(200, 350) if lower else slice(0, 200)
    prior = old.clone() if lower else torch.zeros(383)
    seed = tensor(data["pose"])
    rest = torch.zeros_like(old)
    with torch.no_grad():
        V0, _, _ = evaluate(net, rest)
        Vprior, Cprior, Rprior = evaluate(net, prior)
        previous = Vprior - V0
        geom = (seed @ r.B_exp).reshape(-1, 3)
    J = projection(V0, data, W, K)
    scale = J[:, 1, 1].median()
    if not (torch.isfinite(scale) and scale > 0):
        raise ValueError("Invalid perspective differential")
    count = sl.stop - sl.start
    lip = torch.as_tensor((r.G["upper_lip"] | r.G["lower_lip"])[ix])
    skin = torch.as_tensor(r.G["skin_exterior"][ix])
    lid = torch.cat([v for p in r.eye_rim_tensors for v in p])
    brow = torch.as_tensor((r.G["left_brow_region"] | r.G["right_brow_region"] | r.G["middle_brow_region"])[ix])
    _, G1 = wet(r, Vprior)
    A0 = arc(r, V0)
    dep = (ab > 20.0) & lip & (y > 72.0) & (y < 85.0)
    midpoint = lip & (ab < 9.0) & (y > 77.0) & (y < 84.0)
    body = skin & (y > 60.0) & (y < 113.0) & (ab < 43.0)
    cheek = skin & (y > 20.0) & (y < 54.0) & (ab > 18.0) & (ab < 48.0)
    tip = skin & (y > 92.0) & (y < 112.0) & (ab < 15.0)
    # Mean transverse drift is underdetermined in one near-frontal capture.
    # Retain asymmetry of the two vertical displacements.
    if not lip.any():
        raise ValueError("Missing lip landmarks")
    if lower:
        target[:, 0] -= torch.median(target[lip, 0])
    target = target * effort
    if lower:
        if dep.sum() <= 3 or midpoint.sum() <= 3 or not all(a.any() for a in (body, cheek, tip)):
            raise ValueError("Missing lower-face landmark support")
        goal = A0.clone()
        goal[0] += m[0] / scale * 0.78 * effort
        goal[1] += m[1] / scale
        goal[2] = arc(r, Vprior)[2]
        goal[4] += m[6] / scale * 0.77 * effort
        goal[3] = goal[4] + goal[0]
        weights = tensor([3.2, 0.56, 2.7, 0.60, 0.71, 0.6, 0.72])
        # Preserve only the portion of a captured lip compression compatible with the neutral seal.
        protect = torch.as_tensor(r.G["mouth_sock"] | r.G["tongue"])
        dz = tensor([0.28, 0.52, 0.6])
        reg_z = geom[ix, 2].clamp(-2.0, 2.0)
    else:
        inner = brow & (ab < 32.0)
        tails = brow & (ab >= 32.0)
        forehead = skin & (y < -34.0)
        if not all(a.any() for a in (inner, tails, forehead, cheek)):
            raise ValueError("Missing upper-face landmark support")
        protect = torch.as_tensor(r.G["lower_lip"] | r.G["upper_lip"])

    def fields(q):
        V, C, R = evaluate(net, q)
        delta = V - V0
        flow = (delta[ix, :, None] * J).sum(1)
        d = flow - target

        def track(mask):
            res = d[mask].square().sum(1)
            return (res / (0.5 + 0.5 * noise[mask].square())).mean()

        terms = {}
        terms["appearance"] = 15.0 * (C - Cprior).square().mean() + 2.4 * (R - Rprior).square().mean()
        terms["effort"] = 0.041 * (q - prior).square().sum()
        terms["limit"] = 14.0 * (q.abs() - 3.42).relu().square().sum()
        terms["prior"] = 0.004 * (q[sl] - seed[sl]).square().sum()
        if lower:
            _mid, gap = wet(r, V)
            metric = arc(r, V)
            terms["arc"] = ((metric - goal).square() * weights).sum()
            terms["landmarks"] = (
                0.89 * track(lip)
                + 1.30 * track(dep)
                + 1.0 * track(midpoint)
                + 0.51 * track(body)
                + 0.35 * track(cheek)
                + 0.42 * track(tip)
            )
            terms["seal"] = (
                1.8 * (gap[:, :, 1] - G1[:, :, 1]).square().mean()
                + 1.55 * (gap[:, :, 2] - G1[:, :, 2]).square().mean()
            )
            terms["seal"] += 6.0 * (
                (gap[:, 2:-2, 1] - 0.13 - G1[:, 2:-2, 1]).relu().square().mean()
                + (G1[:, 2:-2, 1] - 0.40 - gap[:, 2:-2, 1]).relu().square().mean()
            )
            terms["mandible"] = 4.9 * (V[net.arch] - Vprior[net.arch]).square().mean()
            terms["mouth"] = 0.32 * ((delta[protect] - previous[protect]) * dz).square().mean()
            terms["depth"] = (
                0.095 * (delta[ix[lip], 2] - reg_z[lip]).square().mean()
                + 0.13 * (delta[ix[body], 2] - previous[ix[body], 2]).square().mean()
            )
            terms["extra"] = 0.29 * (delta[ix[~body]] - previous[ix[~body]]).square().mean()
        else:
            if inner.sum() and tails.sum():
                medial = flow[inner, 1].mean()
                outer = flow[tails, 1].mean()
                terms["brow"] = (
                    1.8 * (medial - m[7] * effort).square()
                    + 0.56 * (outer - m[8] * effort).square()
                    + 0.44 * track(brow)
                )
            terms["cheek"] = 0.61 * track(cheek)
            terms["protect"] = (
                13.0 * delta[lid].square().mean()
                + 3.0 * delta[ix[forehead]].square().mean()
                + 2.0 * delta[protect].square().mean()
            )
            terms["leak"] = 0.39 * delta[ix[~brow]].square().mean()
        return terms

    @torch.enable_grad()
    def objective(x):
        p = tensor(x).requires_grad_()
        q = prior + F.pad(p, (sl.start, 383 - sl.stop))
        terms = fields(q)
        loss = sum(terms.values())
        g = torch.autograd.grad(loss, p)[0]
        return float(loss.detach()), g.numpy().astype("d")

    res = minimize(
        objective,
        np.zeros(count),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": cycles, "maxcor": 16, "ftol": 1.0e-8},
    )
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all() or (not res.success and res.status != 1):
        raise ValueError("Unstable expression optimization")
    result = prior + F.pad(tensor(res.x), (sl.start, 383 - sl.stop))
    return result[sl].numpy()


@torch.no_grad()
def refine(net, c, data, W, K, initial, upper, steps=67):
    """The closed pose transfers the measured differential, the freely opening jaw a conservative fraction."""
    r = net.A.r
    base = tensor(initial)
    crown = Crown(net)
    ix = data["lm"]
    x, y = tensor(data["rest"]).T
    up = torch.as_tensor(r.G["upper_lip"][ix])
    lo = torch.as_tensor(r.G["lower_lip"][ix])
    lips = up | lo
    centered = x.abs() < 8.5
    edge = (x.abs() > 21.0) & lips
    mid = up & centered & (y < 75.0)
    low = lo & centered & (y > 86.0)
    if not all(q.any() for q in (edge, mid, low)):
        raise ValueError("Missing measured GNM lip margins")
    chin = torch.as_tensor(r.G["skin_exterior"][ix]) & (x.abs() < 16.0) & (y > 92.0) & (y < 113.0)
    target = tensor(data["shift"])
    samples = [
        (0.0, 1.0),
        (0.25, 1.0),
        (0.5, 1.0),
        (0.75, 1.0),
        (1.0, 1.0),
        (0.0, 0.63),
        (0.45, 0.55),
        (0.85, 0.7),
        (1.0, 0.63),
    ]
    controls = [{"smile": -s, "jaw": j} for j, s in samples]
    controls.extend([{"smile": -1.0, "nose": u} for u in (0.14, 0.30)])
    controls.extend([{"smile": -1.0, "mouth_x": u} for u in (-0.27, 0.27)])
    baseline = tensor(np.stack([c(q)[0][:383] for q in controls]))
    rest = tensor(np.stack([c(dict(q, smile=0.0))[0][:383] for q in controls]))
    driver = copy(c)
    driver.both = c.both.copy()
    initial_pair = torch.stack((base, base * 0.84))

    def response(pair):
        # Evaluate the unattenuated anchors here. Their influence fades to zero at
        # the open limit at playback, retaining the prior actor's original jaw.
        actions = {"corner_depression": pair.detach().numpy(), "corner_companion": upper}
        rows = []
        for q in controls:
            axis, delta = corner_command(actions, c.both[30], q, q.get("jaw", 0.0), closed_only=False)
            driver.both[30] = axis
            e = driver(q)[0][:383]
            rows.append(add_companion(e, delta))
        return tensor(np.stack(rows))

    seed = response(initial_pair)
    # Preserve the live saturation before optimizing offsets to both endpoint activations.
    h = tensor([ease(q.get("jaw", 0.0)) for q in controls])
    amt = tensor([-q["smile"] for q in controls])
    mix = torch.stack([1.0 - h, h], 1) * amt[:, None]
    mix *= tensor([support(q) for q in controls])[:, None]
    neutral = body(net, rest)
    prev = body(net, baseline)
    M = measure(net, neutral)
    P = measure(net, prev)
    ref = body(net, seed)
    D = measure(net, ref)
    cap = crown.violation(prev)
    J = projection(neutral[0], data, W, K)
    S = float(J[:, 1, 1].median())
    unit = tensor(data["target"]) / S
    gain = amt * (1.0 - 0.16 * h)
    shape_target = P.clone()
    goal = M[:, 4] - 0.5 * (M[:, 5] + M[:, 6]) + gain * unit[0] * 0.94
    shape_target[:, 3] = M[:, 3] + unit[1] * gain
    shape_target[:, 4] = M[:, 4] + unit[5] * gain * 0.91
    shape_target[:, 5] = M[:, 5] + unit[6] * gain * 0.91
    shape_target[:, 6] = M[:, 6] + unit[6] * gain * 0.91
    shape_target[:, 7:9] = D[:, 7:9]
    scale = tensor([0.9, 0.36, 2.3, 0.29, 0.55, 0.58, 0.58, 0.06, 0.06])
    grid = r.sticky_up.reshape(5, 19)
    below = r.sticky_lo.reshape(5, 19).flip(1)
    seal = prev[:, below] - prev[:, grid]
    base_wet = seal[:, 2, 3:16, 1]
    sigma = 2.65

    def appearance(q):
        result = []
        for i in (2, 3):
            mapper = net.parts[i].mapper
            points = net.control_pts[i]
            dx = (q @ r.B_exp).reshape(len(q), -1, 3)[:, points].flatten(1)
            vector = torch.cat(((q / net.norm)[:, net.control_slices[i]], dx / (6.0 if i == 3 else 3.8)), 1)
            result.append(mapper.direct(vector) + mapper.hidden(vector) - mapper.hidden(mapper.neutral))
        return torch.cat(result, 1)

    original = appearance(baseline)

    def evaluate_delta(u):
        # Re-evaluate the live bound. Initially saturated
        # dimensions can recover. The derivative is zero on a clipped axis.
        values = response(initial_pair + u.detach())
        active = (values[:, 200:350].abs() < 3.49999).float()
        e = values + F.pad((mix @ (u - u.detach())) * active, (200, 33))
        v = body(net, e)
        return e, v, measure(net, v)

    def cost(u):
        e, v, z = evaluate_delta(u)
        arc = z[:, 4] - 0.5 * (z[:, 5] + z[:, 6])
        n = len(samples)
        objective = ((z - shape_target).square()[:n] * scale).sum() + 2.3 * (arc - goal).square()[:n].sum()
        movement = ((v[0, ix] - neutral[0, ix])[:, :, None] * J).sum(1)
        error = movement - target
        # Keep the thickness and lateral fold of the real pressed mouth, without opening the wet rim.
        compress = sigma * (error[low, 1].mean().square() + error[mid, 1].mean().square())
        compress += (
            0.65 * error[edge].square().mean()
            + 0.62 * error[lips].square().mean()
            + 0.19 * error[chin].square().mean()
        )
        gap = v[:, below] - v[:, grid]
        part = gap[:, 2, 3:16, 1]
        protected = 1.55 * (gap[:, :, 3:16, 1:] - seal[:, :, 3:16, 1:]).square().mean((1, 2, 3)).sum()
        protected += 5.3 * (part - base_wet - 0.1).relu().square().mean(1)[:2].sum()
        protected += 5.3 * (base_wet - part - 0.38).relu().square().mean(1)[:2].sum()
        contact = crown.violation(v)
        penalty = 3.75 * (contact - 0.80 * cap).relu().sum() + 0.17 * contact.sum()
        effort = (
            0.134 * u.square().sum()
            + 0.055 * u.diff(dim=0).square().sum()
            + 22.0 * (e[:, 200:350].abs() - 3.43).relu().square().sum()
        )
        # Protect the closed mouth's lateral axis as well as the incisal center.
        applied = appearance(e)
        effort += 3.5 * (applied - original).square().mean(1).sum()
        effort += 15.0 * (applied.tanh() - original.tanh()).square().mean(1).sum()
        center = 0.5 * (v[:, below] + v[:, grid] - prev[:, below] - prev[:, grid])
        effort += 5.0 * center[:, :, :, 0].mean((1, 2)).square().sum()
        effort += 0.58 * center[:, :, [0, -1], 0].mean((1, 2)).square().sum()
        effort += 0.54 * center[:, :, :, [0, 2]].square().mean((1, 2, 3)).sum()
        effort += 1.2 * (v[:, net.arch] - prev[:, net.arch]).square().mean((1, 2)).sum()
        # Preserve the whole corridor behind the wet rim. Excess compression
        # folds the dark lining through the closed lips even at a stable gap.
        ix_close = [0, 5]
        sh = center[ix_close, :, 2:-2]
        z0 = sh[:, 0:1, :, 2]
        depth = sh[:, 1:, :, 2] - z0
        effort += 13.0 * (depth + 0.08).clamp(max=0.0).square().mean()
        effort += 3.6 * depth.square().mean()
        effort += 4.0 * (sh[:, :, :, 1] - sh[:, 2:3, :, 1]).square().mean()
        effort += 3.1 * sh[:, :, :, [0, 2]].square().mean()
        effort += 1.3 * ((gap - seal)[ix_close, :, 2:-2, 0]).square().mean()
        effort += 2.7 * ((gap - seal)[ix_close, 1:, 2:-2, 1:]).square().mean()
        effort += 2.3 * ((gap - seal)[ix_close, 2, 2:-2, 1]).abs().amax(1).square().mean()
        effort += 0.26 * error[edge, 1].square().mean()
        return objective + compress + protected + penalty + effort

    u = optimize(cost, (2, 150), steps)
    return {"corner_depression": (initial_pair + u).numpy(), "corner_companion": upper}

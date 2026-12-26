"""Fit pucker across jaw opening, tongue clearance and actor-specific cheek/nose motion."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..volumetric.controls import _hermite
from .lower import bank, gram, solve
from .lower_contact import body


def _activation(net, k):
    r, m = net.A.r, net.parts[k].mapper
    points = r.B_exp[200:382].reshape(182, -1, 3)[:, net.control_pts[k]].flatten(1)
    points = points / (6. if k == 3 else 3.8)
    sl = net.control_slices[k]
    neutral = m.hidden(m.neutral).detach()

    def code(e):
        coeff = F.pad(e, (200, 1))[sl] / net.norm[sl]
        f = torch.cat([coeff, e @ points])
        return 1.4 * torch.tanh(m.direct(f) + m.hidden(f) - neutral)

    return code


def _initial(net, c, donors, knots):
    r = net.A.r
    g = r.G
    x, y, z = r.V_rest_np.T
    b = r.B_exp[200:350].view(150, -1, 3).numpy().astype(float)
    skin = g["skin_exterior"]
    lips = g["upper_lip"] | g["lower_lip"]
    chin = skin & (abs(x - 5.) < 24) & (y > 98) & (z < -59)
    rim = np.unique(np.r_[r.sticky_up.numpy().ravel(), r.sticky_lo.numpy().ravel()])
    middle = b[:, rim].mean(1, keepdims=True)
    sides = skin & (abs(x - 5.) > 16) & (abs(x - 5.) < 52) & (y > 30) & (y < 86) & (z < -54)
    corner = gram(b[:, sides])
    centre = np.concatenate([v.view(5, 19)[:, 3:-3].flatten().numpy() for v in (r.sticky_up, r.sticky_lo)])
    oppose = (.08 * np.eye(150) + corner + gram(b[:, g["lower_teeth_and_gums"]], 2.2)
              + gram(b[:, lips], 1.2) + gram(b[:, centre], 3.))
    residual = .30 * np.linalg.solve(oppose, corner)
    arch = gram(b[:, g["lower_teeth_and_gums"]], 2.6) + gram(b[:, chin], 2.)
    arch += gram(b[:, skin & (y > 38.) & ~chin & ~lips], .25)
    arch += gram(b[:, g["mouth_sock"]], .12) + gram(b[:, g["tongue"]], .22) + gram(middle, .84)
    aperture = gram(b[:, lips] - middle, 1.7) + gram(b[:, rim] - middle, 3.3)
    tip = gram(middle[:, :, 2:], .45)
    q = .16 * np.eye(150) + arch + aperture + tip
    metric = torch.tensor(q, dtype=torch.float32)
    activate = _activation(net, 3)
    hold, start, end, deep = (donors[k] for k in ("hold", "start", "end", "deep"))
    central = .64 * end + .36 * start
    openings = [hold, .62 * hold + .38 * start, start, .5 * (start + central), central]
    hinges = [hold, .45 * donors["shallow"] + .55 * donors["onset"], donors["mid"],
              donors["wide"], .72 * deep + .28 * donors["aa"]]
    curves = np.zeros((len(knots), 3, 182), "f")
    for i, (jaw, opening, hinge) in enumerate(zip(knots, openings, hinges)):
        if i == 0:
            curves[i, 0] = c.d["kiss"][200:382]
        else:
            rhs = arch @ (hinge - hold)[:150] + (aperture + .8 * tip) @ (opening - hold)[:150]
            initial = torch.tensor(hold[:150] + np.linalg.solve(q, rhs), dtype=torch.float32)
            tongue = torch.tensor(hinge[150:])
            target = (1. - jaw) * hold + jaw * (.67 * start + .33 * end)
            goal = activate(torch.tensor(target, dtype=torch.float32))

            def loss(delta, initial=initial, tongue=tongue, goal=goal):
                e = initial + delta
                activity = activate(torch.cat([e, tongue]))
                return (delta @ metric @ delta + 5. * (activity - goal).square().sum()
                        + 65. * (e.abs() - 3.42).relu().square().sum())

            curves[i, 0, :150] = (initial + solve(loss, (150,), 100)).numpy()
            curves[i, 0, 150:] = tongue.numpy()
        neutral = c(jaw=jaw)[0]
        for k, sign in enumerate((-1., 1.), 1):
            delta = c(jaw=jaw, smile=sign)[0] - neutral
            curves[i, k, :150] = residual @ delta[200:350]
    return curves


def _clearance(net, c, crown, knots, curves, steps):
    """Joint pressure solve over 108 mixed commands in the rigid dental frame."""
    r, g = net.A.r, net.A.r.G
    c.d.update(purse_knots=knots, purse_lower=curves)
    samples = [(j, p, s) for j in np.linspace(0, 1, 9) for s in (-1., 0., 1.) for p in (.25, .5, .75, 1.)]
    matrix = np.stack([p * _hermite(j, knots, np.eye(len(knots))) for j, p, _ in samples])
    mix = torch.tensor(matrix, dtype=torch.float32)
    poses = torch.from_numpy(np.stack([c(jaw=j, pucker=p, smile=s)[0] for j, p, s in samples]))
    v = torch.cat([body(net, sub) for sub in poses.split(16)])
    jaw = v[:, net.arch]
    ctr = jaw.mean(1, keepdim=True)
    rot = (net.localfit @ (jaw - ctr)).transpose(1, 2)
    base = crown._probes(v[:, crown.vertices])[:, crown.probe_inside]
    b = r.B_exp[200:382].view(182, -1, 3)
    probes = crown._probes(b[:, crown.vertices])[:, crown.probe_inside].flatten(1)
    arch = b[:, net.arch]
    dc = arch.mean(1)
    dr = (net.localfit @ (arch - dc[:, None])).transpose(1, 2).flatten(1)
    x, y, z = r.V_rest_np.T
    chin = g["skin_exterior"] & (y > 96) & (abs(x - 5) < 21) & (z < -55)
    q = np.diag([.33] * 150 + [.45] * 32)
    for mask, w in ((g["lower_teeth_and_gums"], 43), (g["upper_lip"] | g["lower_lip"], 32),
                    (chin, 24), (g["tongue"], .17)):
        q += gram(b[:, mask].numpy(), w)
    transform = torch.tensor(np.linalg.inv(np.linalg.cholesky(q)), dtype=torch.float32)

    def loss(z):
        delta = z @ transform
        move = mix @ delta
        points = base + (move @ probes).reshape_as(base)
        centre = ctr + (move @ dc)[:, None]
        tangent = rot.transpose(1, 2) @ (move @ dr).reshape_as(rot)
        rigid = rot + .5 * rot @ (tangent - tangent.transpose(1, 2))
        p = torch.stack([points - net.maxilla, (points - centre) @ rigid + net.arch_c])
        u, w = p[..., 0] - 5., -49. - p[..., 2]
        rad = (u.square() + w.square() + 1e-7).sqrt()
        grid = torch.stack([torch.atan2(u, w) / 2.4, (p[..., 1] - 71.) / 16.], -1)
        chart = F.grid_sample(crown.charts, grid, align_corners=True)
        pressure = (rad - chart[:, 0] + .18).relu() * chart[:, 2]
        prior = z.square().sum() + .8 * z.diff(n=2, dim=0).square().sum() + 4. * z[0].square().sum()
        limit = ((delta @ probes).reshape(len(knots), -1, 3).norm(dim=2) - 1.65).relu().square().sum()
        bound = ((poses[:, 200:350] + move[:, :150]).abs() - 3.49).relu().square().sum()
        return pressure.square().sum() + prior + limit + 20. * bound

    curves[:, 0] += (solve(loss, (len(knots), 182), steps) @ transform).numpy()


def _condition(net, cap, knots, curves, donors):
    """Protect cheek/lining strain and recondition pursing against learned regional response."""
    r, g = net.A.r, net.A.r.G
    b = r.B_exp[200:350].view(150, -1, 3).numpy().astype(float)
    x, y, z = r.V_rest_np.T
    ax = abs(x - 5)
    skin, nose = g["skin_exterior"], g["nose_region"]
    rim = np.unique(np.r_[r.sticky_up.numpy().ravel(), r.sticky_lo.numpy().ravel()])
    lip = g["upper_lip"] | g["lower_lip"]
    heel = skin & (ax < 32) & (y > 101) & (z < -52)
    buccal = skin & (ax > 14) & (ax < 42) & (y > 50) & (y < 101) & (z < -64) & ~lip
    phil = skin & (y > 52) & (y < 66) & (ax < 14) & (z < -87) & ~lip
    mental = skin & (ax < 24) & (y > 83) & (y < 111) & (z < -68) & ~lip
    mid = b[:, rim].mean(1, keepdims=True)
    q = .085 * np.eye(150)
    for h, w in ((b[:, g["lower_teeth_and_gums"]], 28), (b[:, heel], 8), (b[:, rim] - mid, 48),
                 (b[:, lip] - mid, 18), (b[:, lip], 3.24), (mid, 2.16), (b[:, g["tongue"]], 2),
                 (b[:, g["mouth_sock"]], 1.6), (b[:, skin & (z > -55)], .6)):
        q += gram(h, w)
    sock = g["mouth_sock"] & (ax > 13) & (z < -64) & (y > 59) & (y < 87)
    cheek = skin & (ax > 17) & (ax < 42) & (z < -56) & (y > 60) & (y < 87)
    centre = b[:, cheek].mean(1, keepdims=True)
    for group in (sock, cheek):
        q += gram(b[:, group] - centre, 9.) + gram(b[:, group], 3.24)
        f = r.F_np[group[r.F_np].all(1)]
        if len(f):
            q += gram(b[:, f[:, 1:]] - b[:, f[:, :1]], 24.3)
    alar = nose & (ax > 13) & (z < -98) & (y > 34)
    nasal = gram(b[:, nose & (y > 22)], 4.5)
    if (alar & (x > 5)).any() and (alar & (x < 5)).any():
        spread = b[:, alar & (x > 5), 0].mean(1) - b[:, alar & (x < 5), 0].mean(1)
        nasal += gram(b[:, alar], 9.) + gram(spread[:, None], 5.4)
    sub = nose & (ax < 4) & (y > 49)
    upper = skin & (ax < 6) & (y > 60) & (y < 67) & (z < -94)
    tissue = gram(b[:, buccal], .64)
    if sub.any() and upper.any():
        derivative = b[:, upper, 1].mean(1) - b[:, sub, 1].mean(1)
        tissue += gram(derivative[:, None], 1.05)
    if phil.any():
        tissue += gram(b[:, phil] - .5 * (mid + b[:, nose & (y > 22)].mean(1, keepdims=True)), .64)
    if mental.any():
        tissue += gram(b[:, mental] - .65 * b[:, heel].mean(1, keepdims=True) - .35 * mid, .64)

    # Whiten surface motion against this actor's training take covariance.
    mask = skin & (y > 76) & (y < 118) & (z < -49) & (ax < 46)
    training = cap.e[~cap.sequence.check, 200:350].clip(-3.5, 3.5).astype(float)
    eig, u = np.linalg.eigh(gram(b[:, mask]) / 3.)
    root = u * np.sqrt(eig.clip(0.))
    eig, v = np.linalg.eigh(root.T @ np.cov(training.T) @ root)
    projection = root @ (v / np.sqrt(eig.clip(0.) + .055**2))
    prior = .085 * projection @ projection.T
    q += nasal + tissue + prior
    transform = torch.tensor(np.linalg.inv(np.linalg.cholesky(q)), dtype=torch.float32)
    upper_fn, lower_fn = _activation(net, 2), _activation(net, 3)
    mlp = net.A.legacy.mlps[3]
    hold, front, out, deep, onset = (donors[k] for k in ("hold", "front", "out", "deep", "onset"))
    for i, j in enumerate(knots[1:], 1):
        cur = curves[i, 0, :150].astype(float)
        lift = j**.72
        nose_ref = (1 - lift) * hold + lift * (.58 * front + .42 * deep + .065 * (onset - front))
        cheek_ref = (1 - lift) * hold + lift * (.58 * out + .42 * deep)
        rhs = nasal @ (nose_ref[:150] - cur) + tissue @ (cheek_ref[:150] - cur) + prior @ (training.mean(0) - cur)
        initial = torch.tensor(cur + np.linalg.solve(q, rhs), dtype=torch.float32)
        target = torch.tensor((1 - lift) * hold + lift * (.62 * front + .38 * out), dtype=torch.float32)
        original = torch.from_numpy(curves[i, 0].copy())
        original[:150].clamp_(-3.5, 3.5)
        y2 = torch.lerp(upper_fn(target), upper_fn(original), .34)
        y3 = torch.lerp(lower_fn(target), lower_fn(original), .34)
        old = mlp(original[:150])[0]

        def loss(delta, initial=initial, original=original, y3=y3, y2=y2, old=old):
            a = initial + delta @ transform
            e = torch.cat([a, original[150:]])
            fit = (lower_fn(e) - y3).square().sum() + .67 * (upper_fn(e) - y2).square().sum()
            return (delta.square().sum() + 4. * fit + 80. * (a.abs() - 3.42).relu().square().sum()
                    + .8 * (mlp(a)[0] - old).square().sum())

        curves[i, 0, :150] = (initial + solve(loss, (150,), 32, tol=1e-6) @ transform).numpy()


def purse(net, c, cap, crown, steps, *, evidence=None):
    if evidence is not None:
        names = ("hold", "shallow", "start", "end", "front", "out", "aa", "deep", "wide", "mid", "onset")
        keys = {"aa": "jaw_full", "wide": "wide_lips"}
        donors = {k: evidence.mean(keys.get(k, k))[200:382] for k in names}
    else:
        windows = {"hold": (1, 154, 169), "shallow": (1, 140, 143), "start": (1, 171), "end": (1, 172),
                       "front": (1, 171, 172), "out": (1, 172, 173), "aa": (2, 34, 38), "deep": (4, 41, 44),
                       "wide": (4, 51, 53), "mid": (4, 55), "onset": (4, 57)}
        donors = {k: bank(cap, *interval)[200:382] for k, interval in windows.items()}
    knots = np.linspace(0., 1., 5)
    curves = _initial(net, c, donors, knots)
    _clearance(net, c, crown, knots, curves, steps)
    _condition(net, cap, knots, curves, donors)
    return {"purse_knots": knots, "purse_lower": curves}

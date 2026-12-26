# SPDX-License-Identifier: MIT
"""Joint peak, incisal passage and mixed-control fits on the existing articulated head."""

import numpy as np
import torch
import torch.nn.functional as F

from ...volumetric.joint_effort import Driver, activation, clearance, excursion, peak
from ...volumetric.train.capture import RegisteredCapture
from ..lower import gram, solve
from ..lower_contact import Crown, body, measure
from .observations import signature


def T(v):
    return torch.as_tensor(v, dtype=torch.float32)


def mean_row(x):
    center = np.median(x, axis=0)
    return np.argmin(np.linalg.norm((x - center).reshape(len(x), -1), axis=1))


def length(V, ids):
    return (V[..., ids[:, 0], :] - V[..., ids[:, 1], :]).norm(dim=-1)


def cross(V, tri):
    p = V[..., tri, :]
    return torch.linalg.cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :])


class Shape:
    """Guard against concentrated stretch or a turned-over face in a frontal solve."""

    def __init__(self, net, reference):
        r = net.A.r
        triangles = r.F_np
        X = r.V_rest_np
        sub = (X[:, 1] > 15) & (X[:, 1] < 125) & (X[:, 2] < -28)
        surface = (r.G["skin_exterior"] | r.G["mouth_sock"] | r.G["tongue"]) & sub
        f = triangles[surface[triangles].all(1)]
        normal = cross(r.V_rest, f)
        self.tri = f[normal.norm(dim=-1) > 0.08]
        pairs = np.stack([f.ravel(), np.roll(f, 1, axis=1).ravel()], 1)
        ids = np.unique(np.sort(pairs, axis=1), axis=0)
        ids = ids[length(r.V_rest, ids) > 0.33]
        self.ids = ids
        self.base = length(r.V_rest, ids)
        rel = length(reference, ids) / self.base
        self.high = rel.amax(0).clamp_min(1.14) + 0.05
        self.low = (rel.amin(0) - 0.04).clamp(0.44, 0.85)
        n0 = cross(r.V_rest, self.tri)
        self.area = n0.norm(dim=-1)
        n = cross(reference, self.tri)
        self.normals = F.normalize(n, dim=-1)
        self.middle = F.normalize(self.normals.mean(0), dim=-1)
        self.agree = (self.normals * self.middle).sum(-1).amin(0) > 0.36
        self.minimum = ((n * self.middle).sum(-1) / self.area).amin(0).clamp(0.13, 0.65) * 0.65

    def values(self, v):
        d = length(v, self.ids) / self.base
        n = cross(v, self.tri)
        area = (n * self.middle).sum(-1) / self.area
        stretch = (d - self.high).relu() + (self.low - d).relu()
        folds = (self.minimum - area).relu() * self.agree
        return d, area, stretch, folds

    def penalty(self, v):
        _d, _a, ex, flip = self.values(v)
        return 0.26 * ex.square().sum() + 0.69 * flip.square().sum()

    def report(self, v):
        d, a, ex, flip = self.values(v)
        return np.array(
            [
                d.min(),
                d.max(),
                (ex > 0.1).sum(),
                (flip > 0.05).sum(),
                (a[self.agree] < 0).sum(),
                self.penalty(v),
            ],
            dtype="d",
        )


class Goal:
    """Camera-corrected offsets and visible tooth-band lengths in neutral eye-span units."""

    def __init__(self, m, obs, V0, ref):
        net = m.net
        r = m.A.r
        self.r = r
        self.net = net
        self.indices = obs["lm"]
        hi = obs["peak"]
        W = obs["W"][hi]
        j = mean_row(W[:, :3, :3])
        # Median development hold, actual 3D camera from immutable upper-face geometry.
        self.W = T(W[j])
        self.K = T(obs["K"])
        self.scale = float(obs["scale"])
        self.shift = T(np.median(obs["shift"][hi], axis=0)) / self.scale
        uncertainty = np.median(obs["sd"][hi], 0)
        spread = np.median(np.abs(obs["shift"][hi] / self.scale - self.shift.numpy()), 0)
        self.unc = T(np.maximum(0.55, uncertainty / self.scale) + 0.45 * spread.mean(1))
        self.uv = T(obs["front"])
        self.target = self.project(V0[self.indices]) + self.shift
        self.g = lambda k: torch.from_numpy(r.G[k][self.indices])
        skin = self.g("skin_exterior")
        self.parts = {}
        g = self.g
        self.parts["upper"] = g("upper_lip")
        self.parts["lower"] = g("lower_lip")
        self.parts["chin"] = g("chin_region")
        self.parts["malar"] = (
            g("left_zygomatic_region")
            | g("right_zygomatic_region")
            | g("left_infraorbital_region")
            | g("right_infraorbital_region")
        )
        self.parts["cheek"] = g("left_cheek_region") | g("right_cheek_region")
        self.parts["nose"] = g("nose_region")
        self.parts["ala"] = g("upper_lip_region") & ~g("upper_lip")
        self.parts["lowerFace"] = (
            skin & (self.uv[:, 1] > 50) & (self.uv[:, 1] < 116) & (self.uv[:, 0].abs() < 46.0)
        )
        self.parts["incisor"] = g("lower_teeth_and_gums")
        self.parts["tongue"] = g("tongue_tip")
        seam = self.parts["upper"] | self.parts["lower"]
        offset = (self.uv[:, 0] - self.uv[seam, 0].median()).abs()
        self.parts["corner"] = seam & (offset > 19.0)
        self.parts["top"] = self.parts["upper"] & (offset < 11.0)
        self.parts["bottom"] = self.parts["lower"] & (offset < 11.0)
        self.parts["anchor"] = torch.from_numpy(obs["rigid"])
        self.parts["maxilla"] = g("upper_teeth_and_gums")
        self.parts["mouthRoof"] = g("upper_lip_region") & (offset < 16.0)
        for k, v in self.parts.items():
            if not v.any():
                raise ValueError("No anchors " + k)
        # Maxilla is occluded at neutral. Infer *inter-arch* displacement relative
        # to the rigid upper arch rather than absolute contaminated resting tracks.
        upper = self.parts["maxilla"]
        lower = self.parts["incisor"]
        shift = self.shift[upper].median(0).values
        self.target[lower] -= shift
        self.target[upper] -= shift
        fronts = r.V_rest_np[:, 0]
        mid = np.median(fronts[r.G["upper_lip"]])
        mask = np.flatnonzero(r.G["teeth"] & r.G["upper_teeth_and_gums"] & (np.abs(fronts - mid) < 5.0))
        self.maxillary = V0[mask[V0[mask, 1].numpy().argmax()]]
        self.ux = r.sticky_up.reshape(5, 19)[2, 7:12]
        self.lx = r.sticky_lo.reshape(5, 19).flip(1)[2, 7:12]
        self.inc = net.inc0 - net.arch_c
        # Measured exposed bands in units of neutral outer-eye span.
        enamel = obs["enamel"]
        self.lines = T(np.nanmedian(enamel[:, 1:5] * (enamel[:, 6:7] / (100 * self.scale)), axis=0))
        self.reference = ref
        self.neck = (r.V_rest_np[:, 1] > 128.0) | ((r.V_rest_np[:, 2] > 0.0) & ~r.G["ears"])
        self.ceiling = (r.V_rest_np[:, 1] < -13.0) | r.G["ears"]
        self.throat = r.G["mouth_sock"] & (r.V_rest_np[:, 2] > -65.0)
        self.tongue = r.G["tongue"]
        self.gmr = obs["seed"]

    def project(self, X):
        a = (X @ self.W[:3, :3].T + self.W[:3, 3]) @ self.K.T
        return a[..., :2] / a[..., 2:] / self.scale

    def lines3D(self, v):
        p = v[self.net.arch]
        c = p.mean(0)
        inc = (self.net.localfit @ (p - c)).T @ self.inc + c
        Q = self.project(torch.stack([v[self.ux].mean(0), self.maxillary, inc, v[self.lx].mean(0)]))
        y = Q[:, 1]
        return torch.stack([y[3] - y[0], y[1] - y[0], y[2] - y[1], y[3] - y[2]])

    def landmark(self, v):
        d = self.project(v[self.indices]) - self.target
        return d

    def costs(self, v):
        d = self.landmark(v)
        q = d.square().sum(1)
        return {
            k: (
                (torch.sqrt(1.0 + q[p] / 9.0) - 1.0)
                * 18.0
                / (0.55 + 0.45 * self.unc[p].clamp(0.5, 4.0).square())
            ).mean()
            for k, p in self.parts.items()
        }


class Joint:
    """One peak solve jointly tracks skin, wet boundaries, tongue and both arches."""

    def __init__(self, m, goal, base, exemplars, crown):
        self.goal = goal
        self.base = base
        self.net = m.net
        self.crown = crown
        self.ref = goal.reference
        self.rigidity = Shape(self.net, torch.cat([self.ref[None], exemplars]))
        self.upper = goal.r.G["skin_exterior"] & (goal.r.V_rest_np[:, 1] < 18.0)
        self.limit = T([3.47] * 150 + [13.8] * 32)
        self.prescale = T([1.0] * 150 + [1.3] * 32)
        self.cavity = goal.r.G["mouth_sock"]
        # Largest observed nonreserved openings define a weak posterior-depth prior.
        self.hard = exemplars[-4:].mean(0)
        self.hard_m = measure(self.net, exemplars[-4:]).mean(0)
        self.jaw_skin = (
            goal.r.G["skin_exterior"] & (goal.r.V_rest_np[:, 1] > 87.0) & (goal.r.V_rest_np[:, 2] < -42.0)
        )
        self.high = goal.r.G["upper_lip"]
        self.medial = goal.r.G["lower_lip"] & (np.abs(goal.r.V_rest_np[:, 0] - self.net.inc0[0].numpy()) < 12)
        self.gmr = T(goal.gmr)

    def coefficient(self, x):
        return x * self.prescale

    def effort(self, x):
        return self.base + F.pad(self.coefficient(x), (200, 1))

    def components(self, x, v, e):
        n = self.net
        g = self.goal
        dm = measure(n, v[None])[0]
        lines = g.lines3D(v)
        anatomy = g.costs(v)
        on = self.rigidity.penalty(v)
        contact = self.crown.violation(v[None])[0]
        term = {}
        term["opening"] = ((lines - g.lines).square() * T([1.90, 1.46, 1.36, 1.48])).sum()
        term["landmarks"] = sum(
            anatomy[k] * w
            for k, w in {
                "upper": 0.43,
                "lower": 0.67,
                "chin": 0.59,
                "malar": 0.66,
                "cheek": 0.67,
                "nose": 0.64,
                "ala": 0.67,
                "lowerFace": 0.32,
                "incisor": 0.75,
                "tongue": 0.25,
                "corner": 1.19,
                "top": 0.42,
                "bottom": 0.57,
                "anchor": 0.17,
                "mouthRoof": 0.42,
            }.items()
        )
        term["strain"] = on
        term["contact"] = 4.6 * contact
        term["effort"] = (
            0.027 * (self.coefficient(x)[:150]).square().sum()
            + 0.006 * self.coefficient(x)[150:].square().sum()
        )
        term["limit"] = 52.0 * (e[200:382].abs() - self.limit).relu().square().sum()
        term["prior"] = 0.012 * (e[200:350] - self.gmr[200:350]).square().sum()
        term["upper"] = 1.07 * (v[self.upper] - self.ref[self.upper]).square().mean()
        term["cranial"] = 2.6 * (v[g.ceiling] - self.ref[g.ceiling]).square().mean()
        term["incisal"] = 0.86 * (dm[1] - self.hard_m[1]).square() + 0.27 * (dm[0] - self.hard_m[0]).square()
        tip = n.arch
        P = v[tip] - v[tip].mean(0)
        P0 = self.hard[tip] - self.hard[tip].mean(0)
        term["angle"] = (
            1.45 * (P - P0).square().mean() + 0.56 * (v[tip, 0].mean() - self.ref[tip, 0].mean()).square()
        )
        term["depth"] = (
            0.32 * (v[self.jaw_skin, 2] - self.hard[self.jaw_skin, 2]).square().mean()
            + 0.41 * (v[self.medial, 2] - self.hard[self.medial, 2]).square().mean()
            + 0.19 * (v[self.high, 2] - self.ref[self.high, 2]).square().mean()
        )
        term["sock"] = 0.11 * (v[self.cavity] - self.hard[self.cavity]).square().mean()
        term["tongue"] = 0.055 * (v[g.tongue] - self.hard[g.tongue]).square().mean()
        term["throat"] = (
            0.045 * (v[g.throat] - self.hard[g.throat]).square().mean()
            + 0.045 * (v[g.neck] - self.hard[g.neck]).square().mean()
        )
        _, signed, stretch, _ = self.rigidity.values(v)
        safe = self.rigidity.agree
        term["orientation"] = 27.0 * (0.075 - signed[safe]).relu().square().sum()
        term["outer"] = 0.86 * (stretch - 0.28).relu().square().sum()
        pressure = self.goal.costs(v)
        term["pressure"] = (
            1.36 * pressure["cheek"]
            + 1.43 * pressure["malar"]
            + 0.37 * pressure["incisor"]
            + 0.22 * pressure["nose"]
        )
        term["contact"] *= 1.8
        term["limit"] *= 1.7
        return sum(term.values())

    def loss(self, x):
        e = self.effort(x)
        v = body(self.net, e[None])[0]
        return self.components(x, v, e)

    def optimize(self):
        return self.coefficient(solve(self.loss, (182,), 228, tol=3.0e-7))


def samples():
    for a in (0.63, 0.665, 0.69, 0.725, 0.77, 0.815, 0.865, 0.92):
        yield dict(peak(), jaw=a, joy=1.0)
    for a in (0.685, 0.725, 0.76, 0.805, 0.85, 0.89, 0.93):
        yield {"jaw": a, "smile": a, "squint": a, "blink": a, "joy": a, "nose": 0.85 * a}
    for a in (0.7, 0.8, 0.88):
        yield {"jaw": a, "smile": 0.91, "joy": 1.0}
    for a in (0.72, 0.81, 0.89):
        yield {"jaw": a, "smile": 0.72, "joy": 0.81, "nose": 0.38}


def diverse():
    for j in (0.72, 0.875, 1.0):
        yield {"jaw": 1.0, "smile": 1.0, "joy": j}
    for n in (0.15, 0.32, 0.6, 1.0):
        yield dict(peak(), joy=1.0, nose=n)
    for s in (0.38, 0.54, 0.70, 0.84):
        for n in (0.23, 0.83):
            yield {"jaw": 1.0, "smile": s, "joy": 1.0, "nose": n}
    for k in ("mouth_x", "jaw_x"):
        for x in (-0.61, -0.36, 0.27, 0.42, 0.58):
            yield dict(peak(), joy=1.0, **{k: x})
    for n in (0.0, 0.35):
        for s in (0.64, 0.79):
            yield {
                "jaw": 1.0,
                "smile": s,
                "joy": 0.85,
                "jaw_x": 0.24,
                "mouth_x": 0.17,
                "snarl": 0.087,
                "nose": n,
            }
    for k in ("grit", "pucker", "snarl"):
        yield dict(peak(), joy=1.0, **{k: 0.12})


class Travel:
    """Fit residual axes over a fixed control grid, enforcing clearance through the transition."""

    def __init__(self, m, z, crown):
        self.m = m
        self.crown = crown
        mixed = "passage" in z
        q = list(diverse() if mixed else samples())
        pre = T(np.stack([m.control({k: v for k, v in p.items() if k != "joy"})[0][:383] for p in q]))
        if mixed:
            control = Driver(m.control, dict(z, combined=np.zeros((5, 182), "f")))
            self.E = T(np.stack([control(p)[0][:383] for p in q]))
            self.coeff = T(np.stack([excursion(p, activation(p)) for p in q]))
        else:
            gains = [activation(p, guided=False) for p in q]
            self.E = pre + F.pad(T(gains)[:, None] * T(z["axis"]), (200, 1))
            self.coeff = T([clearance(p, w) for p, w in zip(q, gains)])
        self.V0 = body(m.net, self.physical(self.E))
        self.Q0 = measure(m.net, self.V0)
        first = crown.violation(self.V0)
        old = crown.violation(body(m.net, pre))
        self.envelope = torch.minimum(first, old).clamp_max(0.25 if mixed else 0.03)
        r = m.A.r
        self.mouth = r.G["lower_lip"] | r.G["upper_lip"]
        self.outer = r.G["skin_exterior"] & (r.V_rest_np[:, 1] > 18.0)
        self.tongue = r.G["tongue"]
        self.sock = r.G["mouth_sock"]
        self.mid = r.sticky_lo.view(5, 19)[2]
        basis = r.B_exp[200:382].reshape(182, -1, 3).numpy().astype("d")
        prior = np.eye(182) * 0.53
        for mask, weight in [
            (self.mouth, 0.8),
            (self.outer, 0.4),
            (self.sock, 0.18),
            (self.tongue, 0.085),
            (m.net.arch.numpy(), 1.3),
        ]:
            prior += gram(basis[:, mask], weight)
        self.transform = T(np.linalg.inv(np.linalg.cholesky(prior)))

    def physical(self, z):
        return torch.cat([z[:, :350].clamp(-3.5, 3.5), z[:, 350:382].clamp(-14.0, 14.0), z[:, 382:]], 1)

    def loss(self, x):
        a = x @ self.transform
        effort = self.E + F.pad(self.coeff @ a, (200, 1))
        e = self.physical(effort)
        v = body(self.m.net, e)
        state = measure(self.m.net, v)
        fit = ((state - self.Q0).square() * T([1.5, 0.20, 1.3, 0.32, 0.67, 0.49, 0.42, 0.42, 0.54])).sum()
        ds = v - self.V0
        travel = sum(
            w * ds[:, mask].square().mean((1, 2)).sum()
            for w, mask in [
                (0.54, self.outer),
                (0.58, self.mouth),
                (0.33, self.mid),
                (0.089, self.sock),
                (0.025, self.tongue),
            ]
        )
        pressure = self.crown.violation(v)
        error = (torch.sqrt(pressure + 0.001) - torch.sqrt(self.envelope + 0.002)).relu()
        weighted = error.square().sum()
        limit = 0.13 * (effort[:, 200:350].abs() - 3.53).relu().square().sum()
        loss = fit + travel + 0.045 * x.square().sum() + 2.12 * weighted + limit
        return loss

    def fit(self):
        x = solve(self.loss, (self.coeff.shape[1], 182), 62, tol=4.0e-7)
        return (x @ self.transform).numpy()


def measured_poses(net, capture, reference):
    """Find four open smiles and four wide openings in the admitted original takes."""
    cap = RegisteredCapture.from_json(capture)
    use = np.flatnonzero(~cap.sequence.check)
    states = T(cap.e[use, :383])
    q = torch.cat([measure(net, body(net, x)) for x in states.split(6)]).numpy()
    rest, base = measure(net, reference).numpy()
    # Height is relative to the neutral commissure in this subject's gauge.
    gap, width, corner = q[:, 2:5].T
    broad = (gap > 0.70 * base[2]) & (width > 0.96 * base[3]) & (corner < rest[4])
    wide = (width > 0.82 * base[3]) & (gap > base[2])

    def most_open(mask):
        ix = np.flatnonzero(mask)
        if len(ix) < 4:
            raise ValueError("Insufficient nonreserved anatomical support for an extended jaw")
        return ix[np.argsort(gap[ix], kind="stable")[-4:]]

    chosen = np.r_[most_open(broad), most_open(wide)]
    ids = use[chosen]
    if cap.sequence.check[ids].any():
        raise ValueError("Invalid raw registration split")
    print("Support rows", ids, "mm", np.round(q[chosen, :5], 3), flush=True)
    return body(net, states[chosen]), ids, signature(use, states.numpy())


@torch.no_grad()
def calibrate(stage, capture, obs, neutral, base, reference):
    net = stage.net
    raw, _, training = measured_poses(net, capture, reference)
    crown = Crown(net)
    goal = Goal(stage, obs, reference[0], reference[1])
    initial = T(base[:383])
    joint = Joint(stage, goal, initial, raw, crown)
    delta = joint.optimize()
    candidate = initial.clone()
    candidate[200:382] += delta
    candidate = T(stage.control.bound(candidate.numpy()))
    high = body(net, candidate[None])[0]
    strain = joint.rigidity.report(high)
    pressure = float(crown.violation(high[None]))
    lines = goal.lines3D(high).numpy()
    print("Observed and projected tooth bands", goal.lines.numpy().round(3), lines.round(3), flush=True)
    print(
        "Wet and incisal geometry",
        measure(net, high[None])[0].numpy().round(3),
        "strain",
        strain.round(4),
        "crown",
        pressure,
        flush=True,
    )
    off = goal.lines3D(reference[1]).numpy()
    if not np.isfinite(np.r_[strain, pressure, lines]).all():
        raise ValueError("Invalid extended effort")
    if abs(lines[0] - goal.lines[0].item()) >= abs(off[0] - goal.lines[0].item()):
        raise ValueError("Extended effort does not improve measured aperture")
    if strain[4] > 0 or pressure > 0.35:
        raise ValueError("Unsupported face turnover or incisal pressure")
    data = {"axis": delta.numpy(), "base": base, "training": training}
    for k in ("passage", "combined"):
        data[k] = Travel(stage, data, crown).fit()
    pose, gaze = Driver(stage.control, data)(dict(peak(), joy=1.0))
    if not np.array_equal(pose[:383], candidate.numpy()):
        raise ValueError("Live and fitted activation disagree")
    geometry = {
        "W": goal.W.numpy(),
        "K": goal.K.numpy(),
        "W0": obs["W0"].astype("f"),
        "controls": pose[:-6],
        "active_v": high.numpy(),
        "neutral_v": reference[0].numpy(),
        "neutral": neutral,
        "gaze": gaze,
    }
    return data, geometry

"""MIT. Fit tarsal support, corneal outlines and diffuse iris statistics from training RGB."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .support import local_frame, tail_mass


def _ramp(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def support_witness(seq, i, xy, side, rgb):
    """Measured eye interior is free space for lid skin. Avoid corners and uncertain margins."""
    if not 0 <= i < seq.size or seq.check[i]:
        raise ValueError("Excluded observation cannot certify lid volume")
    m = seq.observed
    inside = np.zeros(len(xy), dtype=np.float32)
    trust = np.zeros_like(inside)
    image = seq.image(i)
    px = np.floor(xy).astype(int)
    valid = ((px >= 0) & (px < image.shape[1::-1])).all(1)
    actual = np.zeros_like(rgb)
    actual[valid] = image[px[valid, 1], px[valid, 0]] / 255.0
    for s in (0, 1):
        u, l = m["eye_xy"][i, s]
        span = float(m["eye_span"][i, s])
        conf = float(m["eye_conf"][i, s])
        if not np.isfinite([span, conf]).all() or not np.isfinite([u, l]).all() or span < 36:
            continue
        k = (side == s) & valid
        x, y = xy[k].T
        margin = np.minimum(y - np.interp(x, *u.T), np.interp(x, *l.T) - y) / span
        edge = np.minimum(x - u[0, 0], u[-1, 0] - x) / span
        inside[k] = _ramp((margin - 0.037) / 0.043) * _ramp((edge - 0.07) / 0.07)
        trust[k] = _ramp((conf - 0.30) / 0.40) * _ramp((span - 30.0) / 14.0)
    agreement = 1.0 - _ramp((np.abs(actual - rgb).mean(1) - 0.08) / 0.23)
    return inside, trust, agreement


class Evidence:
    def __init__(self, net, seq):
        self.seq = seq
        layer = net.planes
        self.ids = layer.ids
        self.side, self.top, self.lock = layer.side, layer.top, layer.env
        self.side_np = self.side.cpu().numpy()
        self.vtx = layer.vtx
        self.albedo = net.A.c[self.ids].mean(1).cpu().numpy()
        self.limits = net.A.x.new_tensor([1.0, 1.6, 2.2, 2.8, 3.4, 4.0])
        self.raw = np.zeros((len(self.ids), 6), np.float32)
        self.support = np.zeros_like(self.raw)
        self.counts = np.zeros((len(self.ids), 3))
        self.indices = set()
        self.rest = False

    @torch.no_grad()
    def record(self, i, field, V, W, K):
        if i is not None and (not 0 <= i < self.seq.size or self.seq.check[i] or i in self.indices):
            raise ValueError("Duplicate or reserved capture row")
        x, cov, o, colors = (v[self.ids] for v in field)
        frame = local_frame(x, cov, V[self.vtx], self.side, self.top, self.lock)
        dist, sigma, _, _, gap = frame
        if i is not None and gap.amax().item() < 6.0:
            return
        mass = tail_mass(dist, sigma, o, self.limits).cpu().numpy()
        self.raw = np.maximum(self.raw, mass)
        if i is None:
            # Treat the exact rest field as an admissible bound, preserving
            # the actor's existing neutral geometry at all camera angles.
            self.support = np.maximum(self.support, mass)
            self.rest = True
            return
        points = (x @ W[:3, :3].T + W[:3, 3]) @ K.T
        xy = (points[:, :2] / points[:, 2:]).cpu().numpy()
        if not np.isfinite(xy).all():
            raise ValueError("Invalid lid projection")
        rgb = colors.cpu().numpy()
        inside, trust, agreement = support_witness(self.seq, i, xy, self.side_np, rgb)
        keep = trust * (1.0 - inside) * (0.42 + 0.58 * agreement) + (1.0 - trust)
        keep *= gap.cpu().numpy() >= 6.0
        self.support = np.maximum(self.support, mass * keep[:, None])
        count = inside * trust
        self.counts += count[:, None] * np.column_stack(
            [np.ones_like(count), 1.0 - agreement, np.abs(rgb.mean(1) - self.albedo)]
        )
        self.indices.add(i)

    def write(self, path):
        if not self.rest or len(self.indices) < 8:
            raise ValueError("Need reference rest and measured open lids")
        visits, disagreement, drift = self.counts.T
        eligibility = _ramp((drift / (visits + 1.0) - 0.08) / 0.24) * _ramp((visits - 1.0) / 3.5)
        eligibility *= _ramp((disagreement / (visits + 0.5) - 0.4) / 0.35)
        if not all(np.isfinite(v).all() for v in (self.raw, self.support, eligibility)):
            raise ValueError("Invalid tarsal calibration")
        np.savez_compressed(
            path,
            ids=self.ids.cpu().numpy(),
            limits=self.limits.cpu().numpy(),
            raw=self.raw,
            supported=self.support,
            confidence=eligibility.astype("f"),
        )
        return sorted(self.indices)


def training_rows(seq):
    """Honor each dynamic/held study's train split, including omitted check windows."""
    studies = []
    for study, (a, b) in enumerate(seq.ranges, start=1):
        rows = np.asarray(seq.training(study))
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "ui"
            or np.unique(rows).size != rows.size
            or np.any((rows < a) | (rows >= b))
            or np.any(seq.check[rows])
        ):
            raise ValueError("Unexpected training split for ocular calibration")
        studies.append(rows)
    if not studies or not np.array_equal(np.sort(np.concatenate(studies)), np.flatnonzero(~seq.check)):
        raise ValueError("Missing or repeated training view")
    return studies


def opening_samples(cap, per_study=16):
    """Farthest point sampling over witnessable ocular states, respecting all take boundaries."""
    seq = cap.sequence
    obs = seq.observed
    for rows in training_rows(seq):
        visible = (
            (obs["eye_conf"][rows] >= 0.35)
            & (obs["eye_span"][rows] >= 36)
            & (obs["eye_gap"][rows] > 0.0)
            & ~obs["eye_closed"][rows].astype(bool)
            & np.isfinite(obs["eye_xy"][rows]).all(axis=(2, 3, 4))
        )
        ok = visible.any(1)
        if not ok.any():
            continue
        ids = rows[ok]
        ratio = np.where(visible[ok], obs["eye_gap"][ids] / np.maximum(obs["eye_span"][ids], 1.0), 0.0)
        if not np.isfinite(ratio).all():
            raise ValueError("Invalid measured opening")
        z = np.column_stack([cap.g[ids] / [16.0, 12.0], ratio / 0.12, cap.W[ids, 2, :2] / 0.30])
        pick = int(np.argmax(ratio.mean(1)))
        distance = np.full(len(ids), np.inf)
        for _ in range(min(per_study, len(ids))):
            yield int(ids[pick])
            distance = np.minimum(distance, ((z - z[pick]) ** 2).sum(1))
            pick = int(np.argmax(distance))
            if distance[pick] < 1.0e-10:
                break


@torch.no_grad()
def fit_lids(net, cap, path, *, stage=None):
    """Run the restored, eager field only. No rasterization or source-dependent runtime tensors."""
    seq = cap.sequence
    fit = Evidence(net, seq)
    selected = list(opening_samples(cap))
    neutral = np.asarray(seq.split.neutral_train())
    if not len(neutral):
        raise ValueError("Expected at least one training orbit view")
    entry = int(neutral[np.argmax(seq.scene["W"][neutral, 2, 2])])
    new = net.A.x.new_tensor
    missing = object()
    previous = [
        (obj, name, getattr(obj, name, missing))
        for obj, name in ((net.tissue, "effort"), (net, "torso"), (net.reflection, "packet"))
    ]
    try:
        for i in [None, *selected]:
            if i is None:
                e = net.A.x.new_zeros(383)
                g = net.A.x.new_zeros(2)
                W, K = new(seq.scene["W"][entry]), new(seq.scene["K"][entry])
            else:
                e, g, W, K = (new(array[i]) for array in (cap.e, cap.g, cap.W, cap.K))
            if stage is None:
                net.tissue.effort = e[383:583] if len(e) >= 583 else e[:200]
                net.torso = net.A.x.new_zeros(6) if i is None or cap.torso is None else new(cap.torso[i])
                field, _, _, vertices, _ = net.field(e[:383], g, W, fade=False)
            else:
                torso = None if i is None or cap.torso is None else cap.torso[i]
                stage.load(e.cpu().numpy(), g.cpu().numpy(), W.cpu().numpy(), torso)
                field, _, _, vertices, _ = net.field(stage.e, stage.g, stage.W, fade=False)
            fit.record(i, field, vertices, W, K)
            del field, vertices
    finally:
        for obj, name, value in previous:
            if value is not missing:
                setattr(obj, name, value)
            elif hasattr(obj, name):
                delattr(obj, name)
    return {"rest": entry, "sampled": selected, "supported": fit.write(path)}


def _unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1.0e-9)


def _section(image, upper, lower, span, glint, world, normal, center, chart):
    """Intersect camera rays through measured open skin-free space with the actor's stroma."""
    x0, x1 = int(upper[0, 0] + 0.06 * span), int(upper[-1, 0] - 0.06 * span)
    y0, y1 = int(upper[:, 1].min()), int(lower[:, 1].max() + 1.0)
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]) or y1 - y0 < 4:
        return
    y, x = np.mgrid[y0:y1, x0:x1]
    gap = np.minimum(y + 0.5 - np.interp(x + 0.5, *upper.T), np.interp(x + 0.5, *lower.T) - y - 0.5)
    use = gap > max(2.85, 0.048 * span)
    if glint is not None:
        use &= np.hypot(x + 0.5 - glint[0], y + 0.5 - glint[1]) > 0.088 * span
    y, x = y[use], x[use]
    if len(x) < 12:
        return
    tangent = _unit(np.cross(normal, [0.0, 1.0, 0.0]))
    basis = np.column_stack([tangent, np.cross(tangent, normal), normal])
    origin, camera = world
    local = (origin - center) @ basis
    ray = np.column_stack([x + 0.5, y + 0.5, np.ones(len(x))]) @ camera @ basis
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = local[:2] + ray[:, :2] * (chart[4] - local[2]) / ray[:, 2:]
        uv = (hit - chart[:2]) / chart[2:4]
    iris = (np.linalg.norm(uv, axis=1) < 0.97) & (ray[:, 2] < -0.22)
    if iris.sum() < 12:
        return
    return uv[iris], image[y[iris], x[iris]].astype(np.float32) / 255.0


def _outline(image, center, scale, upper, lower):
    """Fit a translated ellipse to photographed bright-to-dark radial edges on visible iris."""
    from scipy.ndimage import gaussian_filter1d, map_coordinates

    angle = 2.0 * np.pi * np.arange(56) / 56.0
    u = np.column_stack([np.cos(angle), np.sin(angle)])
    r = np.linspace(0.0, 3.6, 73)
    uv = center[None, None] + scale * u[:, None, :] * r[None, :, None]
    x, y = uv.transpose(2, 0, 1)
    coords = np.stack([y - 0.5, x - 0.5])
    rgb = np.stack([map_coordinates(c, coords, order=1) for c in image.transpose(2, 0, 1)], axis=2)
    rgb = rgb.astype("f") / 255.0
    green = 0.55 * rgb[:, :, 1] + 0.45 * rgb[:, :, 2]
    inside = np.minimum(y - np.interp(x, *upper.T), np.interp(x, *lower.T) - y) / scale
    reach = gaussian_filter1d(green, 2.1, axis=1, radius=4, mode="mirror")
    gradient = reach[:, :-12] - reach[:, 12:]
    floor = np.maximum(0.0, np.quantile(reach, 0.15, axis=1, keepdims=True) - 0.16)
    ok = (
        (inside[:, 6:-6] > -0.15)
        & (r[None, 6:-6] > 0.43)
        & (r[None, 6:-6] < 2.91)
        & (reach[:, :-12] > 0.30 + floor)
        & (reach[:, 12:] < 0.33 + floor)
    )
    score = gradient * ok
    loc = np.argmax(score, axis=1)
    selected = score.max(1) > 0.17
    if selected.sum() < 32:
        return
    weights = (score.clip(0.0) ** 3) * (abs(np.arange(score.shape[1])[None, :] - loc[:, None]) < 6)
    radius = (weights * r[None, 6:-6]).sum(1) / np.maximum(weights.sum(1), 1.0e-8)
    xy = u[selected] * radius[selected, None]
    support = score.max(1)[selected].clip(0.15, 0.55)
    estimate = float(np.median(radius[selected]))

    def residual(p):
        diff = xy - p[None, :2]
        Q = np.array([[1.0 + p[3], p[4]], [p[4], 1.0 - p[3]]])
        norm = np.linalg.norm(diff @ Q, axis=1)
        priors = np.r_[p[:2] * 0.85, (p[2] - estimate) * 0.49, 0.92 * p[3:]]
        return np.r_[(norm - p[2]) * np.sqrt(support), priors]

    p = least_squares(residual, [0.0, 0.0, estimate, 0.0, 0.0], loss="soft_l1", f_scale=0.135).x
    err = np.median(abs(residual(p)[:-5]))
    diameter = 2.0 * p[2] / np.sqrt(max(0.15, 1.0 - p[3] ** 2 - p[4] ** 2))
    if err < 0.06 and 0.75 < diameter < 6.0:
        return diameter, float(selected.mean())


def _samples(net, cap, seed):
    seq = cap.sequence
    observed = seq.observed
    m = net.reflection
    center, normal, radius, offset, chart = (
        value.detach().cpu().numpy().astype(float) for value in (m.C, m.n, m.R, m.origin, m.stroma.chart)
    )
    if (
        center.shape != (2, 3)
        or normal.shape != (2, 3)
        or radius.shape != (2, 1)
        or offset.shape != (2, 1)
        or chart.shape != (2, 5)
        or np.any(radius <= 0.0)
        or np.any(chart[:, 2:] <= 0.0)
        or not all(np.isfinite(a).all() for a in (center, normal, radius, offset, chart))
    ):
        raise ValueError("Expected calibrated bilateral ocular anatomy")
    rng = np.random.default_rng(seed)
    pigment, lobes = [], []
    for rows in training_rows(seq):
        for i in rows:
            W, K = cap.W[i], cap.K[i]
            origin = -W[:3, :3].T @ W[:3, 3]
            view = _unit(origin - center)
            world = (origin, np.linalg.inv(K).T @ W[:3, :3])
            g = cap.g[i]
            n = normal @ Rotation.from_rotvec(np.deg2rad([g[1], -g[0], 0.0])).as_matrix().T
            image = seq.image(i)
            for s in (0, 1):
                u, l = observed["eye_xy"][i, s]
                span, gap, conf = (
                    float(observed[name][i, s]) for name in ("eye_span", "eye_gap", "eye_conf")
                )
                if (
                    observed["eye_closed"][i, s]
                    or not np.isfinite([u, l]).all()
                    or not np.isfinite([span, gap, conf]).all()
                    or span <= 34.0
                    or conf < 0.45
                    or not (np.all(np.diff(u[:, 0]) > 0.0) and np.all(np.diff(l[:, 0]) > 0.0))
                ):
                    continue
                point = observed["glint_xy"][i, s]
                certainty = observed["glint_conf"][i, s]
                glare = point if np.isfinite(point).all() and certainty > 0.2 else None
                if glare is not None and certainty >= 0.36 and conf >= 0.5:
                    cornea = center[s] + n[s] * offset[s]
                    depth = W[2, :3] @ cornea + W[2, 3] - radius[s, 0]
                    if depth <= 0.0:
                        raise ValueError("Camera behind the observed cornea")
                    reflection = _outline(image, glare, K[0, 0] / depth, u, l)
                    if reflection is not None:
                        lobes.append(np.r_[n[s, :2], view[s, :2], reflection, s, i])
                if gap <= 0.075 * span:
                    continue
                samples = _section(image, u, l, span, glare, world, n[s], center[s], chart[s])
                if samples is None:
                    continue
                uv, rgb = samples
                selected = rng.choice(len(uv), min(192, len(uv)), replace=False)
                info = np.tile(np.r_[n[s], view[s], s, i], (len(selected), 1))
                pigment.append(np.c_[uv[selected], rgb[selected], info])
    if not pigment or not lobes:
        raise ValueError("No photographed iris or reflection data in training split")
    return np.vstack(pigment).astype("f"), np.vstack(lobes)


def _retained(samples):
    """Reject glare via the same eye's core distribution, without assuming a particular iris hue."""
    signal = np.empty((2, 1), np.float32)
    use = np.zeros(len(samples), dtype=bool)
    for side in (0, 1):
        visible = samples[:, 11] == side
        core = samples[visible & (np.linalg.norm(samples[:, :2], axis=1) < 0.76), 2:5]
        if len(core) < 256:
            raise ValueError("Insufficient photographed pupil support")
        q25, q75, q95 = np.quantile(core, [0.25, 0.75, 0.95], axis=0)
        high = np.minimum(0.97, q95 + 0.085 + 1.25 * (q75 - q25))
        use |= visible & (samples[:, 2:5] < high).all(axis=1)
        signal[side, 0] = np.clip(np.max(q95) / 0.29, 1.0, 3.0)
        if (visible & use).sum() < 256:
            raise ValueError("Insufficient unoccluded pupil rays")
    return samples[use], signal


def _angular_chart(observations):
    from .support import ANGULAR_SCALES

    if not np.isfinite(observations).all():
        raise ValueError("Invalid reflection measurement")
    anchors = []
    for side in (0, 1):
        q = observations[observations[:, 6] == side]
        if len(q) < 6:
            raise ValueError("Insufficient bilateral reflection coverage")
        if len(q) > 8192:
            q = q[np.linspace(0, len(q) - 1, 8192, dtype=int)]
        v = q[:, :4] / ANGULAR_SCALES
        gram = np.einsum("ij,ij->i", v, v)
        density = np.empty(len(v))
        for start in range(0, len(v), 256):
            j = slice(start, start + 256)
            sq = gram[j, None] + gram[None, :] - 2.0 * v[j] @ v.T
            density[j] = np.exp(-0.5 * np.maximum(sq, 0.0) / 0.21**2).sum(1)
        weight = q[:, 5] / (density**0.65)
        anchors.append(np.c_[v, q[:, 4], np.log(weight), q[:, 6]])
    return np.concatenate(anchors).astype("f")


@torch.enable_grad()
def _fit_intervals(samples, signal, steps, seed):
    """Jointly estimate conditional RGB medians and 90% positive/negative residual bounds."""
    from .support import basis, intervals, pupil_network

    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        net = pupil_network()
    a = torch.from_numpy(samples)
    x = basis(a[:, :2], a[:, 5:8], a[:, 8:11], a[:, 11])
    y = a[:, 2:5] / torch.from_numpy(signal)[a[:, 11].long()]
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00018)
    # Limit the influence of a prolonged frontal hold relative to rare oblique glances.
    key = np.floor(np.c_[samples[:, 5:7] * 6.0, samples[:, 8:10] * 5.0]).astype(int)
    _, labels, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    weights = np.maximum(1.0, count[labels.reshape(-1)] / 300.0) ** -0.67
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(weights)
    for _ in range(steps):
        ix = np.searchsorted(cdf, rng.random(1536) * cdf[-1])
        opt.zero_grad(set_to_none=True)
        rgb, low, high = intervals(net(x[ix]))
        e = y[ix] - rgb
        mean = e.mean(1, keepdim=True).detach()
        over = mean - high
        under = -mean - low
        bound = over.clamp_min(0.0) - 0.10 * over + under.clamp_min(0.0) - 0.10 * under
        loss = (e.square() + 0.006**2).sqrt().mean() + 0.58 * bound.mean()
        loss.backward()
        opt.step()
        decay.step()
    weights = {k: value.numpy() for k, value in net.state_dict().items()}
    if not all(np.isfinite(value).all() for value in weights.values()):
        raise ValueError("Non-finite iris fit")
    return weights


def fit_cornea(net, cap, path, *, steps=3200, seed=2038):
    if steps < 1:
        raise ValueError("Positive step count required")
    samples, lobes = _samples(net, cap, seed)
    rays, signal = _retained(samples)
    anchors = _angular_chart(lobes)
    weights = _fit_intervals(rays, signal, steps, seed)
    iris = np.unique(rays[:, -1]).astype(int)
    glints = np.unique(lobes[:, -1]).astype(int)
    if cap.sequence.check[iris].any() or cap.sequence.check[glints].any():
        raise ValueError("Reserved view in ocular calibration")
    np.savez_compressed(path, **weights, anchors=anchors, range=signal)
    return {"iris": iris.tolist(), "glints": glints.tolist(), "rays": len(rays), "outlines": len(anchors)}


def fit_ocular(net, cap, directory, *, steps=3200, seed=2038, stage=None):
    """Fit once from an unaccelerated, restored model and a RegisteredCapture.

    The returned indices belong only to the fitting receipt. Consumers of the
    two calibration files use moving 3D vertices, fields, and incoming light.
    """
    from .support import Ocular

    if steps < 1 or net.training:
        raise ValueError("Expected an evaluation-mode ocular model and positive step count")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    photometry = fit_cornea(net, cap, root / "corneal.npz", steps=steps, seed=seed)
    geometry = fit_lids(net, cap, root / "tarsal.npz", stage=stage)
    Ocular(net, root)
    return {"seed": seed, "steps": steps, "photometry": photometry, "geometry": geometry}

"""Upper-face controls from registered tissue, eye motion and independent held poses."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial import cKDTree


def _ease(z):
    t = np.clip(z, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rows(seq, take, start, stop):
    a, b = seq.ranges[take - 1]
    subset = np.arange(a + start, min(b, a + stop))
    sample = subset[~seq.check[subset]]
    if len(sample) < 2:
        raise ValueError(f"Not enough training observations in take {take} at {start}..{stop}")
    return sample


def measured_follow(seq, e, g, *, full_head=False):
    """Fit the six gaze-follow endpoints in their actual control coordinates.

    The fifth performance contains the lateral targets. The last calibration
    take supplies the verticals and may contain diagonals. A hierarchical
    residual expresses each down-diagonal as down plus a lateral correction,
    so absent directions cannot silently borrow an unrelated time range.
    """
    rows = []
    for k in (5, 9):
        ids = seq.training(k)
        if np.any(seq.check[ids]):
            raise ValueError("Excluded views reached gaze calibration")
        open_eyes = ~seq.observed["eye_closed"][ids].any(axis=1)
        if k == 5:
            extreme = np.abs(g[ids, 0]) > 20
            if full_head:
                extreme |= np.abs(g[ids, 1]) > 10
            open_eyes &= extreme
        rows.extend(ids[open_eyes])
    rows = np.asarray(rows, dtype=int)
    angle = np.asarray(g[rows], dtype=float)
    targets = np.asarray(e[rows, :200], dtype=float)
    if not (np.isfinite(angle).all() and np.isfinite(targets).all()):
        raise ValueError("Invalid gaze calibration poses")
    gx, gy = angle.T
    up, down = _ease(-gy / 29.0), _ease(gy / 24.0)
    left, right = _ease(-gx / 40.0), _ease(gx / 35.0)
    if any(np.sum(x > 0.18) < 2 for x in (up, down, left, right)):
        raise ValueError("Not enough open-eye evidence for vertical and lateral gaze")
    # Match the live interpolant. Express the diagonal knots as
    # down + side + interaction, with stronger regularization of interaction.
    lateral = 1.0 - 0.68 * up
    design = np.stack([up, down, left * lateral, right * lateral, left * down, right * down], axis=1)
    # Repeated holds must not dominate single passing directions.
    _, bins, counts = np.unique(np.rint(angle / 8.0).astype(int), axis=0, return_inverse=True, return_counts=True)
    weights = 1.0 / np.sqrt(counts[bins])
    prior = np.diag([0.09, 0.09, 0.09, 0.09, 0.75, 0.75])
    robust = weights
    for _ in range(5):
        gram = design.T * robust
        model = np.linalg.solve(gram @ design + prior, gram @ targets)
        residual = np.linalg.norm(design @ model - targets, axis=1)
        robust = weights / np.sqrt(1 + (residual / max(1.0, np.median(residual))) ** 2)
    model[4:] += model[1] + model[2:4]
    result = np.zeros((6, 383), dtype=np.float32)
    result[:, :200] = np.clip(model, -3.49, 3.49)
    return result


def witnesses(cap, *, evidence=None):
    """Use take-relative offsets so losing one stereo view cannot shift a later study."""
    seq = cap.sequence

    def donor(k, start, stop):
        ids = _rows(seq, k, start, stop)
        e = cap.e[ids]
        w = 1 / (0.75 + np.linalg.norm(e - np.median(e, axis=0), axis=1))
        return np.average(np.column_stack((e, cap.g[ids])), axis=0, weights=w)

    if evidence is not None:
        names = ("closed", "teeth", "laugh", "squint", "squeeze", "smile_l", "smile_r")
        closed, teeth, laugh, squint, squeeze, left, right = (
            evidence.mean(name, gaze=True) for name in names)
        canthus = np.stack((closed, donor(7, 0, 1000), teeth, laugh, squint, squeeze, left, right))
    else:
        canthus = np.stack(
            (
                donor(1, 96, 113),
                donor(7, 0, 1000),
                donor(2, 79, 84),
                donor(2, 66, 74),
                donor(3, 177, 189),
                0.76 * donor(2, 178, 185) + 0.24 * donor(4, 190, 195),
                donor(4, 95, 110),
                donor(3, 108, 125),
            )
        )
    if evidence is not None or (getattr(seq, "fits", None) and seq.fits[4].get("measured_holds", False)):
        gaze = measured_follow(seq, cap.e, cap.g, full_head=evidence is not None)
    else:
        gaze = []
        for k, start, stop in [(9, 10, 20), (9, 23, 29), (5, 90, 99), (5, 116, 128), (9, 29, 33), (9, 34, 42)]:
            idx = _rows(seq, k, start, stop)
            good = idx[~seq.observed["eye_closed"][idx].any(axis=1)]
            if len(good) < 2:
                raise ValueError(f"Insufficient open eye evidence in take {k} at {start}..{stop}")
            gaze.append(cap.e[good].mean(0))
        gaze = np.stack(gaze)
        gaze[:, 200:] = 0
    codes = cap.e[~seq.check, :200].astype("d").reshape(-1, 2, 100)
    metric = []
    for x in codes.transpose(1, 0, 2):
        metric.append(np.linalg.cholesky(np.linalg.inv(x.T @ x / len(x) + 0.01 * np.eye(100))))
    return dict(
        gaze_follow=gaze.astype("f"),
        canthus_poses=canthus.astype("f"),
        fiber_metric=np.stack(metric).astype("f"),
        canthus_aligned=True,
    )


def _track(a, b, u, guess):
    def locate(src, dst, p, q):
        return cv2.calcOpticalFlowPyrLK(
            src,
            dst,
            p,
            q,
            winSize=(17, 17),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, 0.01),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            minEigThreshold=0.0002,
        )

    uv = np.ascontiguousarray(u, dtype="f")
    v, ok, c = locate(a, b, uv, np.ascontiguousarray(guess, dtype="f").copy())
    p, ok2, r = locate(b, a, v, uv.copy())
    valid = (
        (ok[:, 0] > 0)
        & (ok2[:, 0] > 0)
        & (np.linalg.norm(uv - p, axis=1) < 0.69)
        & (c[:, 0] < 17)
        & (r[:, 0] < 17)
    )
    return v, valid


def quiet_brow(cap, *, evidence=None):
    """Estimate the brow change in mm over a quiet blink, relative to hair motion."""
    if evidence is not None:
        for reference, closed in evidence.quiet_pairs():
            try:
                result = _track_quiet(evidence, reference, closed)
            except ValueError:
                continue
            evidence.record("quiet_open", reference)
            evidence.record("quiet_closed", closed)
            return result
        raise ValueError("No still blink passed the reversible brow motion check")
    else:
        seq = cap.sequence
        reference = _rows(seq, 1, 17, 21)
        closed = _rows(seq, 1, 34, 54)
        closed = closed[seq.observed["eye_closed"][closed].all(1)]
    return _track_quiet(cap, reference, closed)


def _track_quiet(cap, reference, closed):
    seq = cap.sequence
    if len(closed) < 3:
        raise ValueError("Need a sustained, still closure to calibrate the brow")
    base = reference[len(reference) // 2]
    ids = np.r_[reference, closed]
    img = {i: cv2.cvtColor(seq.image(i), cv2.COLOR_RGB2GRAY) for i in ids}
    # Interpolate between tracked brow points at each side. Reference patches
    # on the forehead and hair allow head pose residuals to cancel.
    brow = seq.hints[base, [53, 52, 65, 55, 285, 295, 282, 283], :2]
    anchor = []
    for points in np.split(brow, 2):
        xs = np.linspace(*points[[0, -1], 0], 5)
        anchor.extend(np.column_stack([xs, np.interp(xs, points[:, 0], points[:, 1])]))
    anchor = np.asarray(anchor)
    center = anchor.mean(0)
    scale = np.ptp(anchor[:, 0]) / 245.0
    refs = anchor[[0, 2, 7, 9]] - [0, 58 * scale]
    controls = np.vstack([anchor, refs, center - [0, 51 * scale]])
    pixels = controls[:, None] + np.random.default_rng(26).normal(size=(15, 72, 2)) * [5 * scale, 3 * scale]
    pixels = pixels.reshape(-1, 2)
    z = np.repeat([-87, -90, -94, -94, -97, -97, -96, -93, -92, -86, -108, -91, -90, -91, -95], 72)

    def unproject(i, uv):
        W, K = cap.W[i], cap.K[i]
        rays = np.c_[uv + 0.5, np.ones(len(uv))] @ np.linalg.inv(K).T @ W[:3, :3]
        eye = -W[:3, :3].T @ W[:3, 3]
        return eye + rays * ((z - eye[2]) / rays[:, 2])[:, None]

    X = unproject(base, pixels)

    def project(i):
        P = (X @ cap.W[i, :3, :3].T + cap.W[i, :3, 3]) @ cap.K[i].T
        return P[:, :2] / P[:, 2:] - 0.5

    projected = {i: project(i) for i in ids}
    shifts = []
    for i in reference:
        for j in closed:
            pos, ok = _track(img[i], img[j], projected[i], projected[j])
            delta = (unproject(j, pos) - X)[:, :2].reshape(15, 72, 2)
            valid = ok.reshape(15, 72)
            mm = np.stack(
                [np.median(d[m], 0) if m.sum() >= 6 else [np.nan, np.nan] for d, m in zip(delta, valid)]
            )
            if np.isfinite(mm[10:, 0]).sum() >= 2:
                shifts.append(mm[:10] - np.nanmedian(mm[10:], axis=0))
    if not shifts:
        raise ValueError("No reversible hair tracks across quiet blink")
    tracked = np.stack(shifts)
    if not np.isfinite(tracked).any(0).all():
        raise ValueError("Unobserved quiet brow segment")
    val = np.nanmedian(tracked, axis=0)
    if not np.isfinite(val).all() or np.abs(val).max() > 1.5:
        raise ValueError(f"Quiet blink cannot be isolated from brow or head movement: {val!r}")
    return np.column_stack([X.reshape(15, 72, 3)[:10, :, 0].mean(1), val]).astype("f")


def elevated(cap, actions, net, *, evidence=None):
    """Project eyebrow lift off eyelid contact geometry and the learned socket response."""
    r = net.A.r
    G = r.G
    lm = cap.sequence.pts
    brow = G["left_brow_region"] | G["right_brow_region"]
    raw = r.B_exp[:200].detach().cpu().numpy().reshape(200, -1, 3)
    b = raw[:, lm[brow[lm]], 1].mean(1).astype("d")
    rim = np.concatenate([a for pair in r.eye_rims for a in pair])
    if evidence is not None:
        src = (evidence.mean("lift") - evidence.mean("neutral"))[:200].astype("d")
    else:
        src = cap.e[_rows(cap.sequence, 2, 38, 46), :200].mean(0).astype("d")
    if abs(src @ b) < 0.1:
        raise ValueError("Missing brow elevation in the lift window")
    ref = -src * 3.2 / (src @ b)
    H = np.eye(200) * 0.016 + np.outer(b, b) * 12
    rhs = ref * 0.0048 - b * 38.4
    for ix, w, want in [
        (lm[brow[lm]], 1, 1),
        (np.flatnonzero(brow), 1, 1),
        (rim, 30, 0),
        (np.flatnonzero(G["eyelid_keepabove"] | G["eye_sockets"]), 6, 0),
    ]:
        B = raw[:, ix].reshape(200, -1).astype("d")
        gram = (w / len(ix)) * (B @ B.T)
        H += gram
        rhs += gram @ (ref * want)

    def solve(key):
        base = np.asarray(actions[key][:200], dtype="f")
        e0 = torch.tensor(base)
        basis = r.B_exp[:200].reshape(200, -1)

        def codes(x):
            v = r.V_rest + (x @ basis).reshape(-1, 3)
            z = net.codes(v, torch.nn.functional.pad(x, (0, 183)))
            return torch.cat([net.parts[i].mapper(z[i])[0] for i in (0, 1)])

        neutral = codes(e0).detach()

        def objective(v):
            with torch.enable_grad():
                x = torch.tensor(v, dtype=torch.float32, requires_grad=True)
                cost = 600 * (codes(e0 + x) - neutral).square().mean()
                deriv = torch.autograd.grad(cost, x)[0].numpy()
            return 0.5 * v @ (H @ v) - v @ rhs + float(cost.detach()), H @ v - rhs + deriv

        trial = minimize(
            objective,
            np.linalg.solve(H, rhs),
            method="L-BFGS-B",
            jac=True,
            bounds=list(zip(-3.49 - base, 3.49 - base)),
            options=dict(maxiter=300, ftol=1e-8),
        )
        if not np.isfinite(trial.fun) or not np.isfinite(trial.x).all():
            raise ValueError("Brow lift calibration diverged")
        return np.pad(trial.x.astype("f"), (0, 183))

    squint = actions["squint"]
    free = np.clip(actions["up"] + squint, -3.49, 3.49) - squint
    return dict(up_closed=solve("blink"), up_squeeze=solve("squeeze"), up_squint=free)


def cranial_weights(points, color, skin, center):
    """Separate free wisps from captured brow tissue using local 3D support."""
    x, y, z = points.T
    d = np.abs(x - center)
    scalp = _ease((d - 47) / 9) * _ease((61 - y) / 14) * _ease((z + 66) / 17)
    ear = _ease((d - 48) / 9) * _ease((64 - y) / 10) * _ease((z + 54) / 15)
    temple = _ease((d - 51) / 10) * _ease((36 - y) / 21) * _ease((z + 76) / 16)
    mix = np.maximum.reduce([scalp, ear, temple]) * _ease((y + 36) / 10) * _ease((14 - z) / 12)
    # Dark samples well above the brows or anterior to the skin shell are
    # candidates even when initially bound to a skin triangle.
    lum = color.mean(1)
    zone = (y < -7) & (z < -55) & (d < 68) & (y > -80)
    candidates = zone & (lum < 0.25) & ((y < -35) | (~skin))
    if candidates.any():
        ids = np.flatnonzero(zone & skin)
        dist = cKDTree(points[candidates]).query(points[ids])[0]
        halo = _ease((5.8 - dist) / 4.8)
        strand = halo * _ease((0.55 - lum[ids]) / 0.32) * _ease((-y[ids] - 7.0) / 6.0)
        mix[ids] = np.maximum(mix[ids], strand)
    mix *= skin
    ids = np.flatnonzero(mix > 1e-5)
    return dict(lock_indices=ids, lock_mix=mix[ids].astype("f"))

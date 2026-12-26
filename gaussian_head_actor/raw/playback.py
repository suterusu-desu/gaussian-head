"""Calibrate playback-only GNM lid velocities to actual margin motion.

Neither the adjusted poses nor the confidence data should be used as appearance
training targets. A fitted observation and the camera-matched rendered observation
must both disagree with a pose before its motion is changed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve

from ..volumetric.base_rig import OfficialGNMRig, upper_basis
from ..volumetric.context import AssetContext
from ..volumetric.train.capture import RegisteredCapture
from .pipeline import _write
from .registration import review_ranges


def lk(a, b, pts, radius):
    x = pts.reshape(-1, 1, 2)
    opt = dict(
        winSize=(radius, radius),
        maxLevel=2,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 16, 0.015),
    )
    y, valid, e = cv.calcOpticalFlowPyrLK(a, b, x, None, **opt)
    z, ok, _ = cv.calcOpticalFlowPyrLK(b, a, y, None, **opt)
    err = np.linalg.norm(x - z, axis=2)
    good = (valid > 0) & (ok > 0) & (err < 1.25) & (e < 21)
    good &= ((y[:, 0] > 4) & (y[:, 0] < 716)).all(1, keepdims=True)
    err, e = np.where(good, err, 1.0), np.where(good, e, 1.0)
    w = np.where(good, 1.0 / ((1.0 + (err / 0.45) ** 2) * (1.0 + (e / 9.0) ** 2)), 0.0)
    return np.where(good[..., None], y - x, 0.0).reshape(pts.shape), w.reshape(pts.shape[:-1])


def aggregate(a, b, v0, v1, size):
    df, wf = lk(a, b, v0, size)
    db, wb = lk(b, a, v1, size)
    xy = np.concatenate([df, -db], 3)
    w = np.concatenate([wf, wb], 3)
    # Weighted componentwise median followed by robust joint reweighting.
    order = np.argsort(xy, 3)
    ws = np.take_along_axis(w[..., None], order, 3)
    cut = (ws.cumsum(3) >= 0.5 * ws.sum(3, keepdims=True)).argmax(3, keepdims=True)
    prior = np.take_along_axis(xy, np.take_along_axis(order, cut, 3), 3)
    d = xy - prior
    d2 = d[..., 1] ** 2 + 0.15 * d[..., 0] ** 2
    h = w / (1.0 + d2 / 0.9**2)
    denom = h.sum(3)
    move = (h[..., None] * xy).sum(3) / denom[..., None].clip(0.001)
    # Both directions must be sufficiently supported.
    fw, bw = np.split(h, 2, axis=3)
    coverage = np.sqrt(fw.mean(3) * bw.mean(3))
    err = ((move[..., None, :] - xy) ** 2 * h[..., None]).sum(3) / denom[..., None].clip(0.001)
    return np.concatenate([move, np.sqrt(err), coverage[..., None]], 3)


def _flow_window(seq, take):
    """Keep the tracking support proportional to the measured canthus width."""
    start, stop = seq.split.segments[take - 1]
    if not Path(seq.paths.features_npz).with_name("full_head.json").is_file():
        return 15 if start == 912 else 11
    ids = seq.training(take)
    if not len(ids) or (ids < start).any() or (ids >= stop).any() or seq.check[ids].any():
        raise ValueError("Expected training samples for the current take")
    width = np.median(seq.observed["eye_span"][ids])
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Missing visible canthus width")
    return 2 * int(np.clip(np.rint(.075 * width), 4, 7)) + 1


def measure(S):
    m = S.observed
    N = S.dyn_size
    SEGMENTS = S.split.segments

    def seed(i):
        # Sample lash and eyelid surface around 3 short arc segments per margin.
        vv = []
        xx = np.linspace(0.23, 0.77, 18)
        for s in (0, 1):
            pair = []
            for j in (0, 1):
                seg = m["eye_xy"][i, s, j]
                x = seg[0, 0] + xx * (seg[-1, 0] - seg[0, 0])
                y = np.interp(x, *seg.T)
                radius = np.clip(0.044 * m["eye_span"][i, s], 2.8, 5.0)
                dy = np.linspace(-1.2, 0.65, 7) * (1 if j == 0 else -1) * radius
                pts = np.stack([np.broadcast_to(x[:, None], (len(x), len(dy))), y[:, None] + dy], 2)
                pair.append(pts.reshape(3, -1, 2))
            vv.append(pair)
        return np.asarray(vv, "f")

    def gray(i):
        return cv.cvtColor(S.image(i), cv.COLOR_RGB2GRAY)

    data = np.zeros((N, 2, 2, 3, 5), "f")
    for take, (start, end) in enumerate(SEGMENTS, 1):
        window = _flow_window(S, take)
        a = gray(start)
        v = seed(start)
        for j in range(start + 1, end):
            b = gray(j)
            v2 = seed(j)
            data[j] = aggregate(a, b, v, v2, window)
            a = b
            v = v2
        print(
            "segment",
            start,
            end,
            "confidence",
            np.percentile(data[start + 1 : end, ..., -1], [5, 25, 50, 75, 95]).round(3),
            flush=True,
        )
    if not np.isfinite(data).all():
        raise ValueError("Invalid margin velocity")
    return data


def change(x):
    return np.diff(x, axis=0, prepend=x[:1])


def avg(d):
    return np.stack([d[:, :, :, 2:4].mean(3), d[:, :, :, 3:6].mean(3), d[:, :, :, 5:7].mean(3)], 3)


def ramp(x):
    x = x.clip(0, 1)
    return x * x * (3.0 - 2.0 * x)


def rows(J):
    t, q, n = J.shape
    u = np.arange(t * q * n)
    return coo_matrix((J.reshape(-1), (u // n, (u // (n * q)) * n + u % n)), shape=(t * q, t * n)).tocsr()


def confidence(S, rgb):
    N = S.dyn_size
    m = S.observed
    trust = np.zeros((N, 2))
    score = np.zeros_like(trust)
    images = iter(rgb)
    previous = None
    for i in range(N):
        frame = next(images, None)
        if frame is None or frame.dtype != np.uint8 or frame.shape != (720, 720, 3):
            raise ValueError(f"Expected full frame uint8 RGB at camera {i}")
        # VolumetricStage.read returns a view of a reusable pinned buffer.
        before, previous = previous, frame.copy()
        if i == 0 or S.group[i] != S.group[i - 1]:
            continue
        for s in range(2):
            # Current and preceding margins, evaluated at the same sensor locations.
            arc = m["eye_xy"][i, s, 0]
            x0, x1 = np.round(arc[[2, -3], 0]).astype(int)
            scale = m["eye_span"][i, s] / 27.0
            y0 = int(arc[:, 1].min() - 3 * scale)
            y1 = int(arc[:, 1].max() + 3 * scale)
            x0, x1 = np.clip([x0, x1], 0, 720)
            y0, y1 = np.clip([y0, y1], 0, 720)
            if x0 >= x1 or y0 >= y1:
                continue
            y, x = np.mgrid[y0:y1, x0:x1]
            mask = abs(y + 0.5 - np.interp(x + 0.5, *arc.T)) < 1.95 * scale
            if not mask.any():
                continue
            a, b = (S.image(j)[y0:y1, x0:x1][mask].astype("f") for j in [i - 1, i])
            c, d = (img[y0:y1, x0:x1][mask].astype("f") for img in (before, frame))
            motion = abs(b - a).mean()
            error = abs((b - a) - (d - c)).mean()
            # Trust the geometric motion prior only when the actual RGB movement
            # disagrees at nearly the full amplitude of source motion plus noise.
            score[i, s] = error / (12.0 + motion)
            trust[i, s] = ramp((score[i, s] - 0.50) / 0.40)
    return trust, score


def adjust(ctx, cap, rgb, output):
    out = Path(output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    S = cap.sequence
    N = S.dyn_size
    m = S.observed
    if cap.e.shape[1] != 383:
        raise ValueError("Expected GNM poses from registration")
    SEGMENTS = S.split.segments
    E, W, K = cap.e[:N], cap.W[:N], cap.K[:N]
    r = OfficialGNMRig(ctx, device="cpu")
    basis = upper_basis(r, ctx.resolve_subject()).reshape(383, -1, 3).numpy()
    shell = r.V_rest.numpy()
    idx = np.array(
        [[t[np.linspace(0, len(t) - 1, 9).round().astype(int)] for t in pair] for pair in r.eye_rims]
    )
    fixed = S.pts[~r.G["eyelid_keepabove"][S.pts]]
    rest = shell[idx]
    dist = np.linalg.norm(shell[fixed, None, :] - rest.mean((1, 2))[None], axis=2).min(1)
    nonlid = basis[:200, fixed[dist > 17.0]].reshape(200, -1)
    B = basis[:200, idx].reshape(200, -1)
    data = measure(S)
    lk, dev, support = data[..., :2], data[..., 2:4], data[..., 4]

    def project(e):
        vv = rest + (e[:, :200] @ B).reshape((-1,) + rest.shape)
        X = vv.reshape(N, -1, 3) @ W[:, :3, :3].transpose(0, 2, 1) + W[:, None, :3, 3]
        H = X @ K.transpose(0, 2, 1)
        uv = H[:, :, :2] / H[:, :, 2:]
        return uv.reshape(N, 2, 2, 9, 2), H[:, :, 2:]

    delta = change(avg(project(E)[0]))

    def reliability():
        # Require support from multiple spatial samples, forward and reverse, at a visible margin.
        gap = m["eye_gap"][:N] / m["eye_span"][:N]
        open0 = ramp((gap - 0.055) / 0.095) * (~m["eye_closed"][:N])
        # Near contact the upper and lower image motions can be indistinguishable.
        active = np.minimum(open0, np.roll(open0, 1, axis=0))
        weight = ramp((support - 0.06) / 0.56) / (1.0 + (dev[..., 1] / 0.45) ** 2)
        for start, end in SEGMENTS:
            weight[start] = 0.0
        return weight * active[:, :, None, None], open0

    def pose_basis(s, n=12):
        # Subject GNM controls consist of two independent 100-component eye groups.
        sl = slice(100 * (1 - s), 100 * (2 - s))
        sub = B[sl]
        assert np.linalg.norm(sub.reshape(100, 2, -1)[:, 1 - s]) < 1.0e-6
        skin = nonlid[sl]
        G = np.eye(100) + 170.0 * (skin @ skin.T) / skin.shape[1]
        _, v = eigh(sub @ sub.T, G)
        P = v[:, -n:].copy()
        # Camera Jacobian evaluated at the current position, full perspective.
        uv, dep = project(E)
        uv = uv.reshape(N, -1, 2)
        Pj = K @ W[:, :3, :3]
        J = (Pj[:, None, :2] - uv[:, :, :, None] * Pj[:, None, 2:3]) / dep[..., None]
        H = (P.T @ sub).reshape(n, -1, 3)
        R = np.einsum("tqij,nqj->tqin", J, H).reshape(N, 2, 2, 9, 2, n)
        return sl, P, avg(R)[:, s].reshape(N, 6, 2, n)

    def solve(s, strength=12.0, n=12, extra=0.5):
        sl, P, H = pose_basis(s, n)
        w, valid = reliability()
        # Protect contacts and their immediate onset and release. Never propagate
        # correction across a take boundary. This is a playback-only solve.
        cv0 = m["eye_closed"][:N, s].copy()
        quiet = ~cv0
        for k in (1, 2):
            for sign in (-1, 1):
                ids = np.arange(N) + k * sign
                ids = ids.clip(0, N - 1)
                ok = S.group[:N][ids] == S.group[:N]
                quiet &= ~(ok & cv0[ids])
        protected = quiet & np.roll(quiet, 1)
        q = w[:, s].reshape(N, -1) * protected[:, None]
        # Do not conflate horizontal rolling of the iris with true lid motion.
        r = (lk[:, s, ..., 1] - delta[:, s, ..., 1]).reshape(N, -1)
        # Weight the central upper margin strongest. A coherent upper discrepancy
        # with a stationary lower contour should not trigger any lower displacement.
        q = q * np.array([0.65, 1.0, 0.65, 0.32, 0.5, 0.32])
        # Protect overscanned blinks. If predicted and observed velocities agree
        # only admit the physically measured residual, with no velocity damping.
        px = (K[:, 0, 0] / (W[:, 2, 3] - 83.0)).clip(1.7, 8)
        y = H[:, :, 1] / px[:, None, None]
        A = rows(y)
        X = rows(H[:, :, 0] / px[:, None, None])
        C = diags([np.ones(N * 6), -np.ones(N * 6 - 6)], [0, -6], format="csr")
        D = C @ A
        r = r / px[:, None]
        d = E[:, sl]
        # Soft confidence for shock cancellation in expression components orthogonal to
        # the margin. Enable it only for unambiguous velocity disagreement on the same lid.
        discrepancy = abs(r) * q
        robust = np.max(discrepancy, 1)
        signal = ramp((robust - 0.14) / 0.45)
        # The two-sided measurement is a link between poses, never an absolute target.
        # Each temporal edge is attached at its second frame.
        # Permit tracking noise within 0.06mm. The optical term follows actual movement.
        links = (q * (1.0 + 3.0 * signal[:, None])).reshape(-1) * strength
        valid_edge = np.ones(N)
        for i, j in SEGMENTS:
            valid_edge[i] = 0.0
        # Across weak evidence only penalize the correction itself, never the underlying motion.
        valid_edge *= protected * np.minimum(valid[:, s], np.roll(valid[:, s], 1))
        temporal = (valid_edge[:, None] * (0.65 + 0.6 * (1.0 - q))).reshape(-1)
        # Preserve short measured excursions. Strong absolute anchors during closure.
        pin = 0.22 + 4.0 * (1 - valid[:, s])
        base = diags(pin.repeat(6))
        lhs = D.T @ diags(links + temporal) @ D + A.T @ base @ A + 0.35 * (X.T @ base @ X) + 0.13 * eye(N * n)
        rhs = D.T @ (links * ((np.maximum(0.0, 1.0 - (0.060 / (np.abs(r) + 0.0001))) * r).reshape(-1)))
        # Direct local opening velocity protects fine reversals below the per-margin
        # deadband. Only use it when both contours are tracked without disagreement.
        center = np.median(lk[:, s, ..., 1], 2)
        aperture = (center[:, 1] - center[:, 0]) - (delta[:, s, 1, 1, 1] - delta[:, s, 0, 1, 1])
        conf = np.median(w[:, s], 2).min(1)
        gain = ramp((conf - 0.40) / 0.42) * valid_edge
        spread = np.ptp(lk[:, s, :, :, 1], axis=2).max(1)
        gain *= 1.0 / (1.0 + (spread / 0.7) ** 2)
        L = D[4::6] - D[1::6]
        strength2 = gain * 72.0
        lhs += L.T @ diags(strength2) @ L
        rhs += L.T @ (strength2 * aperture / px)
        flowproj = change(d) @ np.linalg.pinv(P.T)
        Da = diags([np.ones(N * n), -np.ones(N * n - n)], [0, -n], format="csr")
        w2 = signal.repeat(n) * extra
        lhs += Da.T @ diags(w2) @ Da
        rhs -= Da.T @ (w2 * flowproj.reshape(-1))
        z = spsolve(lhs.tocsc(), rhs).reshape(N, n)
        corr = z @ P.T
        return sl, corr, robust, valid[:, s]

    def pivots(s):
        intr = K[:, 0, 0] / (W[:, 2, 3] - 83.0)
        weight, valid = reliability()
        err = np.abs((delta[:, s, :, :, 1] - lk[:, s, :, :, 1]))
        z = np.median(err * weight[:, s], axis=2)
        size = np.maximum(z[:, 0], z[:, 1] * 0.80)
        confidence = ramp((size / intr - 0.30) / 0.32) * ramp((size - 0.76) / 0.75)
        return confidence

    def window(w):
        # Local motion on either side of an inconsistent edge. Compact cubic falloff.
        r = np.arange(N)
        segment = np.cumsum(np.r_[True, S.group[1:N] != S.group[: N - 1]])
        support = np.zeros(N)
        for i in np.where(w > 0)[0]:
            idx = np.where((abs(r - i + 0.5) <= 6.5) & (segment == segment[i]))[0]
            support[idx] = np.maximum(support[idx], w[i] * ramp((6.5 - np.abs(idx - i + 0.5)) / 5.0))
        return support

    trust, score = confidence(S, rgb)
    del rgb
    revised = cap.e.copy()
    activity = []
    for s in (0, 1):
        sl, corr, _, _ = solve(s)
        weights = window(pivots(s) * trust[:, s])
        target = np.clip(E[:, sl] + corr, -3.5, 3.5)
        revised[:N, sl] = E[:, sl] + weights[:, None] * (target - E[:, sl])
        activity.append(weights)
    if not np.isfinite(revised).all():
        raise FloatingPointError("Non-finite tracked playback")
    if not np.array_equal(revised[:, 200:], cap.e[:, 200:]) or not np.array_equal(revised[N:], cap.e[N:]):
        raise ValueError("A playback correction crossed the upper-face or performance boundary")
    corrected = out / "tracks.npz"
    np.savez(corrected, e=revised, g=cap.g, W=cap.W, K=cap.K)
    np.savez_compressed(
        out / "quality.npz", confidence=trust, discrepancy=score, activity=np.stack(activity), flow=data
    )
    torso = None
    if cap.torso is not None:
        torso = out / "torso.npy"
        np.save(torso, cap.torso)
    meta = asdict(S.paths)
    meta.update(review_ranges(S.split))
    meta.update(driver=corrected.resolve(), purpose="playback", torso=torso.resolve() if torso else None)
    _write(out / "playback.json", meta)
    RegisteredCapture.from_json(out / "playback.json")
    print("Playback-only changes", np.any(revised != cap.e, axis=1).sum(), "of", N)
    return corrected


def render_dynamic(ctx, cap):
    from itertools import islice
    import torch
    from ..volumetric.replay import camera_rows
    from ..volumetric.stage import VolumetricStage

    with torch.no_grad():
        stage = VolumetricStage(ctx, fade=False, base=0, integrate=True, torso="unified", verbose=False)
        for e, g, w, k, joints in islice(camera_rows(cap), cap.sequence.dyn_size):
            yield stage.read(stage.render(e, g, w, k, 720, torso=joints))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "renders",
        nargs="?",
        type=Path,
        help="Full-camera evaluation folder containing rgb.npy and driver.npz",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv.setNumThreads(1)
    ctx = AssetContext.from_json(args.actor)
    cap = RegisteredCapture.from_json(args.capture)
    if args.renders is None:
        adjust(ctx, cap, render_dynamic(ctx, cap), args.out)
        return
    with np.load(args.renders / "driver.npz") as poses:
        for k in ("e", "g", "W", "K"):
            if not np.array_equal(poses[k], getattr(cap, k)):
                raise ValueError(f"The source and rendered driver differ in {k}")
    adjust(ctx, cap, np.load(args.renders / "rgb.npy", "r"), args.out)


if __name__ == "__main__":
    main()

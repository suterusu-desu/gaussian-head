"""Training-only limbus arcs, refracted pigment and scleral witness extraction.

The iris ellipse is measured in each rotating eye's coordinates. It guides
sampling in a calibrated training view, never a screen-space texture.
"""

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..volumetric.optics import anatomy
from .appearance_calibration import _unit as unit


def mv(A, x):
    return (A @ x[..., None])[..., 0]


def frame(n):
    t = unit(np.cross(n, np.array([0.0, 1.0, 0.0])))
    return np.stack([t, np.cross(t, n), n], axis=-1)


def project(P, x):
    y = P[:, :3] @ x.reshape(-1, 3).T + P[:, 3:4]
    return (y[:2] / y[2:]).T.reshape(x.shape[:-1] + (2,))


def smooth(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def rays(cap, r):
    W, K, g = cap.W, cap.K, cap.g
    center, n, R, _C, _lim = anatomy(r)
    F = frame(n)
    mat = Rotation.from_rotvec(np.radians(np.c_[g[:, 1], -g[:, 0], np.zeros(len(g))])).as_matrix()
    R = mat[:, None] @ F[None]
    T = W[:, None, :3, :3] @ R
    p = W[:, None, :3, 3] + mv(W[:, None, :3, :3], center[None])
    # P[j,side] transforms a point in the actor's separate eye-local frame.
    P = K[:, None] @ np.concatenate([T, p[:, :, :, None]], axis=-1)
    o = -mv(T.swapaxes(2, 3), p)
    inv = np.linalg.inv(P[:, :, :, :3])
    return P, o, inv


def observe(image, P, m, j, s, prior):
    a, b = m["eye_xy"][j, s]
    span = m["eye_span"][j, s]
    if m["eye_conf"][j, s] < 0.38 or m["iris_conf"][j, s] < 0.16 or m["eye_closed"][j, s] or span < 32:
        return
    if np.max(b[:, 1] - a[:, 1]) < 0.09 * span:
        return
    phase = np.linspace(-np.pi, np.pi, 84, endpoint=False)
    dirs = np.stack([np.cos(phase), np.sin(phase)], -1)
    u, v, rx, ry, h = prior
    measured = m["iris_xy"][j, s]
    if (
        not np.isfinite(measured).all()
        or np.linalg.norm(project(P, np.array([u, v, h])) - measured) > 0.082 * span
    ):
        return
    t = np.linspace(-2.3, 2.3, 61)
    xy = np.array([u, v]) + dirs[:, None, :] * (np.array([rx, ry]) + t[None, :, None])
    z = np.full(xy.shape[:-1] + (1,), h)
    uv = project(P, np.concatenate([xy, z], -1))
    x, y = uv[:, :, 0], uv[:, :, 1]
    near = 0.036 * span + 0.45
    possible = (x > a[0, 0] + 0.064 * span) & (x < a[-1, 0] - 0.064 * span)
    possible &= (y > np.interp(x, a[:, 0], a[:, 1]) + near) & (y < np.interp(x, b[:, 0], b[:, 1]) - near)
    possible &= (x > 6) & (y > 6) & (x < 714) & (y < 714)
    px = cv.remap(image, x.astype("f"), y.astype("f"), cv.INTER_LINEAR).astype("f") / 255.0
    red, green, blue = px.transpose(2, 0, 1)
    # Sclera is brighter, distinctly less chromatic and has higher blue
    # than the iris. Disfavor the catchlight and dark canthus transitions.
    inner = px[:, :-12, :].mean(-1)
    outer = px[:, 12:, :].mean(-1)
    diff = px[:, 12:, :] - px[:, :-12, :]
    score = (
        (diff[:, :, 1] * 0.62 + diff[:, :, 2] * 0.38)
        * smooth((0.54 - inner) / 0.22)
        * smooth((outer - 0.29) / 0.31)
    )
    score *= smooth((0.185 - red[:, 12:] + green[:, 12:]) / 0.105)
    score *= smooth((0.095 - blue[:, 12:] + red[:, 12:]) / 0.065)
    score *= np.exp(-0.5 * (t[6:-6] / 1.44) ** 2)
    score *= possible[:, 6:-6]
    i = score.argmax(1)
    ok = score.max(1) > 0.145
    if ok.sum() < 4:
        return
    w = np.arange(len(i))
    valley = score[w, i]
    # Subsample a profile centroid of the local derivative. No temporal smoothing.
    roi = np.abs(np.arange(len(t) - 12)[None] - i[:, None]) < 5
    ow = (np.maximum(score, 0.0) ** 3) * roi
    vals = (ow[:, :, None] * uv[:, 6:-6]).sum(1) / np.maximum(ow.sum(1, keepdims=True), 0.000001)
    return vals[ok], valley[ok], phase[ok]


def sample(S, P, base):
    px = []
    wg = []
    ii = []
    aa = []
    ss = []
    ids = np.flatnonzero(~S.check)
    for j in ids:
        im = S.image(j)
        for s in range(2):
            o = observe(im, P[j, s], S.observed, j, s, base[s])
            if o is None:
                continue
            x, w, a = o
            px.append(x)
            wg.append(w)
            aa.append(a)
            ii.extend([j] * len(x))
            ss.extend([s] * len(x))
    if not px or len(set(ss)) != 2:
        raise ValueError("Need observed limbus arcs on both eyes")
    out = {
        "uv": np.vstack(px),
        "w": np.hstack(wg),
        "i": np.array(ii),
        "s": np.array(ss),
        "phase": np.hstack(aa),
    }
    if S.check[out["i"]].any():
        raise ValueError("Regression view reached optical calibration")
    return out


def fit(S, poses, d, prior):
    _P, o, inv = poses
    xy, w, i, s = [d[k] for k in ("uv", "w", "i", "s")]
    ori = o[i, s]
    v = mv(inv[i, s], np.c_[xy, np.ones(len(xy))])
    take = S.group[i]
    bias = np.bincount(take)[take]
    # Cap the influence of long static holds. Preserve useful macros.
    importance = np.minimum(2.5, (len(i) * 0.17 / bias) ** 0.5)
    w = np.clip(w / 0.47, 0.1, 1.5) * importance
    # Normalize conic residual by image-plane sensitivity of this ray.
    v = v / v[:, 2:]
    A = ori[:, :2] - v[:, :2] * ori[:, 2:]
    a = np.minimum(1.0, 0.065 / np.maximum(0.06, np.linalg.norm(v[:, :2], axis=1)) + 0.49)

    def signed(q):
        x, y, rx, ry, h = q.reshape(2, 5)[s].T
        u = (A[:, 0] + v[:, 0] * h - x) / rx
        b = (A[:, 1] + v[:, 1] * h - y) / ry
        return (np.hypot(u, b) - 1.0) * 5.5

    def objective(q):
        z = q.reshape(2, 5)
        penalty = (z - prior) * np.array([2.0, 2.0, 3.0, 3.0, 6.0])
        # Use soft-L1 on photographed samples, keeping the shape regularizers
        # quadratic. A robust penalty on the prior itself permits the weakly
        # observed vertical radius to collapse in partially closed views.
        r = signed(q) * np.sqrt(w * a)
        residual = r * np.sqrt(2 / (1 + np.sqrt(1 + (r / 0.23) ** 2)))
        return np.r_[residual, 8 * penalty.ravel(), 10.0 * (z[0, 2:] - z[1, 2:])]

    q = least_squares(
        objective,
        prior.ravel(),
        bounds=((prior - [1.6, 1.6, 0.9, 0.9, 2.3]).ravel(), (prior + [1.6, 1.6, 1.05, 1.05, 1.5]).ravel()),
    )
    print("observations", len(i), "frames", len(np.unique(i)), "fit", q.x.reshape(2, 5).round(4))

    if not q.success or not np.isfinite(q.x).all():
        raise ValueError("Could not fit finite limbus parameters")
    return q.x.reshape(2, 5)


def apparent_depth(lines, maximum):
    """Triangulate a common sampling depth from rays in two rotating eye frames.

    Each eye has its own lateral offset. Eliminate the offsets before fitting
    parallax, so a narrow baseline or an eccentric pupil cannot fake depth.
    This sets the sampling chart only. The refractive lens and its material
    stay on the measured 3D field.
    """
    if not np.isfinite(maximum) or maximum < 9:
        raise ValueError("Invalid corneal extent")
    start = min(11.0, maximum)
    z = start
    weights = [np.ones(len(u)) for u, _ in lines]
    for _ in range(10):
        numer = denom = 0.0
        for i, (u, d) in enumerate(lines):
            w = weights[i]
            center = np.average(u + d * (z - start), axis=0, weights=w)
            error = np.linalg.norm(u + d * (z - start) - center, axis=1)
            w = weights[i] = 1.0 / np.sqrt(1.0 + (error / 0.48) ** 2)
            du = u - np.average(u, axis=0, weights=w)
            dd = d - np.average(d, axis=0, weights=w)
            numer -= (w[:, None] * du * dd).sum()
            denom += (w[:, None] * dd**2).sum()
        if denom < 0.2:
            return start
        z = np.clip(start + numer / (denom + 0.10), 9.0, maximum)
    return float(z)


def initial_ellipse(seq, poses, maximum=15.5):
    """Backproject reliable iris centers into each rotating eye before searching for arcs.

    A neutral geometry fit can leave the optical axis several millimeters from
    the apparent pupil. Starting the radial search there can lock onto lashes.
    """
    _, origin, inv = poses
    obs = seq.observed
    valid = (
        ~seq.check[:, None]
        & ~obs["eye_closed"].astype(bool)
        & (obs["iris_conf"] > 0.35)
        & (obs["eye_conf"] > 0.44)
        & np.isfinite(obs["iris_xy"]).all(-1)
    )
    start = min(11.0, maximum)
    prior = np.tile([0.0, 0.0, 5.6, 5.6, start], (2, 1))
    lines = []
    for side in (0, 1):
        ids = np.flatnonzero(valid[:, side])
        if len(ids) < 6:
            raise ValueError(f"Not enough reliable iris centers on side {side}")
        rays = mv(inv[ids, side], np.c_[obs["iris_xy"][ids, side], np.ones(len(ids))])
        src = origin[ids, side]
        if not np.isfinite(rays).all() or np.any(np.abs(rays[:, 2]) < 1e-7):
            raise ValueError("Degenerate iris camera rays")
        slope = rays[:, :2] / rays[:, 2:]
        lines.append((src[:, :2] + slope * (start - src[:, 2:]), slope))
    prior[:, 4] = apparent_depth(lines, maximum)
    for side, (u, d) in enumerate(lines):
        projected = u + d * (prior[side, 4] - start)
        prior[side, :2] = np.clip(np.median(projected, 0), -3.0, 3.0)
    return prior


def convergence(seq, poses, chart, samples):
    """Estimate bilateral convergence from the visible borders within each take.

    Gaze supplies one rotation for two eyes. Convergence varies with fixation
    distance. Estimate only the antisymmetric residual in the training sample
    masks. Keep the common chart, the Gaussian geometry and the driver intact.
    """
    _, origins, inv = poses
    i, side = samples["i"], samples["s"]
    if np.any(seq.check[i]):
        raise ValueError("Excluded observations in binocular calibration")
    x, y, rx, ry, h = chart[side].T
    v = mv(inv[i, side], np.c_[samples["uv"], np.ones(len(i))])
    o = origins[i, side]
    uv = o[:, :2] + v[:, :2] * ((h[:, None] - o[:, 2:]) / v[:, 2:])
    sign = 1 - 2 * side
    result = np.zeros(origins.shape[:2])

    def offset(mask):
        u = (uv[mask, 0] - x[mask]) / rx[mask]
        b = (uv[mask, 1] - y[mask]) / ry[mask]
        direction = sign[mask] / rx[mask]
        wt = np.sqrt(samples["w"][mask])

        def residual(theta):
            z = 5.5 * (np.hypot(u - direction * theta[0], b) - 1.0)
            return np.r_[wt * z * np.sqrt(2.0 / (1.0 + np.sqrt(1.0 + (z / 0.22) ** 2))), 2.5 * theta]

        return least_squares(residual, [0.0], bounds=(-0.75, 0.75)).x[0]

    for a, b in seq.ranges:
        mask = (i >= a) & (i < b)
        eyes = [mask & (side == s) for s in range(2)]
        if any(len(np.unique(i[m])) < 6 or m.sum() < 60 for m in eyes):
            continue
        left, right = (offset(m) for m in eyes)
        # Require two opposing shifts above the edge localization uncertainty.
        # A common lateral drift usually reflects gaze error or occlusion.
        if left * right <= 0.0 or min(abs(left), abs(right)) < 0.12:
            continue
        shift = offset(mask)
        result[a:b] = [shift, -shift]
    return result


def limbus(cap, rig):
    """Refine measured iris ellipses against two rounds of radial edge samples."""
    poses = rays(cap, rig)
    center, _, radius, cornea, _ = anatomy(rig)
    apex = np.linalg.norm(cornea - center, axis=1) + radius
    prior = q = initial_ellipse(cap.sequence, poses, maximum=float(apex.min()))
    for _ in range(2):
        q = fit(cap.sequence, poses, sample(cap.sequence, poses[0], q), prior)
    p = poses[0]
    H = np.concatenate([p[:, :, :, :2], p[:, :, :, 2:3] * q[None, :, None, 4:5] + p[:, :, :, 3:4]], 3)
    offset = convergence(cap.sequence, poses, q, sample(cap.sequence, p, q))
    H[:, :, :, 2] += H[:, :, :, 0] * offset[..., None]
    return q, H, np.linalg.inv(H)


def uv(A, x):
    t = x @ A[:, :2].T + A[:, 2]
    return t[..., :2] / t[..., 2:3]


def one(i, s, image, m, Q, H, inv):
    if m["eye_closed"][i, s]:
        return
    a, b = m["eye_xy"][i, s].astype("f")
    span = float(m["eye_span"][i, s])
    gap = float(m["eye_gap"][i, s])
    ec = float(m["eye_conf"][i, s])
    ic = float(m["iris_conf"][i, s])
    if not (ec > 0.44 and ic > 0.20 and span >= 38 and 0.097 < gap / span < 0.55):
        return
    if not (np.isfinite([a, b]).all() and np.isfinite(m["iris_xy"][i, s]).all()):
        return
    if min(np.diff(a[:, 0]).min(), np.diff(b[:, 0]).min()) < 0.25:
        return
    if np.max(np.abs(np.diff(np.stack([a[:, 1], b[:, 1]]), 2, axis=1))) > span * 0.056:
        return
    c = uv(H[i, s], Q[s, :2])
    err = float(np.linalg.norm(c - m["iris_xy"][i, s]) / span)
    if not err < 0.082:
        return
    u0 = int(a[0, 0])
    u1 = int(np.ceil(a[-1, 0]))
    v0 = int(np.floor(a[:, 1].min()))
    v1 = int(np.ceil(b[:, 1].max()))
    if u0 < 1 or v0 < 1 or u1 > 719 or v1 > 719 or v1 - v0 < 6:
        return
    yi, xi = np.mgrid[v0:v1, u0:u1]
    x = xi + 0.5
    y = yi + 0.5
    u = (x - a[0, 0]) / (a[-1, 0] - a[0, 0])
    dt = y - np.interp(x, a[:, 0], a[:, 1])
    db = np.interp(x, b[:, 0], b[:, 1]) - y
    dh = dt + db
    # A shutter transition can leave a narrow but confidently visible lens.
    # Require the local margins themselves to certify clearance on both sides.
    top = np.maximum(2.75, np.minimum(0.035 * span, 0.225 * dh))
    bot = np.maximum(2.50, np.minimum(0.034 * span, 0.215 * dh))
    valid = (u > 0.131) & (u < 0.869) & (dt > top) & (db > bot) & (dh > 0.09 * span) & (dh > 7.0)
    if valid.sum() < 15:
        return
    q = uv(inv[i, s], np.stack([x, y], 2))
    rho = np.linalg.norm((q - Q[s, :2]) / Q[s, 2:4], axis=2)
    rgb = image[v0:v1, u0:u1].astype("f")
    r, g, blue = rgb.transpose(2, 0, 1)
    sr, sg, sb = cv.GaussianBlur(rgb, (3, 3), 0.78).transpose(2, 0, 1)
    # Dark strands hanging from the upper margin are not globe surface.
    # Near the upper rim also require lateral photometric continuity.
    black = cv.morphologyEx(g, cv.MORPH_CLOSE, np.ones((1, 5), "u1")) - g
    strand = (black > 16) & (dt < 0.108 * span)
    dark = (g < 87) & (sg < 92) & (r - g < 34) & (r - blue < 48) & (blue < 95)
    pale = (sg > 74) & (sb > 64) & (sr - sg < 28) & (sr - sb < 41) & (r - g < 31) & (r - blue < 43) & (g > 69)
    # Separate confirmed reflection cores from refracted pigment, but retain
    # their ambient fringe in the total native RGB target.
    gl = m["glint_xy"][i, s]
    shine = np.zeros_like(valid)
    if m["glint_conf"][i, s] > 0.35 and np.isfinite(gl).all():
        ray = np.hypot(x - gl[0], y - gl[1]) / span
        shine = (ray < 0.102) & (rho < 1.04) & (blue > r + 1) & (sb > sr) & (g > 75) & (blue > 81)
    # Bound the limbus by observed iris and sclera on opposite sides of
    # the same native row. Avoid ambiguous red corners, lashes and wet line.
    witness = valid & ~strand
    iris = witness & (rho < 0.86) & dark
    white = witness & (rho > 1.19) & pale
    if iris.sum() < max(10, 0.0016 * span**2) or white.sum() < max(8, 0.0012 * span**2):
        return

    def adjacent(a):
        return cv.dilate(a.astype("u1"), np.ones((3, 2 * int(np.ceil(0.14 * span)) + 1), "u1")) > 0

    boundary = witness & (rho >= 0.86) & (rho <= 1.19) & adjacent(iris) & adjacent(white)
    boundary &= dark | pale | ((r - g < 25) & (r - blue < 37))
    kind = np.zeros_like(xi, "u1")
    kind[iris] = 2
    kind[white] = 3
    kind[witness & shine] = 4
    kind[boundary & ~shine] = 5
    use = kind > 0
    # Confidence is asymmetric. Native lid uncertainty is a geometric
    # issue. Local high-frequency texture can be valid photometric evidence.
    base = np.sqrt(ec * ic) * (1.0 - 0.52 * smooth((err - 0.021) / 0.055))
    base *= 0.54 + 0.46 * smooth((gap / span - 0.115) / 0.091)
    near = smooth(np.minimum(dt - top, db - bot) / (0.044 * span))
    weight = base * (0.39 + 0.61 * near)
    weight *= np.where(kind == 5, 0.83, 1.0)
    photo = base * (0.52 + 0.48 * near)
    photo *= np.where(kind == 5, 0.92, 1.0)
    # Exclude physically mixed near-lid pixels from high-confidence training.
    geom = weight[use].astype("f")
    return {
        "xy": np.stack([xi[use], yi[use]], 1).astype("int32"),
        "target": np.ones(len(geom), "f"),
        "weight": geom,
        "region": kind[use],
        "rho": rho[use].astype("f"),
        "rgb": rgb[use] / 255.0,
        "photo": photo[use].astype("f"),
        "clearance": np.stack([dt[use], db[use]], 1).astype("f") / span,
    }


def probes(seq, i, projection):
    """Only confident interior samples. Keep native pixel spacing and eye labels."""
    if seq.check[i]:
        raise ValueError("Regression view cannot provide training evidence")
    image = seq.image(i)
    rows = []
    for side in (0, 1):
        record = one(i, side, image, seq.observed, *projection)
        if record is not None:
            record["eye"] = np.full(len(record["xy"]), 2 * i + side, dtype=np.int64)
            rows.append(record)
    if not rows:
        return None
    result = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError(f"Invalid ocular measurements in view {i}")
    return result

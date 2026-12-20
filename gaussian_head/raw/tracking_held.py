"""Register three static expression sweeps and a sequence of macro gaze holds.

Uses one similarity gauge and one measured expression per static sweep, never
independent per-view expression fits. Macro holds share eye angles and permit
slow camera drift. These are geometric estimates before appearance fitting.
"""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..volumetric.base_rig import rodrigues as rotvec
from .geometry import project
from .tracking import segments
from .tracking_solve import MP, cpu, fp

GAZE = [(0, 21, (0, 0)), (42, 84, (0, -39)), (117, 132, (0, 21)), (144, 156, (-33, 12)), (177, 198, (34, 13))]


def poses(rows, expr):
    """Take-relative calibration cues for the five-clip performance protocol."""

    def pose(take, frame, radius=2):
        start, stop = rows[take - 1]
        if not radius <= frame < stop - start - radius:
            raise ValueError("Missing calibration cue in performance clip")
        return expr[start + frame - radius : start + frame + radius + 1].mean(0)

    blink = np.zeros(383, "f")
    blink[:200] = (0.65 * pose(1, 43, 8) + 0.35 * pose(5, 41, 6))[:200]
    wide = pose(4, 165, 1)[:200]
    return [blink, pose(2, 80, 0), pose(5, 156, 0)], wide


def T(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cpu")


def _static(k, a, obs, subject, controls, seed, *, full_head=False):
    import cv2

    if not np.array_equal(a["f"], obs["f"]):
        raise ValueError("Camera and landmark rows disagree")
    m = obs["camera"].copy()
    K = obs["K"]
    quality = obs["sparse"]
    registered = obs["registered"]
    middle = len(m) // 2
    if not registered[middle] or registered.sum() < 2:
        raise ValueError("Expected a registered center and a nonzero baseline")
    first, last = np.flatnonzero(registered)[[0, -1]]
    m[~registered] = m[middle]
    rel = m[:, :, :3] @ m[middle, :, :3].T
    trans = m[:, :, 3] - rel @ m[middle, :, 3]
    f = a["f"]
    target, wt = targets(k, a)
    wt[~registered] = 0
    L = subject.lm
    basis = subject.beta.reshape(383, -1)

    def xyz(pose):
        return L + (pose[:383] @ basis).reshape(-1, 3)

    x = xyz(seed)

    def gauges(p):
        R = rel @ cv2.Rodrigues(p[:3])[0]
        t = rel @ p[3:6] + trans * p[6]
        return np.concatenate([R, t[:, :, None]], 2)

    def err(p):
        mat = gauges(p)
        b = x @ mat[:, :, :3].transpose(0, 2, 1) + mat[:, None, :, 3]
        return b[:, :, :2] * K[0, 0] / b[:, :, 2:] + 360 - target

    initZ = K[0, 0] / (2.73 if k == 1 else 2.21) + 85
    baseline = np.linalg.norm(trans[first] - trans[last])
    if not np.isfinite(baseline) or baseline < 1e-9:
        raise ValueError("Degenerate camera sweep")
    scale = initZ * np.linalg.norm(rel[first, :, 2] - rel[last, :, 2]) / baseline
    start = np.array([0.0, 0.0, 0.0, -4.0, -15.0, initZ, scale])
    out = least_squares(
        lambda p: (wt[:, :, None] * err(p)).ravel(), start, x_scale="jac", loss="soft_l1", f_scale=7.0
    )
    gauge = out.x
    if not np.isfinite(gauge).all() or gauge[6] <= 0:
        raise ValueError("Inverted camera sweep")
    # Reject eye change in the smile and the late jaw close. Also reject outliers in the
    # GNM registration, without using landmark detections to replace stereo poses.
    initial = err(gauge)
    err0 = np.linalg.norm(initial[:, [27, 28, 29, 30, 33, 39, 42, 48, 54, 62, 66]], axis=2)
    active = registered.copy()
    if full_head:
        from .performance import signatures

        gap, width, lids, _ = signatures(a["xy"]).T
        if k == 2:
            active &= (width > .55) & (gap > .045) & (lids > .07)
        if k == 3:
            active &= gap > .18
    elif k == 2:
        active &= ~((f >= 159) & (f <= 177)) & (f <= 210) & (f >= 9)
    elif k == 3:
        active &= f <= 189
    active &= (np.median(err0, axis=1) < np.median(err0[registered]) * 2.0 + 3) & (quality[:, 2] < 0.66)
    if active.sum() <= 20:
        raise ValueError("Too few reliable registered frames")
    flags = T(active[:, None] * wt)
    y = T(target)
    r, t = T(rel), T(trans)
    init = T(gauge)
    prior = T(seed[:383])
    correction = torch.zeros(390, requires_grad=True)
    spread = T(np.r_[0.025, 0.025, 0.014, 2.0, 2.0, 21.0, gauge[6] * 0.012])
    sigma = np.clip(np.std(controls, 0), 0.035, 0.55)
    # The orbit of closed eyes has an invariant closed seal and resting mouth.
    if k == 1:
        sigma[200:] = 0
    if k != 1:
        sigma[:200] *= 0.40
    base, betas = T(L), T(basis)

    def model():
        p = init + correction[:7] * spread
        e = (prior + correction[7:] * T(sigma)).clamp(-3, 3)
        pts = base + (e @ betas).view(68, 3)
        R = r @ rotvec(p[:3])
        tr = r @ p[3:6] + t * p[6]
        q = pts @ R.transpose(1, 2) + tr[:, None]
        uv = q[:, :, :2] * (K[0, 0] / q[:, :, 2:]) + 360
        return p, e, uv, pts

    opt = torch.optim.LBFGS([correction], lr=0.62, max_iter=170, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        _p, _e, uv, pts = model()
        val = (flags[:, :, None] * 32 * ((1 + ((uv - y) / 4).square()).sqrt() - 1)).sum() / active.sum()
        val += 0.98 * correction[7:].square().sum() + 0.14 * correction[:7].square().sum()
        if k == 1:
            val += 130 * (pts[[41, 40, 47, 46], 1] - pts[[37, 38, 43, 44], 1] - 0.12).square().sum()
        val.backward()
        return val

    opt.step(closure)
    p, e, uv, _pts = map(cpu, model())
    W = np.tile(np.eye(4), (len(f), 1, 1))
    W[:, :3] = gauges(p)
    angles = -Rotation.from_matrix(W[:, :3, :3]).as_euler("yxz", degrees=True)[:, 0]
    rim = [36, 39, 42, 45] if k == 1 else [48, 54, 62, 66]
    guide = np.linalg.norm(uv[:, rim] - target[:, rim], axis=2)

    if not np.isfinite(W).all() or not np.isfinite(e).all():
        raise ValueError("Unstable expression sweep gauge")
    W[~registered] = np.eye(4)
    return {
        "f": f,
        "W": fp(W),
        "K": fp(K),
        "u": fp(np.r_[e, 0, 0]),
        "valid": active,
        "yaw": angles,
        "sparse": quality,
        "guide": guide,
        "xy": a["xy"],
    }


def targets(k, a):
    # Reliable landmarks for a 7-DOF gauge, avoiding unreliable silhouette correspondences.
    b = a["xy"][:, MP].copy()
    weight = np.zeros((len(b), 68))
    weight[:, [8, 27, 28, 29, 30, 31, 33, 35, 36, 39, 42, 45, 48, 54, 62, 66]] = 1
    weight[:, 17:27] = 0.16
    weight[:, 48:68] += 0.45
    weight[:, [36, 45]] = 0.32
    weight[:, [31, 33, 35, 48, 54]] = 0.62
    weight[:, [8, 27]] = 0.61
    if k == 1:
        weight[:, 36:48] = 0.18
    weight /= np.sqrt(1 + (a["sd"][:, MP] / 4) ** 2)
    return b, weight


def _macro(a, subject, anchor, others, blink, wide, held):
    import cv2

    x = a["xy"]
    f = a["f"]
    K = subject.K.astype(float)
    L = subject.lm
    origin = project(L, anchor, K) - others[MP]
    target = x[:, MP] + origin * 0.86
    ids = np.r_[8, 27:36, 36, 39, 42, 45, 48, 54, 57]
    u = np.zeros((len(x), 385), "f4")
    valid = np.zeros(len(x), bool)
    W = np.tile(np.eye(4), (len(x), 1, 1))
    for start, end, g in held:
        rows = np.where((f >= start) & (f <= end))[0]
        if not len(rows) or valid[rows].any():
            raise ValueError("Missing or overlapping gaze holds")
        valid[rows] = True
        u[rows, 383:] = g
        if g[1] < 0:
            u[rows, :200] = 0.48 * wide
        if g[1] > 0:
            u[rows, :200] = (0.38 if g[0] == 0 else 0.24) * blink[:200]
        # Only fit rigid head drift. Exclude the moving iris and upper/lower lids.
        for j in rows:

            def mat(p):
                m = np.eye(4)
                m[:3, :3] = cv2.Rodrigues(p[:3])[0]
                m[:3, 3] = p[3:]
                return m

            sol = least_squares(
                lambda p, j=j: (project(L[ids], mat(p), K) - target[j, ids]).ravel(),
                [0.1, 0.0, 0.0, -7.0, -32.0, 1040.0],
                loss="soft_l1",
                f_scale=3,
            )
            W[j] = mat(sol.x)
        R = Rotation.from_matrix(W[rows, :3, :3]).as_rotvec()
        W[rows, :3, :3] = Rotation.from_rotvec(gaussian_filter1d(R, 1.25, axis=0)).as_matrix()
        W[rows, :3, 3] = gaussian_filter1d(W[rows, :3, 3], 1.15, axis=0)

    return {
        "f": f,
        "W": fp(W),
        "K": fp(K),
        "xy": x,
        "u": u,
        "valid": valid,
        "yaw": -Rotation.from_matrix(W[:, :3, :3]).as_euler("yxz", degrees=True)[:, 0],
    }


def register(data, subject, out, result, xy):
    rows = segments(data)
    full_head = data.get("full_head", False)
    if full_head:
        from ..volumetric.train.data import SplitSpec
        from .performance import performance

        samples = performance(xy, SplitSpec())
        seeds = [np.median(result["e"][samples[key]], axis=0) for key in ("blink", "grin", "vowel")]
        seeds[0][200:] = 0
        wide = np.median(result["e"][samples["wide"], :200], axis=0)
    else:
        seeds, wide = poses(rows, result["e"])
    for k in range(1, 5):
        with np.load(out / f"tracked{k}.npz", allow_pickle=False) as f:
            a = dict(f)
        if k < 4:
            with np.load(out / f"cameras{k}.npz", allow_pickle=False) as f:
                solution = _static(k, a, dict(f), subject, result["e"], seeds[k - 1], full_head=full_head)
        else:
            i = rows[-1][0]
            measured = data.get("measure_gaze_holds", False)
            if measured:
                from .fixations import fixations

                holds = fixations(a["xy"], a["f"])
                print("Measured fixations", holds, flush=True)
            else:
                holds = data.get("gaze_holds", GAZE)
            solution = _macro(a, subject, result["W"][i], xy[i], seeds[0], wide, holds)
            if measured:
                solution["measured_holds"] = np.array(True)
        if any(not np.isfinite(v).all() for v in solution.values()):
            raise ValueError(f"Nonfinite registration in sweep {k}")
        np.savez(out / f"fit{k}.npz", **solution)
        selected = solution["valid"]
        print("sweep", k, "retained", selected.sum(), "yaw", solution["yaw"][selected][[0, -1]], flush=True)

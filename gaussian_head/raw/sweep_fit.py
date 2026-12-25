"""One static expression across a calibrated sweep, with explicit evaluation angles.

The entire film establishes camera motion using feature tracks. Facial evidence
outside the admitted views does not enter the subject alignment, GMR prior,
expression update, iris initialization or any appearance objective.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def withheld(yaw, pad=0.0):
    a = np.abs(yaw)
    return ((a >= 16 - pad) & (a <= 24 + pad)) | ((a >= 38 - pad) & (a <= 48 + pad))


def admitted(yaw, margins, role):
    f = np.arange(len(yaw))
    early = f < 180 if role == "laugh" else np.ones(len(f), bool)
    return early & (np.min(margins, axis=1) > 0) & (np.abs(yaw) < 55) & ~withheld(yaw, 2.5)


def angles(W):
    c = -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3]) - [5.0, 30.0, 0.0]
    yaw = np.rad2deg(np.arctan2(c[:, 0], -c[:, 2]))
    elev = np.rad2deg(np.arctan2(c[:, 1], np.linalg.norm(c[:, [0, 2]], axis=1)))
    return yaw, elev


def cameras(stereo, n):
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline

    valid = stereo["registered"]
    f, pose = stereo["f"][valid], stereo["camera"][valid]
    if f[0] > 3 or f[-1] < n - 4 or np.diff(f).max() > 9:
        raise ValueError("Too large a gap in camera trajectory")
    M = np.tile(np.eye(4), (n, 1, 1))
    M[:, :3, :3] = RotationSpline(f, Rotation.from_matrix(pose[:, :3, :3]))(np.arange(n)).as_matrix()
    M[:, :3, 3] = CubicSpline(f, pose[:, :3, 3])(np.arange(n))
    return M, np.tile(stereo["K"].astype(float), (n, 1, 1))


def oriented(X, xy, K, w):
    import cv2

    mask = (w > 0.038) & np.isfinite(xy).all(1)
    if mask.sum() < 45:
        raise ValueError("Insufficient rigid face support")
    p, q = X[mask].astype(float), xy[mask].astype(float)
    ok, r, t = cv2.solvePnP(p, q, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or t[2, 0] < 0:
        raise ValueError("Cannot establish a head pose")
    state = np.r_[r[:, 0], t[:, 0]]
    for _ in range(10):
        uv, J = cv2.projectPoints(p, state[:3], state[3:], K, None)
        e = uv[:, 0] - q
        weight = w[mask] / np.sqrt(1.0 + (e * e).sum(1) / 9)
        root = np.repeat(np.sqrt(weight), 2)
        dx = np.linalg.lstsq(J[:, :6] * root[:, None], -e.ravel() * root, rcond=None)[0]
        state += dx
        if np.linalg.norm(dx) < 1e-6:
            break
    W = np.eye(4)
    W[:3, :3] = cv2.Rodrigues(state[:3])[0]
    W[:3, 3] = state[3:]
    return W


def coordinates(M, P):
    import cv2
    from scipy.spatial.transform import Rotation

    def centers(W):
        return -np.einsum("nji,nj->ni", W[:, :3, :3], W[:, :3, 3])

    c1, c2 = centers(M), centers(P)
    R = Rotation.from_matrix(M[:, :3, :3].transpose(0, 2, 1) @ P[:, :3, :3]).mean().as_matrix()
    rel1 = (c1 - c1.mean(0)) @ R
    rel2 = c2 - c2.mean(0)
    scale = (rel1 * rel2).sum() / (rel1 * rel1).sum()
    t = scale * c1.mean(0) - R @ c2.mean(0)
    u = np.r_[cv2.Rodrigues(R)[0][:, 0], t, scale]
    if not np.isfinite(u).all() or scale <= 0:
        raise ValueError("Invalid orientation or scale")
    return u


def world(M, u):
    import cv2

    W = M.copy()
    W[:, :3, :3] = M[:, :3, :3] @ cv2.Rodrigues(u[:3])[0]
    W[:, :3, 3] = M[:, :3, :3] @ u[3:6] + u[6] * M[:, :3, 3]
    return W


def project(W, X, K):
    uv = X @ W[:, :3, :3].transpose(0, 2, 1) + W[:, None, :3, 3]
    h = uv @ K.transpose(0, 2, 1)
    return h[:, :, :2] / h[:, :, 2:]


def correction(X, basis, W, K, xy, wt, yaw, e, seed, radius):
    """Robust Gauss-Newton update with one vote per 8-degree sector.

    Accumulate the 3x3 normal matrix at each landmark before lifting it into
    expression space. This avoids a frames x 729 x 2 x 383 dense Jacobian.
    """
    Z = X @ W[:, :3, :3].transpose(0, 2, 1) + W[:, None, :3, 3]
    if np.any(Z[:, :, 2] <= 0):
        raise ValueError("Head lies behind a study camera")
    uv = Z[:, :, :2] / Z[:, :, 2:]
    err = uv * K[:, None, 0, 0, None] + K[:, None, :2, 2] - xy
    J = W[:, None, :2, :3] - uv[:, :, :, None] * W[:, None, 2:3, :3]
    J *= (K[0, 0, 0] / Z[:, :, 2])[:, :, None, None]
    _, ids, count = np.unique(np.round(yaw / 8), return_inverse=True, return_counts=True)
    coeff = wt / count[ids, None] / np.sqrt(1.0 + np.sum(err**2, -1) / radius**2)
    H = np.einsum("nq,nqaj,nqak->qjk", coeff, J, J, optimize=True)
    r = np.einsum("nq,nqaj,nqa->qj", coeff, J, err, optimize=True)
    A = basis.reshape(383, -1)
    hess = (basis.transpose(1, 0, 2) @ H).transpose(1, 0, 2).reshape(383, -1) @ A.T
    grad = A @ r.ravel()
    diag = np.repeat([45.0, 28.0, 160.0], [200, 150, 33])
    return np.linalg.solve(hess + np.diag(diag), -grad - (e - seed) * diag)

def solve(X, basis, rigid, M, K, xy, sigma, margins, keys, gmr, role):
    from scipy.optimize import least_squares

    score = 1.0 / (1 + np.maximum(sigma / 3.0, 0)**2)
    score *= np.where(X[:, 1] > 128, 0.0, np.where(X[:, 2] < -25, 1.0, 0.1))[None]
    w = rigid / np.maximum(1.0, sigma)**1.25 * (sigma < 8.5)
    P = np.stack([oriented(X, points, cam, wt) for points, cam, wt in zip(xy, K, w, strict=True)])
    train = admitted(angles(P)[0], margins, role)

    def pose(e):
        return X + (e @ basis.reshape(383, -1)).reshape(-1, 3)

    # The conservative preliminary mask only partitions the study. Should a
    # refined view cross a held boundary, restart *all* updates without it.
    for _ in range(4):
        idx = np.flatnonzero(train)
        take = train[keys] & (keys % 8 == 0)
        if len(idx) < 25 or take.sum() < 4:
            raise ValueError("Too few distinct, contained training views")
        seed = np.median(gmr[take].astype(float), 0)
        if not np.isfinite(seed).all():
            raise ValueError("Invalid GMR prior in study")
        anchor = (rigid > 0.1) & (score[idx].mean(0) > 0.1)
        u = coordinates(M[idx], P[idx])
        fit = idx[::2]
        weight = np.sqrt(score[fit][:, anchor] * (0.25 + 0.75 * rigid[anchor])[None])
        e = seed.copy()
        for i in range(8):
            points = pose(e)

            def residual(x):
                uv = project(world(M[fit], x), points[anchor], K[fit])
                return ((uv - xy[fit][:, anchor]) * weight[..., None]).ravel()

            u = least_squares(residual, u, loss="soft_l1", f_scale=4, x_scale="jac", max_nfev=25).x
            W = world(M, u)
            yaw, elev = angles(W)
            if i < 7:
                de = correction(points, basis, W[idx], K[idx], xy[idx], score[idx],
                                yaw[idx], e, seed, max(3, 8 - i))
                e = np.clip(e + 0.85 * de, -3.48, 3.48)
        hit = train & (withheld(yaw, 0.2) | (np.abs(yaw) > 55))
        if not hit.any():
            break
        train[hit] = False
    else:
        raise ValueError("Unstable held-angle split")
    if np.min(yaw[train]) > -10 or np.max(yaw[train]) < 10 or u[6] <= 0:
        raise ValueError("Missing two-sided expression coverage")
    error = np.linalg.norm(project(W, pose(e), K) - xy, axis=2)
    score = np.nanmedian(np.where(score > 0.23, error, np.nan), axis=1)
    if not np.isfinite(score).all() or np.median(score[train]) > 6:
        raise ValueError(f"Poorly registered expression sweep ({np.median(score[train]):.2f} px)")
    return W, e, yaw, elev, train, score


def gaze(rig, rgb, W, K, xy, train, yaw, workers):
    from .iris_pose import gaze_seed
    from .measure_contours import organ

    def measure(i):
        pair = [organ(rgb[i], xy[i], k) for k in range(2)]
        return tuple(np.stack([p[key] for p in pair]) for key in (1, 2, 4))

    idx = np.flatnonzero(train & (np.abs(yaw) < 12))
    if len(idx) < 3:
        raise ValueError("Study needs near-frontal iris evidence")
    with ThreadPoolExecutor(workers) as pool:
        quality, centers, confidence = map(np.stack, zip(*pool.map(measure, idx), strict=True))
    g, _, support = gaze_seed(rig, W[idx], K[idx], centers, confidence, closed=quality[:, :, 2] > 0)
    good = (support > 0.4) & np.isfinite(g).all(1)
    if good.sum() < 3:
        raise ValueError("Insufficient supported iris observations")
    return np.median(g[good], 0)


def register(root, folder, receipt, workers):
    import cv2
    from .parent_pose import load_track
    from .precision import sensor_sigmas
    from .prediction import capture_offsets
    from ..volumetric.base_rig import OfficialGNMRig
    from ..volumetric.context import AssetContext

    cv2.setNumThreads(1)
    ctx = AssetContext.from_json(root / "actor.json")
    rig = OfficialGNMRig(ctx, device="cpu")
    with np.load(folder / "tracked.npz") as t:
        xy, margins = t["xy"], t["margins"]
    with np.load(folder / "stereo.npz") as s:
        M, K = cameras(s, len(xy))
    with np.load(folder / "glr.npz") as a:
        lm, targets, sigma = a["lm"], a["xy"].astype(float), a["sigma"].astype(float)
    sigma = sensor_sigmas(targets, sigma, size=(720, 960))
    with np.load(folder / "gmr.npz") as b:
        keys, prior = b["keyframes"], b["gmr"]
    with np.load(ctx.subject) as subject:
        full = subject["basis"]
    # Landmarks and priors both see a resting face displaced from the mesh.
    X = rig.V_rest_np[lm] + capture_offsets(root / "capture", rig.V_rest_np, full)[-1]
    basis = full[:, lm].astype(float)
    prior = prior - load_track(root / "capture/tracks", "stereo4")[2]
    rigid = 1 / np.sqrt(1 + (np.linalg.norm(basis, axis=(0, 2)) / 4)**2)
    if "eyelid_keepabove" not in rig.G or rig.G["eyelid_keepabove"][lm].sum() != 76:
        raise ValueError("Expected 76 GNM v4 eyelid landmarks")
    for key in ("tongue", "upper_teeth_and_gums", "lower_teeth_and_gums", "eye_interiors",
                "eyelid_keepabove", "ears", "lower_lip", "upper_lip"):
        if key in rig.G:
            rigid[rig.G[key][lm]] = 0
    rigid[X[:, 1] > 130] = 0
    W, e, yaw, elev, train, score = solve(X, basis, rigid, M, K, targets, sigma,
                                         margins, keys, prior, folder.name)
    rgb = np.load(folder / "raw.npy", "r")
    g = gaze(rig, rgb, W, K, xy, train, yaw, workers)
    print(folder.name, "admitted", train.sum(), "withheld", (~train).sum(), "gaze", g,
          "median GLR error px (fit, held)", np.median(score[train]), np.median(score[~train]), flush=True)
    np.savez(folder / "registration.npz", f=np.arange(len(xy)), W=W, K=K, xy=xy,
             e=e.astype("f"), g=g, yaw=yaw, elev=elev, train=train, hold=~train, score=score,
             source_sha256=receipt["sha256"][folder.name], rest_sha256=receipt["rest_sha256"])

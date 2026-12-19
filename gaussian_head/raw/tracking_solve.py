"""Calibrate dynamic poses directly from detected landmarks, neutral rig and camera scale.

The first pass solves constrained per-frame Gauss-Newton in the dual system.
The second fits a stabilised sequence with dense skin correspondences, narrow
eyelid gap targets and independent expression and camera acceleration priors.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..volumetric.base_rig import rodrigues as rotvec
from .geometry import project
from .tracking import frames, segments

MP = np.array(
    [
        127,
        234,
        93,
        132,
        58,
        172,
        150,
        176,
        152,
        400,
        379,
        397,
        288,
        361,
        323,
        454,
        356,
        70,
        63,
        105,
        66,
        107,
        336,
        296,
        334,
        293,
        300,
        168,
        197,
        5,
        1,
        98,
        97,
        2,
        326,
        327,
        33,
        160,
        158,
        133,
        153,
        144,
        362,
        385,
        387,
        263,
        373,
        380,
        61,
        40,
        37,
        0,
        267,
        270,
        291,
        321,
        314,
        17,
        84,
        91,
        78,
        81,
        13,
        311,
        308,
        402,
        14,
        178,
    ]
)


def fp(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def cpu(x):
    return x.detach().cpu().numpy()


class Subject:
    def __init__(self, data):
        with np.load(data["subject"], allow_pickle=False) as file:
            self.v, self.basis = fp(file["v"]), fp(file["basis"])
        if (
            self.v.shape != (len(self.v), 3)
            or self.basis.shape != (383, len(self.v), 3)
            or not np.isfinite(self.v).all()
            or not np.isfinite(self.basis).all()
        ):
            raise ValueError("Expected a finite neutral mesh with a 383-mode expression basis")
        anchors = np.loadtxt(data["landmarks"])
        if anchors.shape != (68, 6) or not np.isfinite(anchors).all():
            raise ValueError("Expected 68 barycentric landmarks, three vertex and weight pairs each")
        self.idx = anchors[:, ::2].astype(np.int32)
        self.w = fp(anchors[:, 1::2])
        if (
            self.idx.min() < 0
            or self.idx.max() >= len(self.v)
            or not np.array_equal(anchors[:, ::2], self.idx)
            # Each of the three official text weights is rounded to .001.
            or not np.allclose(self.w.sum(1), 1.0, atol=0.0015)
        ):
            raise ValueError("Invalid landmark vertex index or barycentric weights")
        with np.load(data["gnm_model"], allow_pickle=False) as f:
            self.group = dict(zip(f["vertex_group_names"], f["vertex_groups"] > 0.5, strict=True))
        if self.group["skin_exterior"].shape != (len(self.v),):
            raise ValueError("Subject and GNM topology disagree")
        with np.load(data["scene_npz"], allow_pickle=False) as f:
            K = f["K"]
        self.K = fp(K[0] if K.ndim == 3 else K)
        k = self.K
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or k[0, 0] <= 0
            or not np.allclose(k, [[k[0, 0], 0, 360], [0, k[0, 0], 360], [0, 0, 1]], atol=0.001)
        ):
            raise ValueError("Expected centered SIMPLE_PINHOLE calibration for 720px frames")
        self.lm = self.landmarks(self.v)
        self.beta = self.landmarks(self.basis)

    def landmarks(self, vertices):
        return (vertices[..., self.idx, :] * self.w[..., None]).sum(-2)


def mouth(img, p):
    import cv2 as cv

    inner = np.int32(
        p[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]]
    )
    gap = p[14, 1] - p[13, 1]
    floor = confidence = 0.0
    if gap > 21:
        x, y, w, h = cv.boundingRect(inner)
        x = max(0, x)
        y = max(0, y)
        a = img[y : y + h, x : x + w].astype("f4")
        if a.size:
            mask = np.zeros(a.shape[:2], "u1")
            cv.fillPoly(mask, [inner - np.int32([x, y])], 1)
            r, g, b = a.transpose(2, 0, 1)
            ok = (
                (r - g > 29)
                & (r > 61)
                & (r < 192)
                & (g < 124)
                & (b - g > -10)
                & (cv.erode(mask, np.ones((9, 9), "u1")) > 0)
            )
            row, _col = np.where(ok)
            if len(row) > 45:
                floor = y + np.percentile(row, 68)
                confidence = np.clip(len(row) / (0.18 * gap * gap), 0.0, 1.0)
    pupil = []
    for m, top, bt in [(468, 159, 145), (473, 386, 374)]:
        _u, _v = p[m]
        rad = np.linalg.norm(p[m + 1 : m + 5] - p[m], axis=-1).mean()
        if p[bt, 1] - p[top, 1] < 1.3 * rad:
            continue
        a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        xy = np.stack((np.cos(a), np.sin(a)), 1)
        r = np.linspace(0.05, 1.15, 42)
        grey = cv.remap(
            img,
            fp(p[m] + rad * r[:, None, None] * xy[None]),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).mean(2)
        grad = np.gradient(gaussian_filter1d(grey, 1.3, axis=0), axis=0)
        valid = (r > 0.24) & (r < 0.72)
        edge = r[valid][grad[valid].argmax(0)]
        if np.median(grad[valid].max(0)) > 1.2:
            pupil.append(np.median(edge))
    return floor, confidence, np.median(pupil) if pupil else 0


def solve_anchor(points, target, K):
    import cv2 as cv

    ok, r, t = cv.solvePnP(
        points.astype(float), target.astype(float), K.astype(float), None, flags=cv.SOLVEPNP_SQPNP
    )
    if not ok or not np.isfinite(np.r_[r, t]).all() or t[2, 0] <= 0:
        raise ValueError("Could not register the neutral first frames")
    return r, t


def batch(w):
    matrices = np.broadcast_to(np.eye(4), (len(w), 4, 4)).copy()
    matrices[:, :3, :3] = Rotation.from_rotvec(w[:, :3]).as_matrix()
    matrices[:, :3, 3] = w[:, 3:]
    return matrices


def warm_start(data, subject, rows, xy, sd):
    source = data["dynamic_raw"]
    table = None if isinstance(source, list) else frames(source, rows[-1][1])
    anchor = np.r_[27:36, 36, 39, 42, 45, 48, 54, 8]
    init = []
    targets = []
    optic = []
    v, B, group = subject.v, subject.basis, subject.group
    L = subject.lm.astype(float)
    K = subject.K
    for k, (a, b) in enumerate(rows[1:], 1):
        pts = xy[a:b]
        image = frames(source[k], b - a) if table is None else table[a:b]
        optic.extend(mouth(img, p) for img, p in zip(image, pts, strict=True))
        target = np.median(pts[:3], 0)[MP].astype(float)
        r, t = solve_anchor(L[anchor], target[anchor], K)
        pos = np.tile(np.r_[r.ravel(), t.ravel()], (b - a, 1))
        init.append(pos)
        bias = target - project(L, batch(pos[:1])[0], K)
        targets.append(pts[:, MP].astype(float) - bias)
    target = np.vstack(targets)
    init = np.vstack(init)
    N = len(init)
    cut = rows[1][0]
    src = xy[cut:]
    dev = sd[cut:]
    optical = np.asarray(optic)
    beta = subject.beta
    tongue = np.flatnonzero(group["tongue"])
    tip = tongue[np.argsort(v[tongue, 2])[:30]]
    base = np.vstack([L, v[tip].mean(0)])
    beta = np.concatenate([beta, B[:, tip].mean(1, keepdims=True)], 1)
    J = beta.transpose(1, 2, 0).astype(float)
    wt = np.ones((69, 2)) * 0.52
    wt[:17] = 0.0
    wt[8] = [0.44, 1.34]
    wt[17:27] = [0.46, 0.86]
    wt[27:31] = 1.7
    wt[36:48] = [0.86, 2.0]
    wt[[36, 39, 42, 45]] = 1.8
    wt[48:60] = [0.76, 1.24]
    wt[[48, 54]] = 1.75
    wt[60:68] = [0.89, 1.75]
    wt[[62, 66]] = 2.3
    wt[68] = [0.0, 0.52]
    weight = np.tile(wt, (N, 1, 1))
    weight[:, :68] /= np.sqrt(1 + (dev[:, MP, None] / 3.0) ** 2)
    weight[rows[-1][0] - cut :, 8] *= 0.34
    target = np.concatenate([target, np.stack([src[:, 13, 0], optical[:, 0]], -1)[:, None]], 1)
    weight[:, 68, 1] = optical[:, 1] * 0.49
    target[:, 68, 1] = np.where(optical[:, 1] > 0.01, target[:, 68, 1], 0.0)
    par = np.zeros((N, 383))
    cfg = init.copy()
    # Treat translations and small rotations as nuisance variables. Ridge applies
    # in units of the expected physical perturbation for each column.
    pc = np.r_[0.036, 0.046, 0.022, 3.1, 4.0, 25.0]
    eye = np.eye(138)
    for it in range(7):
        M = batch(cfg)
        pred = base + (par @ beta.reshape(383, -1)).reshape(N, -1, 3)
        r0 = M[:, :3, :3]
        Y = pred @ r0.transpose(0, 2, 1)
        X = Y + cfg[:, None, 3:]
        f = float(K[0, 0])
        px = f / X[:, :, 2:]
        xy = X[:, :, :2] * px + 360
        diff = target - xy
        ar = np.zeros((N, 69, 2, 3))
        ar[:, :, :, :2] = np.eye(2)
        ar[:, :, :, 2] = (360 - xy) / f
        ar *= px[:, :, :, None]
        pose = np.concatenate([np.cross(Y[:, :, None, :], ar), ar], 3) * pc
        # Solve the Schur dual of the same augmented least-squares objective.
        for i in range(0, N, 48):
            z = slice(i, i + 48)
            robust = np.sqrt(1.0 + (diff[z] / (22 if it < 2 else 10)) ** 2)
            w = weight[z] / robust * (init[z, 5:6, None] - 83.0) / f
            A = np.concatenate([(ar[z] @ r0[z, None]) @ J, pose[z]], -1) * w[:, :, :, None]
            A = A.reshape(len(A), 138, 389)
            old = np.c_[par[z], (cfg[z] - init[z]) / pc]
            rhs = (diff[z] * w).reshape(len(A), 138, 1) + A @ old[..., None]
            # Detect active bounds and re-solve all remaining columns rather
            # than letting saturated jaw modes masquerade as head translation.
            lam = 1.7 if it < 2 else 0.57
            fixed = np.zeros_like(old)
            for j in range(4):
                G = A @ A.transpose(0, 2, 1) + lam * eye
                x = (A.transpose(0, 2, 1) @ np.linalg.solve(G, rhs))[..., 0] + fixed
                mask = abs(x) > 3.000001
                mask[:, 383:] = False
                if not mask.any():
                    break
                d = np.where(mask, 3.0 * np.sign(x), 0.0)
                rhs -= A @ d[..., None]
                fixed += d
                A *= ~mask[:, None, :]
            rate = 0.84 if it < 4 else 0.66
            par[z] += rate * (np.clip(x[:, :383], -3.0, 3.0) - par[z])
            cfg[z] += rate * (init[z] + x[:, 383:] * pc - cfg[z])
    # Constrain the radial pupil parameter with a single projected pupil/iris
    # ratio. Missing/closed observations regress to the zero prior.
    radius = optical[:, 2]
    par[:, -1] = np.where(radius > 0, np.clip((radius - 0.5) * 5.1, -1.2, 1.2), 0.0)

    return fp(batch(cfg)), fp(par)


def track(data, subject, xy, sd, device, steps):
    import cv2

    def T(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    rows = segments(data)
    N = len(xy)
    if (
        xy.shape != (rows[-1][1], 478, 2)
        or sd.shape != xy.shape[:2]
        or not np.isfinite(xy).all()
        or not np.isfinite(sd).all()
    ):
        raise ValueError("Detection shapes or frame counts disagree with take ranges")
    cuts = [slice(a, b) for a, b in rows]
    start = np.array([a for a, _ in rows])
    prior_w, prior_e = warm_start(data, subject, rows, xy, sd)
    W = np.tile(np.eye(4), (N, 1, 1))
    W[start[1] :] = prior_w
    K = subject.K
    f = float(K[0, 0])
    V, B, G = subject.v, subject.basis, subject.group
    lm0 = subject.lm
    a = np.r_[8, 27:36, 36, 39, 42, 45, 48, 54]
    r, t = solve_anchor(lm0[a], np.median(xy[:4, MP[a]], 0), K)
    W[: start[1], :3, :3] = cv2.Rodrigues(r)[0]
    W[: start[1], :3, 3] = t.ravel()
    seed = np.zeros((N, 383))
    seed[start[1] :] = prior_e
    # Establish per-take resting landmark offsets. Select additional visible skin landmarks by
    # reprojection, keeping a separate basis map for each camera, including dense rim points.
    pairs = [(37, 41), (38, 40), (43, 47), (44, 46)]
    gap_ref = lm0[[b for a, b in pairs], 1] - lm0[[a for a, b in pairs], 1]
    skin = np.flatnonzero(G["skin_exterior"] & (V[:, 2] < -49))
    dense = np.array(
        [
            7,
            33,
            246,
            161,
            159,
            157,
            173,
            133,
            155,
            154,
            153,
            145,
            144,
            163,
            362,
            398,
            384,
            386,
            388,
            466,
            263,
            249,
            390,
            373,
            374,
            380,
            381,
            382,
            78,
            191,
            80,
            81,
            82,
            13,
            312,
            311,
            310,
            415,
            308,
            324,
            318,
            402,
            317,
            14,
            87,
            178,
            88,
            95,
            61,
            146,
            91,
            181,
            84,
            17,
            314,
            405,
            321,
            375,
            291,
            185,
            40,
            39,
            37,
            0,
            267,
            269,
            270,
            409,
            10,
            151,
            9,
            8,
            168,
            6,
            197,
            195,
            5,
            4,
            1,
            2,
            98,
            327,
            129,
            358,
            50,
            280,
            101,
            330,
            116,
            345,
            117,
            346,
            205,
            425,
            207,
            427,
            123,
            352,
            187,
            411,
            147,
            376,
            210,
            430,
            152,
            199,
            18,
            32,
            262,
            55,
            285,
            107,
            336,
            105,
            334,
            70,
            300,
            52,
            282,
            46,
            276,
        ]
    )
    ids = np.r_[MP, dense]
    p0 = []
    betas = []
    targets = []
    weights = []
    gaps = []
    looks = []
    for sl in cuts:
        j = sl.start
        init = np.median(xy[j : j + 4], 0)
        uv = project(V[skin], W[j], K)
        dist, match = cKDTree(uv).query(init[dense], 4)
        vtx = skin[match]
        wt = np.exp(-0.5 * ((dist - dist[:, :1]) / 2) ** 2)
        wt = fp(wt / wt.sum(1, keepdims=True))
        pts = np.r_[lm0, (V[vtx] * wt[:, :, None]).sum(1)]
        basis = np.concatenate([subject.beta, (B[:, vtx] * wt[None, :, :, None]).sum(2)], 1)
        p0.append(pts)
        betas.append(basis.reshape(383, -1))
        rest = project(pts, W[j], K)
        target = xy[sl][:, ids] - init[ids] + rest
        w = np.ones_like(target) * 0.45
        w[:, :17] = 0
        w[:, 8] = [0.35, 1.0]
        w[:, 17:27] = [0.6, 1.0]
        w[:, 27:36] = 1.2
        w[:, 36:48] = [0.6, 1.15]
        w[:, [36, 39, 42, 45]] = 0.82
        w[:, 48:68] = [0.83, 1.23]
        w[:, [48, 54, 62, 66]] = 1.7
        w[:, 68 : 68 + 69] = [0.22, 0.37]
        w[:, 68 + 69 :] *= np.clip(1 - dist[69:, :1] / 19, 0.05, 1)
        w /= np.sqrt(1 + (sd[sl][:, ids, None] / 3) ** 2)
        d = np.array([xy[sl, MP[b], 1] - xy[sl, MP[a], 1] for a, b in pairs]).T
        frac = np.clip((d - 0.65) / (np.maximum(np.median(d[:4], 0) - 0.65, 0.1)), 0, 2)
        g = gap_ref * frac
        # Closed anatomical margins meet, while effort may move the whole line vertically.
        for m, (a, b) in enumerate(pairs):
            dy = (g[:, m] * f / (W[sl, 2, 3] - 89) - (target[:, b, 1] - target[:, a, 1])) * 0.5
            target[:, a, 1] -= dy
            target[:, b, 1] += dy
        gaps.append(g)
        targets.append(target)
        weights.append(w * (W[j, 2, 3] - 90) / f)
        # Relative binocular displacement from the canthal midpoints removes common head translation.
        delta = []
        for side, (l, h, u) in enumerate([(33, 133, 468), (362, 263, 473)]):
            offset = xy[sl, u] - (xy[sl, l] + xy[sl, h]) * 0.5
            delta.append((offset - np.median(offset[:4], 0)) * (W[sl, 2, 3:4] - 90) / f)
        look = np.mean(delta, 0)
        look[:, 1] *= 0.75
        look = np.arcsin(np.clip(look / 11.8, -0.85, 0.85)) * 180 / np.pi
        look *= np.clip((frac.mean(1, keepdims=True) - 0.23) * 2.5, 0, 1)
        looks.append(gaussian_filter1d(look, 0.78, axis=0))
    base = T(np.stack(p0))
    mat = T(np.stack(betas))
    target = T(np.concatenate(targets))
    weights = T(np.concatenate(weights))
    gaps = T(np.concatenate(gaps))
    e = T(seed).requires_grad_()
    P = T(W[:, :3])
    off = torch.zeros(N, 6, device=device, requires_grad=True)
    scale = T([0.022, 0.025, 0.008, 1.9, 1.9, 14])
    mask = T(~np.isin(np.arange(1, N - 1), np.r_[start[1:], start[1:] - 1]))[:, None]

    def curvature(x):
        return (mask * (x[2:] + x[:-2] - 2 * x[1:-1])).square().sum()

    def evaluate():
        xyz = torch.cat([base[k] + (e[s] @ mat[k]).reshape(-1, len(ids), 3) for k, s in enumerate(cuts)])
        d = off * scale
        R = rotvec(d[:, :3]) @ P[:, :, :3]
        t = P[:, :, 3] + d[:, 3:]
        p = xyz @ R.transpose(1, 2) + t[:, None]
        uv = p[:, :, :2] * (f / p[:, :, 2:]) + 360
        return uv, xyz, torch.cat([R, t[:, :, None]], -1)

    opt = torch.optim.Adam(
        [{"params": [e], "lr": 0.085}, {"params": [off], "lr": 0.055}], fused=(device == "cuda")
    )
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        if it in (180, 320, 390):
            for g in opt.param_groups:
                g["lr"] *= 0.32
        uv, xyz, w = evaluate()
        gap = xyz[:, [41, 40, 47, 46], 1] - xyz[:, [37, 38, 43, 44], 1]
        residual = (uv - target) * weights
        objective = (18 * ((1 + residual.square() / 9).sqrt() - 1)).sum() + 3.7 * (gap - gaps).square().sum()
        objective += (
            0.135 * e.square().sum() + 0.65 * curvature(e) + 1.45 * off.square().sum() + 3 * curvature(off)
        )
        # Retain tongue evidence independently of skin landmarks.
        objective += 0.35 * (e[:, 350:] - T(seed[:, 350:])).square().sum()
        objective.backward()
        opt.step()
        with torch.no_grad():
            e.clamp_(-3, 3)
        if it % 100 == 0:
            print("tracking", it, objective.item() / N, flush=True)
    uv, xyz, w = evaluate()
    W[:, :3] = cpu(w)
    look = fp(np.concatenate(looks))
    E = cpu(e)
    err = np.linalg.norm(cpu(uv - target), axis=2)

    if not np.isfinite(E).all() or not np.isfinite(err).all() or not np.isfinite(look).all():
        raise ValueError("Unstable dynamic pose solve")
    for k, sl in enumerate(cuts, 1):
        print("take", k, "median/p95 lid+lip pixels", np.percentile(err[sl, 36:68], [50, 95]), flush=True)
    return {"e": E, "W": fp(W), "look": look, "K": K, "uv": cpu(uv), "target": cpu(target), "gaps": cpu(gaps)}


def solve(data, out, device, workers, mode="solve"):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(workers)
    subject = Subject(data)
    with np.load(out / "features.npz", allow_pickle=False) as f:
        xy, sd = f["xy"], f["sd"]
    if mode != "held":
        result = track(data, subject, xy, sd, device, 420)
        np.savez(out / "aligned.npz", **result)
    if mode != "dynamic":
        from .tracking_held import register

        with np.load(out / "aligned.npz", allow_pickle=False) as file:
            register(data, subject, out, dict(file), xy)

# SPDX-License-Identifier: MIT
"""Calibrate the visible skin response and coarse oral radiance in material coordinates."""

import cv2 as cv
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from ...volumetric.optics import material_radiance
from ..geometry import project
from ..tracking import Landmarks
from .exposure import expose
from .geometry import T


def step(x):
    y = np.clip(x, 0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def filter_contrast(rgb, span):
    luma = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("f") / 255.0
    log = np.log(np.maximum(luma, 0.065))
    narrow = cv.GaussianBlur(log, (0, 0), max(0.46, span * 0.0037))
    medium = cv.GaussianBlur(log, (0, 0), span * 0.016)
    wide = cv.GaussianBlur(log, (0, 0), span * 0.046)
    return narrow - 0.18 * medium - 0.82 * wide


def sample(img, p):
    p = np.asarray(p, dtype="f")
    # OpenCV constrains each dimension to 32766 even when using floating maps.
    maps = np.array_split(p, max(1, (len(p) + 29999) // 30000))
    return np.concatenate(
        [
            cv.remap(
                img, z.reshape(-1, 1, 2), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
            ).reshape(-1)
            for z in maps
        ]
    )


def weights(query, landmarks, confidence, ref):
    """Local affine transport under registration uncertainty."""
    a = landmarks - landmarks.mean(0)
    b = ref - ref.mean(0)
    scale = np.linalg.norm(a) / np.linalg.norm(b)
    p = (query - landmarks.mean(0)) / scale
    center = a / scale
    dist, ix = cKDTree(center).query(p, k=27, workers=1)
    delta = (center[ix] - p[:, None]) / 11.0
    design = np.concatenate([np.ones((*delta.shape[:2], 1)), delta], -1)
    weight = confidence[ix] * np.exp(-0.5 * (dist / 14.0) ** 2)
    basis = design.transpose(0, 2, 1) * weight[:, None, :]
    gram = basis @ design + np.diag([1.0e-6, 0.07, 0.07])[None]
    coeff = (np.linalg.inv(gram)[:, :1, :] @ basis)[:, 0]
    coeff /= np.maximum(coeff.sum(1, keepdims=True), 1.0e-8)
    return coeff, ix, dist[:, 0]


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def outward(x, v, f, use):
    # Area-weighted mean normal of front-facing skin. Exclude lip and socket shells.
    n = np.zeros_like(v, dtype="d")
    F = f[use[f].all(1)]
    a, b, c = v[F].transpose(1, 0, 2)
    nface = np.cross(b - a, c - a)
    for index in F.T:
        np.add.at(n, index, nface)
    good = use & (np.linalg.norm(n, axis=1) > 1.0e-6)
    dist, ix = cKDTree(v[good]).query(x, k=7, workers=1)
    w = 1.0 / (dist * dist + 1.0)
    z = normalized(np.sum(normalized(n[good])[ix] * w[:, :, None], 1))
    z[z[:, 2] > 0] *= -1
    return z, dist[:, 0]


def directional(n, c, w):
    # Estimate broad illumination from current-skin radiance on normals.
    luma = np.log(np.clip(c @ np.array([0.299, 0.587, 0.114]), 0.18, 1.0))
    X = np.c_[n, np.ones(len(n))]
    w0 = w.copy()
    for _ in range(5):
        q = X.T * w
        b = np.linalg.solve(q @ X + np.diag([4.0, 4.0, 4.0, 0.1]), q @ luma)
        w = w0 / np.hypot(1.0, (X @ b - luma) / 0.11)
    return b[:3]


def tangent(normal, points, delta, W, K):
    cam = points @ W[:3, :3].T + W[:3, 3]
    uv = project(points, W, K)
    J = (K[:2][None] - uv[:, :, None] * K[2]) @ W[:3, :3] / cam[:, 2:, None]
    M = np.concatenate([J, normal[:, None, :]], 1)
    B = np.concatenate([delta, np.zeros((len(points), 1))], 1)
    return (np.linalg.pinv(M, rcond=0.06) @ B[:, :, None])[:, :, 0]


def smooth(x, values, sigma, k=28):
    y = np.empty_like(values)
    tree = cKDTree(x)
    for i in range(0, len(x), 4096):
        sl = slice(i, i + 4096)
        d, j = tree.query(x[sl], k=k, workers=1)
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum(1, keepdims=True)
        y[sl] = (w[:, None] @ values[j])[:, 0]
    return y


def gradient(x, normal, vector, unit):
    tree = cKDTree(x)
    eye = np.eye(3)
    G = []
    for i in range(0, len(x), 3072):
        sl = slice(i, i + 3072)
        d, j = tree.query(x[sl], k=45, workers=1)
        w = np.exp(-0.5 * (d / (1.0 * unit)) ** 2)
        p = x[j] - x[sl, None]
        v = vector[j] - vector[sl, None]
        z = normal[sl, :, None]
        q = p.transpose(0, 2, 1) * w[:, None, :]
        raw = (
            np.linalg.inv(q @ p + 0.50 * unit**2 * eye + 4.0 * unit**2 * (z @ z.transpose(0, 2, 1))) @ (q @ v)
        ).transpose(0, 2, 1)
        H = raw @ (eye - z @ z.transpose(0, 2, 1))
        u, s, vt = np.linalg.svd(H)
        G.append((u * np.minimum(s, 0.56)[:, None, :]) @ vt)
    return np.vstack(G)


def filter_skin(uv):
    u, v = np.abs(uv[:, 0]), uv[:, 1]
    bridge = step((20.0 - u) / 8.0) * step((v + 20.0) / 5.7) * step((30.0 - v) / 11.0)
    under = step((u - 9.0) / 11.0) * step((66.0 - u) / 11.0) * step((v + 3.0) / 8.0) * step((37.0 - v) / 14.0)
    cheek = (
        step((u - 9.0) / 13.0) * step((62.0 - u) / 12.0) * step((v - 12.0) / 14.0) * step((96.0 - v) / 23.0)
    )
    hinge = (
        step((u - 23.0) / 7.0) * step((57.0 - u) / 11.0) * step((v - 59.0) / 13.0) * step((112.0 - v) / 15.0)
    )
    return np.maximum.reduce([bridge, under, cheek, hinge]), np.maximum(bridge, under)


def no_shell(g, v, X, U):
    rim = g["eyelid_shrinkwrap"] | g["eye_sockets"]
    mouth = g["upper_lip"] | g["lower_lip"]
    d1 = cKDTree(v[rim]).query(X, workers=1)[0] / U
    d2 = cKDTree(v[mouth]).query(X, workers=1)[0] / U
    return step((d1 - 2.65) / 2.6) * step((d2 - 1.95) / 3.15)


def filtered(w, j, values):
    return (w[:, None] @ values[j])[:, 0]


def skin_frame(data, obs, t, ix, rows, ids, scale, raw):
    lm = obs["lm"][ix]
    p = project(data["x"][ids], data["W"], data["K"])
    X = project(data["vertices"][lm], data["W"], data["K"])
    target = np.median(obs["xy"][rows][:, ix], axis=0)
    uncertainty = np.median(obs["sd"][rows][:, ix], axis=0) / scale
    weight = 1.0 / (1.0 + (uncertainty / 1.6) ** 2)
    c, j, dist = weights(p / scale, X / scale, weight, target / scale)
    values = []
    for i in rows:
        xy = filtered(c, j, obs["xy"][i, ix])
        values.append(sample(filter_contrast(raw[i], scale * 100.0), xy))
    med = np.median(values, axis=0)
    mad = np.median(np.abs(values - med), axis=0)
    native = sample(filter_contrast(t, scale * 100.0), p)
    if np.isin(rows, obs["peak"]).all():
        # Allow a persistent dark crease to roll slightly during compression.
        mad *= 1.0 - 0.73 * step((-med - 0.065) / 0.195)
    return med, mad, native, dist


def vector_field(rest, target, obs, g, ids):
    lm = obs["lm"]
    ok = g["skin_exterior"][lm]
    v0 = rest["vertices"].astype("d")
    v1 = target["vertices"].astype("d")
    K = target["K"].astype("d")
    W = target["W"].astype("d")
    scale = float(obs["scale"])
    mm_per = W[2, 3] + np.median(v1[lm[ok], 2])
    unit = mm_per / K[0, 0] * scale
    xyz = target["x"][ids].astype("d")
    xyz0 = rest["x"][ids].astype("d")
    A, B = rest["W"], rest["K"]
    x0 = project(xyz0, A, B) / scale
    anchors = project(v0[lm[ok]], A, B) / scale
    uv = obs["front"][ok]
    confidence = 1.0 / (1.0 + (np.median(obs["sd"][obs["peak"]][:, ok], axis=0) / scale / 1.45) ** 2)
    c, j, dist = weights(x0, anchors, confidence, uv)
    face = filtered(c, j, uv)
    region, upper = filter_skin(face)
    normal, d = outward(xyz, v1, g["F"], g["skin_exterior"])
    support = (
        region
        * step((14.0 - dist) / 5.0)
        * step((6.0 - d / unit) / 3.6)
        * step((-normal[:, 2] - 0.18) / 0.34)
    )
    support *= no_shell(g, v1, xyz, unit) * no_shell(g, v0, xyz0, unit)
    support *= step((xyz0[:, 1] + 24.0) / 5.0)
    # Difference of two actor-relative displacements, with projection in the same camera.
    aim = np.median(obs["shift"][obs["peak"]][:, ok], axis=0) / scale
    prediction = (project(v1[lm[ok]], W, K) - project(v0[lm[ok]], W, K)) / scale
    delta = filtered(c, j, aim - prediction)

    def bound(d, n):
        return d * np.minimum(1.0, n / np.maximum(np.linalg.norm(d, axis=-1), 1.0e-6))[:, None]

    guide = tangent(normal, xyz, bound(delta, 5.0) * scale, W, K)
    correction = bound(guide, 5.3 * unit) * support[:, None]
    correction = smooth(xyz, correction, unit * 1.9, k=65)
    return {
        "ids": ids,
        "face": face,
        "confidence": support,
        "upper": upper,
        "normal": normal,
        "X": xyz,
        "unit": unit,
        "motion": correction,
    }


def pressure(obs, a, b, ref, img, geo, raw):
    """Infer residual skin motion and a bounded relief prior from visible material."""
    mid = np.median(a["vertices"][geo["upper_lip"], 0])
    lm = obs["lm"]
    ix = geo["skin_exterior"][lm]
    x, y, z = a["x"].T
    active = (
        (a["part"] == 0)
        & (z < -42.0)
        & (y > -25.0)
        & (y < 108.0)
        & (np.abs(x - mid) < 61.0)
        & (b["visibility"] > 1.0e-5)
    )
    ids = np.flatnonzero(active)
    # Restrict to genuinely supported skin before the 3D neighbourhood fits.
    p = project(a["x"][ids], a["W"], a["K"])
    lo = obs["neutral"]
    hi = obs["peak"]
    center = np.median(obs["mp"][lo][:, [33, 263]], axis=(0, 1)) + (a["K"][:2, 2] - obs["K"][:2, 2])
    uv = (p - center) / obs["scale"]
    area = filter_skin(uv)[0]
    ids = ids[area > 0.0]
    if len(ids) <= 100:
        raise ValueError("No visible skin support")
    v = vector_field(a, b, obs, geo, ids)
    src0, s0, o0, d0 = skin_frame(a, obs, ref, ix, lo[::2], ids, float(obs["scale"]), raw)
    src1, s1, o1, d1 = skin_frame(b, obs, img, ix, hi[::3], ids, float(obs["scale"]), raw)
    # Raw and actor local contrasts are compared after each skin point's material transport.
    # Sparse source observations never overwrite the existing skin reflectance.
    unc = np.hypot(s0, s1)
    residual = (src1 - src0) - (o1 - o0)
    measured = np.sign(residual) * np.maximum(0.0, np.abs(residual) - 0.48 * unc)
    trust = step((0.169 - unc) / 0.129) * step((14.0 - np.maximum(d0, d1)) / 5.0)
    support = v["confidence"] * trust
    direction = directional(v["normal"], b["color"][ids], v["confidence"])
    signal = np.clip(measured, -0.64, 0.38)
    # Use pressure valleys as a bounded normal displacement hypothesis, with a
    # weaker return for positive contrast. A single camera does not measure depth.
    valley = np.minimum(signal, 0.0) + 0.14 * np.maximum(signal, 0.0)
    shape = v["normal"] * (valley * v["unit"] * support * 1.36)[:, None]
    trough = smooth(v["X"], shape, 0.67 * v["unit"], k=28)
    v.update(contrast=signal, support=support, source1=src1, actor1=o1, light=direction, trough=trough)
    u, y = np.abs(v["face"][:, 0]), v["face"][:, 1]
    bridge = step((16.0 - u) / 6.0) * step((16.0 - y) / 10.0)
    exposure = step((-v["source1"] - 0.055) / 0.20)
    # Migrate only dermal skin, leaving the mobile margin and all ocular
    # supports intact. The intraorbital zone receives a much smaller shear.
    cap = step((y - 7.0) / 11.0) + step((8.0 - y) / 10.0) * bridge
    scale = 0.12 + 0.88 * np.minimum(cap, 1.0)
    v["motion"] *= scale[:, None]
    v["trough"] *= np.minimum(1.0, scale + 0.55)[:, None]
    # Remove dense random flecks. The supported dark component must be a
    # negative local feature in the actual squeeze, beyond optical gain.
    d = v["contrast"]
    factor = 0.26 + 0.74 * exposure
    v["contrast"] = np.minimum(d, 0.0) * factor + np.maximum(d, 0.0) * 0.32
    region = np.maximum(bridge, step((y - 4.0) / 7.0) * step((26.0 - y) / 9.0))
    residual = np.minimum(0.0, v["source1"] - v["actor1"])
    v["contrast"] = np.minimum(v["contrast"], region * residual * 0.8)
    v["contrast"] = np.maximum(v["contrast"], -0.7)
    return v


def build(v, *, motion=0.72, trough=0.79, occlusion=0.87, positive=0.06, light=0.42):
    n = v["normal"]
    X = v["X"]
    d = v["motion"] * motion + v["trough"] * trough
    G = gradient(X, n, d, v["unit"])
    B = np.eye(3) + G
    cn = normalized((np.linalg.inv(B).transpose(0, 2, 1) @ n[:, :, None])[:, :, 0])
    illum = np.clip((cn - n) @ v["light"], -0.24, 0.11)
    gain = (occlusion * np.minimum(0.0, v["contrast"]) + positive * np.maximum(0.0, v["contrast"])) * v[
        "support"
    ]
    shade = np.clip(gain + light * illum, -0.46, 0.084)
    valid = (v["confidence"] > 0.001) & (np.abs(shade) + np.linalg.norm(d, axis=-1) > 0.0002)
    return {
        "indices": v["ids"][valid].astype("int64"),
        "dx": d[valid].astype("f"),
        "gradient": G[valid].astype("f"),
        "shade": shade[valid].astype("f"),
        "periorbit": v["upper"][valid].astype("f"),
    }


def arch_sample(img, p, unit):
    # Local material cross sections in neutral eye-span coordinates.
    x = p[263] - p[33]
    x /= np.linalg.norm(x)
    T = np.stack([x, x[::-1] * [-1.0, 1.0]])
    X = np.arange(-22.0, 22.1, 0.5)
    Y = np.arange(-33.0, 33.0, 0.25)
    pos = (p[13] + p[14]) * 0.5 + unit * (np.stack(np.meshgrid(X, Y), 2) @ T)
    vis = cv.remap(img, pos[..., 0].astype("f"), pos[..., 1].astype("f"), cv.INTER_LINEAR)
    r, g, b = vis.astype("d").transpose(2, 1, 0)
    s = g - 0.73 * np.maximum(r - g, 0.0) - 0.13 * np.maximum(g - b, 0.0)
    result = []
    for i, (u, line) in enumerate(zip(X, s)):
        runs = np.flatnonzero(np.diff(np.r_[0, line > 102.0, 0])).reshape(-1, 2)
        u0 = [(a, b) for a, b in runs if b - a > 12 and Y[a] < -3.0 and b < len(Y) and Y[b] < 2.0]
        if not u0:
            continue
        a, b = max(u0, key=lambda pair: pair[1] - pair[0])
        result.append([u, Y[a], Y[b], Y[b] - Y[a], *np.median(vis[a:b, i], axis=0)])
    if len(result) < 4:
        raise ValueError("Insufficient visible upper enamel")
    return np.array(result)


def stations(raw, p, unit, rows, rgb, xy):
    source = np.vstack([arch_sample(raw[i], p[i], unit) for i in rows])
    actual = arch_sample(rgb, xy, unit)
    summaries = []

    def zone(series, x):
        keep = (np.abs(series[:, 0]) >= x) & (np.abs(series[:, 0]) < x + 4.0)
        data = series[keep]
        if len(data) < 3:
            raise ValueError("Insufficient measured maxillary coverage at station " + str(x))
        return np.r_[len(data), np.median(data[:, 1:], 0)]

    for x in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0):
        a, b = zone(source, x), zone(actual, x)
        summaries.append([x + 2, *a, *b])
    return np.array(summaries)


def profile(bundle, index):
    n = bundle["profile"][0]
    v = np.asarray(index)
    # Runtime chart is sampled over the local horizontal arch diameter.
    axis = np.linspace(-32.0, 32.0, len(n))
    return np.stack([np.interp(v, axis, r) for r in n.T], 1)


def coating(data, z, zones, *, unit):
    slot = np.flatnonzero(z["mask"])
    idx = np.searchsorted(data["idx"], slot)
    if np.any(idx >= len(data["idx"])) or not np.array_equal(data["idx"][idx], slot):
        raise ValueError("Oral support order changed")
    t = z["crown"]
    origin = z["origin"]
    tags = data["part"][idx]
    active = (tags == 9) & (t[:, 12] > 0.0)
    ids = idx[active]
    if len(ids) < 9:
        raise ValueError("Missing rigid upper arch")
    pos = t[active, :3] - origin
    rgb = t[active, 13:].astype("d")
    x, y, _ = pos.T
    py = profile(z, x)
    W, K = data["W"], data["K"]
    ctr = project(origin[None], W, K)[0]
    u = np.abs(project(t[active, :3], W, K)[:, 0] - ctr[0]) / unit
    mm = unit * ((W[2, :3] * origin).sum() + W[2, 3]) / K[0, 0]
    height = (zones[:, 4] - zones[:, 11]) * mm
    lift = np.interp(u, zones[:, 0], height).clip(0.0, 2.15)
    tint = np.interp(u, zones[:, 0], zones[:, 6] - zones[:, 13]).clip(-8.0, 20.0) / 255.0
    # Recover the same carrier's own tooth hue along its long axis. There is
    # no planar texture lookup at runtime, and no translation of a rigid tooth.
    strength = step((py[:, 1] - y + 0.35) / 5.5) * step((y - py[:, 0] + 2.35) / 1.8)
    local = pos.copy()
    local[:, 1] += strength * lift
    basis = np.array([1.55, 1.0, 1.0])
    tree = cKDTree(pos * basis)
    dist, j = tree.query(local * basis, k=9, workers=1)
    wt = 1.0 / np.maximum(dist, 0.08) ** 2
    wt /= wt.sum(1, keepdims=True)
    new = (wt[:, None] @ rgb[j])[:, 0]
    enamel = step((new[:, 1] - 0.23) / 0.32)
    gate = step((23.0 - u) / 5.0)
    target = (new - rgb) * (0.94 * strength * gate)[:, None]
    target += tint[:, None] * enamel[:, None] * gate[:, None] * np.array([0.8, 0.62, 0.31])
    target = np.clip(target, -0.08, 0.395)
    return ids, target


def swatch(rgb, p, scale):
    m = arch_sample(rgb, p, scale)
    a = p[263] - p[33]
    a /= np.linalg.norm(a)
    T = np.stack([a, a[::-1] * [-1.0, 1.0]])
    h = np.arange(0.25, 12.25, 0.5)
    x, y = m[:, :2].T
    z = np.stack([np.broadcast_to(x, (len(h), len(x))), y[None] - h[:, None]], 2)
    q = scale * (z @ T) + (p[13] + p[14]) * 0.5
    rgb = cv.remap(rgb, q.astype("f"), None, cv.INTER_LINEAR)
    stations = np.arange(3.0, 22.0, 6.0)
    if any(not np.any(np.abs(np.abs(x) - u) <= 3.0) for u in stations):
        raise ValueError("Insufficient upper-rim exposure")
    avg = [np.median(rgb[:, np.abs(np.abs(x) - u) <= 3.0], axis=1) for u in stations]
    peak = [np.median(y[np.abs(np.abs(x) - u) <= 3.0]) for u in stations]
    return np.array(avg), h, stations, np.array(peak), T


def rim(raw, p, hold, scale, rgb, xy, d):
    source = np.median(np.stack([swatch(raw[t], p[t], scale)[0] for t in hold]), axis=0)
    target, h, stations, peaks, T = swatch(rgb, xy, scale)
    # Coarse illumination only. No sensor texture, phase or sample-unique line survives.
    gain = gaussian_filter1d(source - target, 1.6, axis=1)
    gain = np.clip(gain, -10.0, 46.0) / 255.0
    mask = d["part"] == 4
    idx = np.flatnonzero(mask)
    loc = (project(d["x"][mask], d["W"], d["K"]) - (xy[13] + xy[14]) * 0.5) @ T.T / scale
    u = np.abs(loc[:, 0])
    v = np.interp(u, stations, peaks) - loc[:, 1]
    gate = step((26.0 - u) / 6.5) * step((v + 0.42) / 1.55) * step((10.0 - v) / 3.7)
    gate *= step((d["vis"][mask] - 0.00002) / 0.004)
    # Suppress heavy shadows on hidden inner lip lining and medial gingival edges.
    gate *= step((d["color"][mask, 0] - 0.12) / 0.19)
    f = RegularGridInterpolator((stations, h), gain, bounds_error=False)
    response = f(np.stack([u.clip(stations.min(), stations.max()), v.clip(h.min(), h.max())], 1))
    value = 0.72 * gate[:, None] * response
    good = np.linalg.norm(value, axis=1) > 0.001
    return d["idx"][idx[good]], value[good].astype("f")


def exposure(stage, pose, gaze, W, K, side):
    """Calibration uses only the two rest and peak exposures in subject coordinates."""

    field = stage.field(pose, gaze, W)
    x, cov, opacity, color = [v.detach().cpu().numpy() for v in field]
    geometry, light, response = stage.packet
    carrier = np.zeros((len(x), 2), dtype="f")
    carrier[stage.A.globe.cpu().numpy()] = response.cpu().numpy()
    rgb, vis = expose((x, cov, opacity, np.column_stack((color, carrier))), W, K, stage.A.eps, side)
    glow = material_radiance(T(rgb[:, :, 3:5]), T(W), T(K), geometry, light).numpy()
    image = rgb[:, :, :3] + glow + (1 - rgb[:, :, 5:]) * stage.A.bg.cpu().numpy()
    image = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    data = {
        "W": W,
        "K": K,
        "x": x.copy(),
        "visibility": vis,
        "color": color.copy(),
        "part": stage.A.part.cpu().numpy(),
    }
    return data, image


def surface(stage, report, obs, raw, landmarks):

    side = 1152
    K = report["K"].copy()
    K[:2, 2] += [(side - raw.shape[2]) / 2, (side - raw.shape[1]) / 2]
    a, rest = exposure(stage, report["neutral"], report["gaze"], report["W0"], K, side)
    b, rgb = exposure(stage, report["controls"], report["gaze"], report["W"], K, side)
    a["vertices"] = report["neutral_v"]
    b["vertices"] = report["active_v"]
    r = stage.A.r
    inputs = (obs, a, b, rest, rgb, dict(r.G, F=r.F_np), raw)
    v = pressure(*inputs)
    skin = build(v)
    skin["shade"] *= 1.0 - 0.36 * skin["periorbit"]
    del v
    xy, _ = Landmarks(landmarks).detect(rgb, (side * 0.5, side * 0.48, side * 0.605))
    high, unit, p = obs["peak"], float(obs["scale"]), obs["mp"]
    areas = stations(raw, p, unit, high, rgb, xy)
    ids = np.flatnonzero(np.isin(b["part"], [4, 5, 6, 7, 8, 9, 10, 11]))
    data = {
        "idx": ids,
        "W": report["W"],
        "K": K,
        "part": b["part"][ids],
        "x": b["x"][ids],
        "color": b["color"][ids],
        "vis": b["visibility"][ids],
    }
    with np.load(stage.ctx.calibration["oral_field"], allow_pickle=False) as z:
        ix, enamel = coating(data, z, areas, unit=unit)
    active, wet = rim(raw, p, high, unit, rgb, xy, data)
    mouth = {"indices": np.r_[ids[ix], active], "change": np.vstack([enamel, wet]).astype("f")}
    return {**{"skin_" + k: val for k, val in skin.items()}, **{"oral_" + k: val for k, val in mouth.items()}}

"""Extract visible eye/lip contours, highlights and local tissue motion from calibrated captures.

All pixel searches operate on original-resolution RGB. Low-confidence iris and glint
observations stay NaN with zero weight while genuine eyelid contacts have zero aperture.
"""

import itertools

import cv2 as cv
import numpy as np

from .measure import read_rgb
from .framing import PORTRAIT_FROM_PROXY, sensor_intrinsics

LIDS = (
    ([33, 246, 161, 160, 159, 158, 157, 173, 133], [33, 7, 163, 144, 145, 153, 154, 155, 133]),
    ([362, 398, 384, 385, 386, 387, 388, 466, 263], [362, 382, 381, 380, 374, 373, 390, 249, 263]),
)
MOUTH = (
    [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
)


def box(p, i):
    if i < 2:
        a, b = p[[33, 133] if i == 0 else [362, 263]]
        center = (a + b) * 0.5
        span = np.linalg.norm(a - b)
        scale = max(span, 12.0) / 88.0
        return center, scale, (128, 96)
    a, b = p[[61, 291]]
    center = (a + b + p[13] + p[14]) * 0.25
    scale = max(np.linalg.norm(a - b), (p[14, 1] - p[13, 1]) * 1.06, 12.0) / 128.0
    return center, scale, (176, 176)


def crop(rgb, p, i):
    c, s, size = box(p, i)
    off = c - np.array(size) * 0.5 * s
    im = cv.warpAffine(
        rgb, np.array([[s, 0, off[0]], [0, s, off[1]]]), size, flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
    )
    return im, (p - off) / s, s, off


# Search corridors use original tracking only to find the organ. Both sides of
# each visible opening are re-estimated from the pixels on separate scan lines.
X = np.arange(28, 101, 4)
MX = np.arange(40, 137, 4)


def pairs(q, indices, x):
    u, l = q[np.array(indices)]

    def interp(curve):
        pts = curve[np.argsort(curve[:, 0])]
        return np.interp(x, *pts.T)

    return np.array([interp(u), interp(l)])


def curve(score, prior, sigma, regularity=1.0):
    """Viterbi path in y; increments relative to local tangent, not horizontal."""
    y = np.arange(len(score))[:, None]
    val = score - 0.5 * ((y - prior) / sigma) ** 2
    # Smoothness in the moving, approximately perspective-correct coordinate.
    origin = np.rint(prior).astype(int)
    offsets = np.arange(-17, 18)
    h = origin[:, None] + offsets
    data = val[h.clip(0, len(score) - 1), np.arange(len(prior))[:, None]]
    cost = regularity * ((offsets[:, None] - offsets) * 0.39) ** 2
    choices = []
    prev = data[0]
    for row in data[1:]:
        table = prev[None, :] - cost
        j = np.argmax(table, axis=1)
        prev = row + table[np.arange(len(j)), j]
        choices.append(j)
    j = np.argmax(prev)
    path = [j]
    for choices_at_pixel in reversed(choices):
        j = choices_at_pixel[j]
        path.append(j)
    peak = origin + offsets[path[::-1]]
    # Subpixel parabola over emission likelihood (bounded).
    peak = np.clip(peak, 1, len(score) - 2)
    a, b, c = val[peak[None] + np.arange(-1, 2)[:, None], np.arange(len(peak))]
    delta = np.clip(0.5 * (a - c) / np.minimum(a + c - 2 * b, -0.1), -0.5, 0.5)
    return cv.GaussianBlur((peak + delta)[None], (3, 1), 0.65)[0]


def across(a, k=3):
    return np.roll(a, -k, axis=0) - np.roll(a, k, axis=0)


def at(a, y):
    return a[np.rint(y).astype(int).clip(0, len(a) - 1), np.arange(a.shape[1])]


def observe_eye(im, q, side):
    prior = pairs(q, LIDS[side], X)
    r, _g, b = cv.GaussianBlur(im.astype("f"), (7, 5), 1.55, sigmaY=0.95).transpose(2, 0, 1)[:, :, X]
    # Lash roots give a strong negative red-channel step. Blue catches the
    # lower edge of neutral sclera and positive red recovers iris over lid.
    cr = r - b
    y = np.arange(len(im))[:, None]
    low = np.clip((94 - r) / 65, 0, 1)
    lash = np.clip(-across(r, 3) / 85, 0, 1.7)
    top = 1.45 * lash + 2.05 * np.roll(low, -2, axis=0) + 0.45 * np.clip(-across(cr, 3) / 40, 0, 1.5)
    lower = 2.2 * np.clip(across(r, 3) / 99, -0.2, 1.5) + 2.4 * np.clip(across(cr, 4) / 42, -0.2, 1.25)
    below = np.clip((np.roll(cr, -4, axis=0) - 36) / 27, 0, 1)
    lower += 0.8 * below
    u = curve(top, prior[0] - 1.0, 6.2)
    l = curve(lower - 0.9 * (y < u + 5), prior[1], 5.8)
    seam = curve(
        1.6 * low + 0.013 * (np.roll(r, -6, axis=0) + np.roll(r, 6, axis=0) - 2 * r), prior.mean(0), 7.0
    )
    # Opaque seam vs iris+sclera. A closed crease can have black lashes
    # several pixels deep, so measure run width and colour, not minimum luma.
    thick = ((r < 76) & (abs(y - seam) < 17)).sum(0)
    white = (((cr < 34) & (r > 95)) & (abs(y - seam) < 16)).sum(0)
    interior = (y >= u + 2) & (y <= l - 1)
    ((r < 80) & interior).sum(0)
    broad = (thick > 14) | (white > 6)
    evidence = np.mean(broad)
    # Require extended aperture support rather than one highlight or shadow.
    width = np.median((l - u)[4:-4])
    seed_width = np.median((prior[1] - prior[0])[6:13])
    core = np.median(((r[:, 5:-5] < 42) & (abs(y - prior[0, 5:-5]) < 18)).sum(0))
    closed = (
        (evidence < 0.24 and width < 15.5)
        or (width < 11 and evidence < 0.42)
        or (evidence < 0.34 and width < 14 and seed_width < 5)
    )
    partial = (core >= 5 and seed_width >= 9.0) or seed_width > 16.0
    if partial:
        closed = False
    if closed:
        u = l = seam
    else:
        u = u + np.minimum(2.0, np.maximum(0.0, l - u) * 0.14)
        l = np.maximum(l, u)
    conf = np.clip((evidence - 0.12) * 2.6, 0, 1) if not closed else np.clip(1.0 - evidence * 3.0, 0, 1)
    if evidence < 0.29 and seed_width > 8:
        conf = min(conf, 0.17)
    if seed_width > 5 and closed:
        conf = min(conf, 0.57)
    return np.stack([u, l]), np.array([evidence, width, closed, conf])


def mouth_prior(q):
    """Project the visible arcs of an open mouth without folding in the far corner."""
    prior = pairs(q, MOUTH, MX)
    # A projected corner can double back on itself during an oblique turn.
    # Interleaving the hidden section by x cuts a notch through the incisors.
    opening = np.clip((q[14, 1] - q[13, 1] - 35.0) / 18.0, 0.0, 1.0)
    if not opening:
        return prior
    for i, keys in enumerate(MOUTH):
        poly = q[keys]
        mid = len(poly) // 2
        a = poly[: mid + 1, 0].argmin()
        b = mid + poly[mid:, 0].argmax()
        if a == 0 and b == len(poly) - 1:
            continue
        line = poly[a : b + 1]
        pts = line[np.argsort(line[:, 0])]
        result = np.interp(MX, *pts.T)
        for j, direction in ((0, 1), (-1, -1)):
            # Return to the corner beyond the visible arc.
            offset = (pts[j, 0] - MX) * direction
            result += np.clip(offset / 9.0, 0, 1) * (poly[j, 1] - result)
        prior[i] += opening * (result - prior[i])
    return prior


def enamel_return(r, g, b, prior, edge):
    """Track the lip where ivory transitions to tissue on a widely opened jaw."""
    y = np.arange(len(r))[:, None]
    red, blue = r - g, b - g
    ivory = (
        np.clip((45 - red) / 22, 0, 1)
        * np.clip((g - 68) / 48, 0, 1)
        * np.clip((4 - blue) / 16, 0, 1)
    )
    active = np.clip((prior[1] - prior[0] - 39.0) / 12.0, 0, 1)
    result = []
    for k, sign in enumerate((1, -1)):
        # Demand a run of enamel near the rim. Blend into the ordinary cavity
        # detector where the tooth disappears, including a foreshortened corner.
        dist = sign * (y - prior[k])
        depth = (ivory * ((dist > -18) & (dist < 17))).sum(0)
        weight = cv.GaussianBlur(np.clip((depth - 1.25) / 3.0, 0, 1)[None], (7, 1), 1.1)[0]
        inside = np.roll(ivory, -sign * 6, axis=0)
        # Upper lip casts a shadow on the enamel. The bottom teeth occlude
        # the tongue before the red and blue channels rise back into the lip.
        if k == 0:
            score = 0.018 * (np.roll(r, 5, axis=0) - r) + 0.007 * (np.roll(g, -4, axis=0) - g)
            score -= 0.019 * across(red, 4)
        else:
            score = 0.019 * across(red, 4) + 0.045 * across(blue, 4) + 0.006 * (np.roll(r, 5, axis=0) - r)
        ridge = curve(score + 0.9 * inside - 0.72 * ivory, prior[k], 8.4, 1.25)
        result.append(edge[k] + active * weight * (ridge - edge[k]))
    return result


def observe_mouth(im, q):
    prior = mouth_prior(q)
    r, g, b = cv.GaussianBlur(im.astype("f"), (7, 5), 1.55, sigmaY=1.0).transpose(2, 0, 1)[:, :, MX]
    y = np.arange(len(r))[:, None]
    # Interior includes enamel, tongue and cavity. A red-violet lip is
    # distinguishable from teeth by chroma and from the cavity by value.
    red = r - g
    tooth = np.clip((37 - red) / 25, 0, 1) * np.clip((g - 64) / 46, 0, 1)
    cavity = np.clip((116 - r) / 56, 0, 1)
    inside = np.maximum(tooth, cavity)
    strength = np.clip(np.abs(across(r, 3)) / 112, 0, 1)
    seam = curve(
        0.018 * (np.roll(r, -6, axis=0) + np.roll(r, 6, axis=0) - 2 * r) + cavity, prior.mean(0), 6.5
    )
    top = across(inside, 4) * 2.4 + strength + np.roll(inside, -4, axis=0)
    bottom = -across(inside, 4) * 2.4 + strength + np.roll(inside, 4, axis=0)
    u = curve(top, prior[0], 6.5)
    l = curve(bottom, prior[1], 6.5)
    near = (y >= u - 2) & (y <= l + 2)
    support = ((inside > 0.48) & near).sum(0)
    width = np.median((l - u)[7:-7])
    evidence = np.mean(support > 8)
    teeth = ((red < 42) & (g > 100) & near).sum()
    shade = ((r < 80) & near).sum(0)
    cavity = np.percentile(shade, 90)
    closed = width < 11.5 and cavity < 12 and teeth < 30
    if teeth < 30 and width < 12 and np.median(prior[1] - prior[0]) < 4.2:
        closed = True
    if closed:
        u = l = seam
    else:
        l = np.maximum(l, u)
    if teeth > 75 and 10 < width < 39 and not closed:
        # A bared smile includes gingiva. Detect the shadow above the gum
        # and the red return BELOW the lower teeth, not the enamel boundary.
        score_top = 0.022 * (np.roll(r, 5, axis=0) - r) + 0.006 * (np.roll(r, -4, axis=0) - r)
        score_bot = 0.025 * across(red, 4) + 0.008 * across(r, 3)
        u = curve(score_top - 1.6 * (y > u + 1), prior[0], 4.5)
        l = curve(score_bot - 1.6 * (y < l - 1), prior[1], 4.5)
        l = np.maximum(l, u)
    if not closed and width >= 39 and teeth > 25:
        u, l = enamel_return(r, g, b, prior, (u, l))
        l = np.maximum(u, l)
    conf = (
        np.clip(max(teeth / 100.0, (width - 8.0) / 16.0, (cavity - 8.0) / 12.0), 0.12, 1.0)
        if not closed
        else np.clip((12 - width) / 4, 0.15, 1.0)
    )
    return np.stack([u, l]), np.array([evidence, width, closed, conf])


def iris(im, q, side, edge, quality):
    """Localize limbus using horizontal contrast on visible ellipse arcs.
    Return image evidence and separate highlight. A hidden iris is absent.
    """
    empty = np.full(2, np.nan)
    if quality[2] or quality[1] < 14 or quality[0] < 0.15:
        return empty, empty, 0.0, 0.0
    ix = 468 + 5 * side
    ox, oy = q[ix]
    rx = np.clip((q[ix + 1, 0] - q[ix + 3, 0]) * 0.44, 11.0, 22.0)
    ry = np.clip((q[ix + 4, 1] - q[ix + 2, 1]) * 0.46, 13.0, 22.0)
    r, g, b = cv.GaussianBlur(im.astype("f"), (5, 5), 0.95).transpose(2, 0, 1)
    # Visible aperture constraint rules out eyelid and lash edges.
    xx = np.arange(128)
    u, l = [np.interp(xx, X, row) for row in edge]
    yy = np.arange(len(r))[:, None]
    valid = (yy > u + 2) & (yy < l - 1) & (xx >= 11) & (xx <= 117)
    # Score ~19*11 candidate centers by inward/outward contrast sampling.
    # Narrow arcs near the horizontal meridian are most informative for x.
    dx = np.linspace(-9, 9, 13)
    dy = np.linspace(-10, 8, 10)
    cx, cy, rs = np.meshgrid(dx + ox, dy + oy, [0.85, 1.0, 1.12], indexing="ij")
    cx, cy, rs = [v.reshape(-1, 1) for v in (cx, cy, rs)]
    alpha = np.linspace(-1.18, 1.18, 13)
    ux = np.r_[np.cos(alpha), -np.cos(alpha)]
    uy = np.tile(np.sin(alpha), 2)
    xp = (cx + rs * rx * ux).round().astype(int).clip(4, 123)
    yp = (cy + ry * uy).round().astype(int).clip(2, 93)
    shift = np.sign(ux).astype(int) * 3
    inner = r[yp, xp - shift]
    outer = r[yp, xp + shift]
    vis = valid[yp, xp]
    diff = np.clip((outer - inner) / 96.0, -0.5, 1.2) * np.clip((104 - inner) / 44.0, 0, 1)
    arc = (vis * diff).sum(1) / (vis.sum(1) + 5.0)
    score = arc - 0.032 * (((cx[:, 0] - ox) / 7.0) ** 2 + ((cy[:, 0] - oy) / 7.0) ** 2)
    z = np.exp(32.0 * (score - score.max()))
    center = z @ np.hstack([cx, cy]) / z.sum()
    confidence = np.clip((arc.max() - 0.07) * 2.4, 0, 1) * min(1.0, quality[0] * 2.4)
    if confidence < 0.15:
        return empty, empty, 0.0, 0.0
    # Reflective spot is not an eye center. Retain separately and require
    # local contrast and blue-enriched light inside the visible iris.
    area = ((xx - center[0]) / (0.83 * rx)) ** 2 + ((yy - center[1]) / (0.88 * ry)) ** 2
    mask = (area < 1) & valid & (b - r > 2) & (g > 42)
    signal = np.clip(b - 50, 0, 190) * mask
    if signal.sum() < 160:
        return center, empty, confidence, 0.0
    p = np.unravel_index(np.argmax(signal), signal.shape)
    signal *= ((xx - p[1]) ** 2 + (yy - p[0]) ** 2) <= 64
    glint = np.array([(signal * xx).sum(), (signal * yy).sum()]) / signal.sum()
    return center, glint, confidence, min(1.0, signal.sum() / 2000.0) * confidence


def organ(rgb, p, i):
    im, q, s, off = crop(rgb, p, i)
    if i == 2:
        edge, quality = observe_mouth(im, q)
        return np.stack([np.broadcast_to(MX, edge.shape), edge], axis=-1) * s + off, quality
    edge, quality = observe_eye(im, q, i)
    pupil, highlight, pc, hc = iris(im, q, i, edge, quality)
    return (
        np.stack([np.broadcast_to(X, edge.shape), edge], axis=-1) * s + off,
        quality,
        pupil * s + off,
        highlight * s + off,
        pc,
        hc,
    )


PATCHES = {
    "browL": [70, 63, 105, 66, 107, 46, 53, 52, 65, 55],
    "browR": [300, 293, 334, 296, 336, 276, 283, 282, 295, 285],
    "cheekL": [117, 118, 119, 120, 121, 205, 50, 101],
    "cheekR": [346, 347, 348, 349, 350, 425, 280, 330],
    "jaw": [152, 175, 199, 200, 18, 148, 377, 149, 378],
    "nose": [6, 197, 195, 5, 4, 45, 275],
    "cornerL": [61, 76, 57, 43],
    "cornerR": [291, 306, 287, 273],
    "glabella": [9, 168, 8, 193, 417],
    "templeL": [127, 162, 21, 54],
    "templeR": [356, 389, 251, 284],
    "lipTop": [0, 37, 267, 39, 269],
    "lipBottom": [17, 84, 314, 181, 405],
    "lowerLidL": [144, 145, 153, 23, 24, 26],
    "lowerLidR": [373, 374, 380, 253, 254, 256],
}


# Approximate depths only to remove rigid motion from consecutive-frame flow.
# Use a ray at local rest surface depth, not a face model deformation.
def project_static(p, cam0, cam1, K, rest):
    P = rest @ cam0[:3, :3].T + cam0[:3, 3]
    pix = P @ K.T
    # Near-side surface when two sheets project to the same pixel.
    from scipy.spatial import cKDTree

    _, ids = cKDTree(pix[:, :2] / pix[:, 2:]).query(p, k=16)
    depth = P[ids, 2].min(1)
    local = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T * depth[:, None]
    world = (local - cam0[:3, 3]) @ cam0[:3, :3]
    pred = (world @ cam1[:3, :3].T + cam1[:3, 3]) @ K.T
    return pred[:, :2] / pred[:, 2:]


def optical(g0, g1, p, c0, c1, K, rest):
    centers = np.vstack([p[ids] for ids in PATCHES.values()])
    cuts = np.cumsum([0] + [len(ids) for ids in PATCHES.values()]) * 5
    span = np.linalg.norm(p[33] - p[263]) * 0.027
    radius = int(max(6, min(17, span)))
    offsets = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]]) * span
    p0 = (centers[:, None, :] + offsets).reshape(-1, 2).astype("f")
    rigid = project_static(p0, c0, c1, K, rest)
    params = {
        "winSize": (radius * 2 + 1,) * 2,
        "maxLevel": 2,
        "criteria": (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.02),
    }
    p1, ok1, err = cv.calcOpticalFlowPyrLK(g0, g1, p0, None, **params)
    pb, ok2, _ = cv.calcOpticalFlowPyrLK(g1, g0, p1, None, **params)
    good = (
        ok1[:, 0].astype(bool)
        & ok2[:, 0].astype(bool)
        & (np.linalg.norm(pb - p0, axis=1) < 1.0)
        & (err[:, 0] < 18)
        & np.all((p0 > radius) & (p0 < 720 - radius) & (p1 > radius) & (p1 < 720 - radius), 1)
    )
    outs = []
    for a, b in itertools.pairwise(cuts):
        js = np.flatnonzero(good[a:b]) + a
        if len(js) < 5:
            outs.append(np.r_[np.full(6, np.nan), 0.0])
            continue
        v = p1[js] - rigid[js]
        vm = np.median(v, 0)
        mad = np.median(np.linalg.norm(v - vm, axis=1))
        reliability = len(js) / (b - a) / (1.0 + mad / 2.0)
        outs.append(np.r_[np.median(p0[js], 0), np.median(p1[js] - p0[js], 0), vm, reliability])
    return np.array(outs)


def sequence(rgb, points, cam, K, rest, starts):
    previous = None
    rows = []
    for j in range(len(points)):
        im = rgb[j]
        p = points[j]
        eye, eq, iris_xy, glint_xy, iris_conf, glint_conf = [
            np.asarray(v) for v in zip(*(organ(im, p, i) for i in range(2)))
        ]
        lip, lq = organ(im, p, 2)
        gray = cv.cvtColor(im, cv.COLOR_RGB2GRAY)
        if j in starts or previous is None:
            flow = np.full((len(PATCHES), 7), np.nan)
            flow[:, 6] = 0.0
        else:
            flow = optical(previous, gray, points[j - 1], cam[j - 1], cam[j], K, rest)
        previous = gray
        rows.append(
            {
                "eye_xy": eye,
                "eye_conf": eq[:, 3],
                "eye_signal": eq[:, 0],
                "eye_closed": eq[:, 2].astype(bool),
                "iris_xy": iris_xy,
                "glint_xy": glint_xy,
                "iris_conf": iris_conf,
                "glint_conf": glint_conf,
                "lip_xy": lip,
                "lip_conf": lq[3],
                "lip_signal": lq[0],
                "lip_closed": bool(lq[2]),
                "flow": flow,
            }
        )
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out["patch"] = np.array(list(PATCHES))
    out["eye_gap"] = np.median(out["eye_xy"][:, :, 1, 5:-5, 1] - out["eye_xy"][:, :, 0, 5:-5, 1], axis=-1)
    out["lip_gap"] = np.median(out["lip_xy"][:, 1, 8:-8, 1] - out["lip_xy"][:, 0, 8:-8, 1], axis=-1)
    return {k: v.astype("f") if v.dtype.kind == "f" else v for k, v in out.items()}


def calibrated(z, points, cam, K, rest, segments):
    """Motion in image pixels relative to the first frame of each take.
    Calibration estimates rigid parallax only, not the deformation."""
    len(points)

    def coordinates(key):
        return [points[:, i] for i in key]

    eye0, eye1, nose = coordinates([468, 473, 6])
    c = np.stack([eye0, eye1, nose], axis=1)
    rigid = np.empty_like(c)
    eye_open = np.zeros_like(z["eye_gap"])
    lip_fraction = np.zeros_like(z["lip_gap"])
    for a, b in segments:
        for j in range(a, b):
            rigid[j] = project_static(c[a], cam[a], cam[j], K, rest) - c[a]
        eye_open[a:b] = z["eye_gap"][a:b] / np.maximum(1, np.median(z["eye_gap"][a : a + 4], axis=0))
        span = np.linalg.norm(points[a:b, 33] - points[a:b, 263], axis=1)
        lip_fraction[a:b] = z["lip_gap"][a:b] / np.maximum(span, 1)
    z["relative_eye_gap"] = eye_open
    z["relative_lip_gap"] = lip_fraction
    z["rigid_eye_offset"] = rigid[:, :2]
    z["iris_stabilized"] = z["iris_xy"] - rigid[:, :2]
    # Tissue near corners is uncertain under occlusion. Downweight small or
    # strongly foreshortened eyes instead of treating unseen sides as sealed.
    widths = np.linalg.norm(points[:, [33, 362]] - points[:, [133, 263]], axis=2)
    z["eye_span"] = widths
    visibility = np.clip((widths / np.maximum(widths.max(1, keepdims=True), 1) - 0.32) / 0.46, 0, 1)
    visibility *= np.clip((widths - 24.0) / 24.0, 0, 1)
    for key in ["eye_conf", "iris_conf", "glint_conf"]:
        z[key] *= visibility
    # One-sided state estimates and transition flags. No neighboring video
    # frames enter the contour estimates. Do not smooth through the cuts.
    x = np.c_[eye_open, lip_fraction]
    dx = np.zeros_like(x)
    for a, b in segments:
        dx[a + 1 : b] = np.diff(x[a:b], axis=0)
    z["change"] = dx
    z["ambiguous_eye"] = (z["eye_conf"] < 0.4) | ((~z["eye_closed"]) & (z["iris_conf"] < 0.3))
    z["ambiguous_lip"] = z["lip_conf"] < 0.55
    return z


def held_hints(i, valid, f, g, gnm_model, groups):
    # Held-orbit crop windows drift near the silhouettes. Move the search
    # to GLR's periocular regions, which are only search hints.
    glr = g[f"stereo{i}_xy"][valid]
    lm = g["landmark_indices"]
    with np.load(gnm_model) as data:
        masks = dict(zip(data["vertex_group_names"], data["vertex_groups"][:, lm] > 0.5, strict=True))
    with np.load(groups / "eyelid_keepabove.npz") as gate:
        peri = gate["eyelid_keepabove"][lm] > 0.5
    p = f["xy"][valid].copy()
    for side, key in enumerate(["right", "left"]):
        markers = glr[:, masks[key] & peri]
        pupil = glr[:, masks[key] & masks["eyes"]]
        u, l = LIDS[side]
        anchors = np.unique([u, l])
        x0, x1 = markers[:, :, 0].min(1), markers[:, :, 0].max(1)
        xmid = 0.5 * (x0 + x1)
        width = (x1 - x0) * 0.83
        original = p[:, [u[0], u[-1]], 0]
        p[:, anchors, 0] = (p[:, anchors, 0] - original.mean(1, keepdims=True)) * (
            width / (original[:, 1] - original[:, 0]).clip(min=18)
        )[:, None] + xmid[:, None]
        if i == 1:
            p[:, anchors, 1] = markers[:, :, 1].mean(1, keepdims=True)
        else:
            center = pupil.mean(1)
            where = slice(468 + 5 * side, 473 + 5 * side)
            p[:, where, :] += center[:, None, :] - p[:, where.start : where.start + 1, :]
            if i == 4:
                lift = (p[:, u[4], 1] - center[:, 1] + width * 0.09).clip(0, 28)
                p[:, u[1:-1], 1] -= lift[:, None]
    return p


def held_seam(im, p, side):
    # Separate dark-line detector for a known held blink. Does not classify
    # the eye state. Keep the independent aperture detector result intact.
    crop_im, _q, s, off = crop(im, p, side)
    r = cv.GaussianBlur(crop_im[:, :, 0].astype("f"), (7, 5), 1.5)[:, X]
    contrast = np.minimum(np.roll(r, -10, axis=0), np.roll(r, 10, axis=0)) - r
    line = curve(contrast / 55.0 - r / 100.0, np.full(len(X), 48.0), 10.0)
    reliable = np.clip((np.median(at(contrast, line)) - 6.0) / 60.0, 0, 1)
    return np.stack([X, line], 1) * s + off, reliable


def held_plate(root, i, p, intrinsic):
    """Search for thin optical boundaries before any resizing for registration."""
    path = root / f"native{i}.npy"
    if not path.is_file():
        return read_rgb(root / f"matte{i}.npy"), p, intrinsic, None
    rgb = np.load(path, mmap_mode="r", allow_pickle=False)
    if rgb.ndim != 4 or rgb.shape[1:] != (960, 720, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Invalid native portrait frames at {path}")
    sensor = np.asarray(PORTRAIT_FROM_PROXY, dtype="f")
    observed = p * sensor[0, 0] + sensor[:2, 2]
    return rgb, observed, sensor_intrinsics(intrinsic, rgb.shape[1:3]), sensor


def to_registration(z, sensor):
    """Spatial points and distances have different transforms. Keep confidence unchanged."""
    if sensor is None:
        return
    for key in ("eye_xy", "iris_xy", "glint_xy", "lip_xy", "seam_xy"):
        if key in z:
            z[key] = (z[key] - sensor[:2, 2]) / sensor[0, 0]
    for key in ("eye_gap", "lip_gap"):
        z[key] /= sensor[0, 0]


def save_stereo(root, dest, rest, glr, gnm_model, groups, split):
    for i in range(1, 5):
        with np.load(root / f"fit{i}.npz") as fit:
            f = dict(fit)
        valid = np.flatnonzero(f["valid"])
        # Nonconsecutive clips and selected orbit samples. Never compute
        # inter-frame velocity across these jumps.
        if not len(valid):
            raise ValueError(f"Expected valid calibrated rows for hold {i}")
        p = held_hints(i, valid, f, glr, gnm_model, groups)
        if not np.isfinite(p).all():
            raise ValueError(f"Invalid held hints for hold {i}")
        rgb, measured, intrinsic, sensor = held_plate(root, i, p, f["K"])
        if len(f["valid"]) != len(rgb):
            raise ValueError(f"Expected valid calibrated rows for hold {i}")
        z = sequence(rgb[valid], measured, f["W"][valid], intrinsic, rest, set(range(len(valid))))
        z["hints"] = p
        widths = np.linalg.norm(p[:, [33, 362]] - p[:, [133, 263]], axis=2)
        z["eye_span"] = widths
        viz = np.clip((widths / np.maximum(widths.max(1, keepdims=True), 1) - 0.32) / 0.46, 0, 1) * np.clip(
            (widths - 24.0) / 24.0, 0, 1
        )
        for key in ["eye_conf", "iris_conf", "glint_conf"]:
            z[key] *= viz
        if i == 1:
            pairs = [held_seam(rgb[j], measured[t], k) for t, j in enumerate(valid) for k in range(2)]
            z["seam_xy"] = np.array([a for a, b in pairs], dtype="f").reshape(len(valid), 2, len(X), 2)
            z["seam_conf"] = np.array([b for a, b in pairs], dtype="f").reshape(len(valid), 2) * viz
            # For the known held blink report only the contact measurement
            # as reliable. The independent detector can confuse the dark
            # foreshortened lashes for a slit. Keep its output for diagnosis.
            z["eye_conf"] *= z["eye_closed"]
            z["iris_conf"][:] = 0.0
            z["glint_conf"][:] = 0.0
        if i in (2, 3):
            from .wet_rim import measure_open_study

            measure_open_study(z, rgb, valid, glr, i, sensor)
        to_registration(z, sensor)
        del z["flow"], z["patch"]
        z.update(
            check=np.isin(valid, split.stereo_check(valid)),
            index=valid,
            frame=f["f"][valid],
            camera=f["W"][valid],
            K=f["K"],
            yaw=f["yaw"][valid],
        )
        save(dest / f"held{i}.npz", z)


def save(path, data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print("measured", path, len(data["camera"]), flush=True)


def observations(root, gnm_model, groups, scene=None, subject=None, split=None):
    if split is None:
        from ..volumetric.train.data import SplitSpec

        split = SplitSpec()
    check = split.dyn_check()
    segments = split.segments
    with np.load(root / "features.npz") as features:
        points = features["xy"]
    with np.load(root / "aligned.npz") as aligned:
        cam, K = aligned["W"], aligned.get("K")
    if K is None:
        with np.load(scene or root / "scene.npz") as calibrated_scene:
            K = calibrated_scene["K"][0]
    with np.load(subject or root / "subject.npz") as identity:
        rest = identity["v"]
    if (
        points.shape != (len(check), 478, 2)
        or cam.shape != (len(check), 4, 4)
        or K.shape != (3, 3)
        or rest.ndim != 2
        or rest.shape[1] != 3
        or len(rest) < 16
        or not all(np.isfinite(a).all() for a in (points, cam, K, rest))
    ):
        raise ValueError("Invalid or inconsistent frame landmarks, cameras, intrinsics or rest mesh")
    rgb = read_rgb(root / "training.npy", len(check))
    dest = root / "measure"
    dest.mkdir(exist_ok=True)
    out = sequence(rgb, points, cam, K, rest, {a for a, _ in segments})
    calibrated(out, points, cam, K, rest, segments)
    out["check"] = check
    out["take"] = np.concatenate([np.full(b - a, i + 1) for i, (a, b) in enumerate(segments)])
    out["frame"] = np.concatenate([np.arange(b - a) for a, b in segments])
    out["camera"] = cam
    out["K"] = K
    save(dest / "observations.npz", out)
    with np.load(root / "glr729_landmarks.npz") as glr:
        save_stereo(root, dest, rest, glr, gnm_model, groups, split)

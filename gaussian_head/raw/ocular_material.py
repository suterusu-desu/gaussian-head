"""Fit photographed ocular pigment and diffuse tissue response on the live globe support."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from ..volumetric.optics import ScleraNetwork


def smooth(t):
    s = np.clip(t, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def localmean(pts, valid, pigment, confidence, side, k, bandwidth):
    # Spherical nearest neighbor search on the existing supports. The metric
    # includes material-side coordinates so it does not wash across the limbus.
    result = np.zeros_like(pigment)
    average = np.zeros(len(pts))
    for j in range(2):
        to = np.flatnonzero(side == j)
        src = np.flatnonzero(valid & (side == j))
        if len(src) < 12:
            raise ValueError(("too few surface witnesses", j, len(src)))
        tree = cKDTree(pts[src])
        d, near = tree.query(pts[to], k=min(k, len(src)))
        p = src[near]
        base = np.exp(-(d - d.min(1, keepdims=True)) / bandwidth) * confidence[p]
        w = base
        # Robust joint RGB average. Avoid diffusing a stray blue window,
        # a red canthus or unobserved eyelid along the surface.
        for _ in range(3):
            w = w / np.maximum(w.sum(1, keepdims=True), 1.0e-9)
            rgb = (w[:, :, None] * pigment[p]).sum(1)
            w = base / (0.003 + np.mean((pigment[p] - rgb[:, None]) ** 2, axis=-1))
        result[to] = rgb
        average[to] = d[:, 0]
        print(j, "source", len(src), "median RGB", np.median(pigment[src], 0).round(3))
    return result, average


def estimate(d):
    q = d["stats"].astype("d")
    sq = d["squares"].astype("d")
    xy = d["xy"]
    radius = np.linalg.norm(xy, axis=1)
    side = d["side"]
    depth = d["local"][:, 2]
    n = q[:, :, 3] ** 2 / np.maximum(1.0e-10, sq[:, :, 3])
    # Saturate contribution by take. Color witnesses keep their moment
    # ratios, even when the view distribution is unbalanced.
    w = 1.0 / (1.0 + q[:, :, 3] / 12.0)
    a = (w[:, :, None] * q).sum(0)
    mass = a[:, 3]
    valid = n.sum(0)
    obs = a[:, 4:7] / np.maximum(mass[:, None], 1.0e-6)
    noise = np.sqrt(np.maximum(0.0, a[:, 7:10] / np.maximum(mass[:, None], 1.0e-6) - obs * obs).mean(1))
    window = a[:, 2] / np.maximum(0.001, a[:, :3].sum(1))
    share = a[:, 0] / np.maximum(0.001, a[:, :2].sum(1))
    coverage = smooth(mass / 3.3) * smooth(valid / 13.0) * (0.46 + 0.54 * smooth((n > 0.72).sum(0) / 3.0))
    confidence = coverage * smooth((0.265 - noise) / 0.18)
    anchor = (mass > 0.07) & (valid > 4.5) & (noise < 0.205) & (depth > 4.0)
    iris = (
        anchor
        & (share > 0.92)
        & (obs[:, 1] < 0.26)
        & (obs[:, 0] > 0.018)
        & (obs[:, 2] < obs[:, 0] + 0.006)
        & (radius < 1.19)
    )
    sclera = anchor & (share < 0.058) & (obs[:, 1] > 0.48) & (obs[:, 0] < obs[:, 1] + 0.078) & (radius > 0.81)
    angle = xy / np.maximum(0.001, radius[:, None])
    vec = d["local"] / np.maximum(0.01, np.linalg.norm(d["local"], axis=1, keepdims=True))
    # Preserve observed fine detail where several samples agree. Keep
    # estimation separate for each eye and each material class.
    iris_coords = np.c_[xy, radius * 1.51, angle * 0.075]
    black, bd = localmean(iris_coords, iris, obs, 0.04 + confidence, side, 36, 0.106)
    white, wd = localmean(vec, sclera, obs, 0.04 + confidence, side, 33, 0.139)
    brown = iris * confidence * (1.0 - 0.6 * window)
    black += 0.64 * brown[:, None] * (obs - black)
    white += 0.55 * (sclera * confidence)[:, None] * (obs - white)
    # Fit the material boundary implicitly from nearby witnesses. This
    # includes the points caught under a bright reflection in most views.
    reliable = anchor & ((share > 0.88) | (share < 0.065))
    prob, _ = localmean(
        np.c_[xy, radius * 0.85],
        reliable,
        np.repeat(share[:, None], 3, 1),
        0.08 + confidence,
        side,
        48,
        0.077,
    )
    evidence = coverage * smooth((0.33 - noise) / 0.12)
    dark = evidence * share + (1.0 - evidence) * prob[:, 0]
    dark = smooth((dark - 0.038) / 0.924)
    mixed = dark[:, None] * black + (1.0 - dark[:, None]) * white
    # Do not replace any deep/posterior photograph or use an unbounded
    # extrapolation. Most scleral lighting is learned separately from 3D
    # aperture clearance. Dark material uses an independent angular term.
    front = smooth((depth - 3.0) / 4.9)
    support = smooth((0.67 - np.minimum(bd, 2.0 * wd)) / 0.42)
    reliable_tone = confidence * (1.0 - np.minimum(0.85, 2.6 * window))
    weight = (0.48 + 0.47 * dark - 0.23 * reliable_tone) * front * support
    weight += 0.04 * smooth((window - 0.31) / 0.52) * dark * front * support
    print(
        "photometric prior",
        len(share),
        "measured",
        int(iris.sum()),
        int(sclera.sum()),
        "confident",
        int((confidence > 0.45).sum()),
        "mixed",
        int(((dark > 0.06) & (dark < 0.94)).sum()),
    )
    if (
        not np.isfinite(weight).all()
        or not np.isfinite(mixed).all()
        or weight.max() > 1.00001
        or mixed.max() > 1.00001
    ):
        raise ValueError("Invalid material weights or pigment values")
    return np.c_[mixed, weight, dark].astype("f")


def reliability(moments):
    """Ignore specular glints in the confidence of a pale, repeatedly exposed surface."""
    total = moments[:, 0]
    mean = moments[:, 1:].mean(-1) / (total + 0.0001)
    seen = total / (total + 1.2)
    pale = 1.0 / (1.0 + np.exp((0.322 - mean) * 21))
    return (0.46 * (1.0 - seen) + seen * (0.08 + 0.92 * pale))[:, None].astype("f")


@torch.enable_grad()
def fit_irradiance(rows, steps=3200, batch_size=640):
    """Fit a 22-input diffuse prior with inverse-density weighting across views."""
    if not rows or not any(len(t) for t in rows):
        raise ValueError("No non-specular scleral surface rays were supported by the fitted lens")
    raw = torch.cat(rows)
    # Columns: eye label, photo weight, target RGB, composited mass, feature moments.
    if raw.ndim != 2 or raw.shape[1] != 28 or not torch.isfinite(raw).all() or (raw[:, 5] <= 0).any():
        raise ValueError("Expected visible finite 22-coefficient scleral ray records")
    power = raw[:, 5:6]
    z = raw[:, 6:] / power
    y = raw[:, 2:5]
    weight = power[:, 0].sqrt() * raw[:, 1]
    eye = raw[:, 0].long()
    freq = torch.bincount(eye)
    mass = weight / (freq[eye].float() + 45.0) ** 0.48
    mass /= mass.sum()
    # Isolate this fit from the outer training process and its RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(876)
        net = ScleraNetwork()
        opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00033)
        ids = torch.multinomial(mass, steps * batch_size, replacement=True).view(steps, batch_size)
        print("diffuse rays", len(raw), "poses", len(torch.unique(eye)), flush=True)
        for d in ids:
            opt.zero_grad(set_to_none=True)
            u = z[d]
            pred = net(u + torch.randn_like(u) * 0.008)
            error = F.smooth_l1_loss(pred, y[d], beta=0.042)
            error.backward()
            opt.step()
            schedule.step()
    with torch.no_grad():
        mae = (net(z) - y).abs().mean() * 255
        if not torch.isfinite(mae):
            raise ValueError("Non-finite diffuse ocular fit")
        print("diffuse training RGB MAE", round(float(mae), 3), flush=True)
        return {k: v.detach().numpy() for k, v in net.state_dict().items()}

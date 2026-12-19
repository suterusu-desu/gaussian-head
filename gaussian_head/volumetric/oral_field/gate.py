# SPDX-License-Identifier: MIT
"""Pose-continuous calibrated cervical coverage and aperture lighting."""

import numpy as np
import torch
from scipy import ndimage as nd

from .optical import project
from .runtime import arch_cover, signature
from .sources import smooth


def attach(data, base, template):
    """Replace only low-dose rigid sites. Leave native soft geometry intact."""
    data.train_only()
    z = dict(base)
    slots = data.layout["use"]
    active = base["mask"][slots]
    remeshed = template[:, 12] > 0.0
    for item in ("delta", "gain", "light"):
        current = base[item]
        values = np.zeros((len(data.tag), *current.shape[1:]), "f")
        values[active] = current
        values[remeshed] = 0.0
        z[item] = values
    z["mask"] = slots
    z["crown"] = template
    z["cloud"] = signature(data.layout["coord"], data.tag.astype("i"))
    s = data.stats
    z["occlusion"] = smooth((s[:, 1] / (s[:, 0] + 0.18) - 0.015) / 0.40).astype("f")
    z["profile"] = envelope(template, data.tag, data.layout["inc0"])
    # Visibility weights and bounds on existing optical attenuation.
    z["gate"] = np.array([1.0, 1.0, 1.03, 0.89, 0.82, 0.91, 0.68, 0.15, 0.08], "f")
    return z


def envelope(positions, tag, origin):
    """Fit a metric section through the measured high-confidence crown supports."""
    u = np.arange(-32.0, 32.01, 0.5, dtype="f")
    profiles = []
    for side in (9, 10):
        keep = (positions[:, 12] > 0.20) & (tag == side)
        x, y, z = (positions[keep, :3] - origin).T
        sample = []
        for q in u:
            near = abs(x - q) < 0.58
            if near.sum() < 4:
                sample.append([np.nan, np.nan, np.nan, 0.0])
            else:
                sample.append([np.min(y[near]), np.max(y[near]), np.median(z[near]), 1.0])
        section = np.array(sample, "f")
        valid = section[:, 3] > 0.0
        if valid.sum() < 18:
            raise ValueError("Insufficient arch profile")
        for j in range(3):
            section[:, j] = np.interp(u, u[valid], section[valid, j])
        section = nd.gaussian_filter1d(section, [1.22, 1.6][side - 9], axis=0)
        profiles.append(section)
    return np.stack(profiles)


def direct(
    profile,
    config,
    x,
    c,
    t,
    prior,
    m,
    R,
    centre,
    origin,
    arch_c,
    lower_rigid,
    response=None,
    rim=None,
    tissue=None,
    contact=None,
):
    upper = x - origin
    lower = (x - centre) @ R.T + arch_c - origin
    a = (m[13] - origin[1], m[19] - origin[1], m[10] - origin[1], m[21], m[3])
    values = (profile, config, t, prior, upper, lower, c, *a, lower_rigid)
    weights = torch.as_tensor(response) if response is not None else None
    if rim is not None:
        rim = torch.as_tensor(rim)
        tissue = torch.as_tensor(tissue)
    if contact is not None:
        contact = torch.as_tensor(contact)
    return tuple(
        v.numpy() for v in arch_cover(*[torch.as_tensor(a) for a in values], weights, rim, tissue, contact)
    )


def gate_row(
    row, layout, template, mask, prior, profile, config, response=None, rim=None, tissue=None, contact=None
):
    chosen = np.flatnonzero(template[:, 12] > 0.0)
    picks = layout["tag"][chosen] == 10
    correct = template.copy()
    ids = row["index"]
    keep = (ids >= 0) & mask[ids] & (template[ids, 12] == 0.0)
    G = row["G"][keep]
    K, W = row["K"], row["W"]
    center = (G[:, :2] + row["box"] - K[:2, 2]) / np.diag(K)[:2]
    points = G[:, 5, None] * np.column_stack([center, np.ones(len(G), "f")])
    x = ((points - W[:3, 3]) @ W[:3, :3]).astype("f")
    ctr = row["metric"][12:15] - (layout["inc0"] - layout["arch_c"]) @ row["R"]
    alpha, light, scale, shaded = direct(
        profile,
        config,
        x,
        G[:, 7:],
        row["tag"][keep],
        prior[ids[keep]],
        row["metric"],
        row["R"],
        ctr,
        layout["inc0"],
        layout["arch_c"],
        picks,
        response,
        rim,
        tissue,
        contact,
    )
    correct[chosen, 12] *= alpha
    correct[chosen, 13:] *= light[:, None]
    out = render_support(row, layout, correct, chosen)
    multiplier = np.ones(len(out["G"]), "f")
    slots = np.flatnonzero(keep)
    multiplier[slots] = scale
    out["G"][slots, 7:] = shaded
    out["multiplier"] = multiplier
    return out


def pose(template, tag, R, centre, arch_c):
    xyz = template[:, :3].copy()
    cov = template[:, 3:12].copy().reshape(-1, 3, 3)
    lower = tag == 10
    xyz[lower] = (xyz[lower] - arch_c) @ R + centre
    cov[lower] = R.T @ cov[lower] @ R
    return xyz, cov, template[:, 12], template[:, 13:]


def render_support(row, layout, template, index):
    center = row["metric"][12:15] - (layout["inc0"] - layout["arch_c"]) @ row["R"]
    values = pose(template[index], layout["tag"][index], row["R"], center, layout["arch_c"])
    packed = project(*values, row["W"], row["K"], row["box"], row["eps"])
    # Some previously occluded supports were outside the observation's support cull.
    # Re-insert all calibrated positions into the depth ordering.
    select = np.full(len(template) + 1, -1, "i")
    select[row["index"]] = np.arange(len(row["index"]), dtype="i")
    active = select[index]
    ok = active >= 0
    out = dict(row, G=row["G"].copy())
    out["G"][active[ok]] = packed[ok]
    if not ok.all():
        missing = index[~ok]
        out["G"] = np.concatenate([out["G"], packed[~ok]])
        out["tag"] = np.concatenate([row["tag"], layout["tag"][missing]])
        out["index"] = np.concatenate([row["index"], missing.astype("i")])
    return out

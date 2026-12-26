"""Calibrate signed glabella pressure and bilateral frontalis effort in the fitted head."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import map_coordinates

from ..volumetric.controls import VolumetricController
from ..volumetric.hooks import MidPressure, part_fingerprint

# Take number and half-open intervals in the native 24 Hz performance protocol.
# Runtime receives four expression codes, five vertex displacements and one lift.
_COMMANDS = ((2, 139, 154), (4, 189, 197), (4, 128, 139), (2, 178, 185))
_LIFT = (2, 201, 207)
_BROWS = ((-1.0, -1.0), (-1.0, 0.0), (0.0, -1.0), (-1.0, 1.0), (1.0, -1.0))


def _interval(seq, take, first, stop):
    a, b = seq.split.segments[take - 1]
    ids = a + np.arange(first, stop)
    if (
        first < 0
        or stop <= first
        or a + stop > b
        or not np.isin(ids, seq.training(take)).all()
        or seq.check[ids].any()
    ):
        raise ValueError("Pressure donors outside the training split")
    return ids


def _blur(coord, center, width):
    d = (coord[None, :] - np.asarray(center)[:, None]) / width
    z = np.exp(-0.5 * d * d) * (np.abs(d) < 3.5)
    return z / np.maximum(z.sum(1, keepdims=True), 1e-7)


def _pressure(cap, rig, ids):
    """Measure vertical furrows on the calibrated skin in 8-bit luma units."""
    v = rig.V_rest_np
    skin = (
        rig.G["skin_exterior"]
        & (v[:, 2] < -30.0)
        & (np.abs(v[:, 0] - 4) < 67.0)
        & (v[:, 1] < 6.0)
    )
    surface = LinearNDInterpolator(v[skin, :2], v[skin, 2])
    # Use the same half-mm columns and 0.4 mm rows as the source chart.
    vx = np.arange(-46.0, 54.1, 0.5, dtype="f")
    vy = np.arange(-58.0, 1.1, 0.4, dtype="f")
    x = vx[(vx >= -29.0) & (vx <= 37.0)][::2]
    y = vy[(vy >= -55.0) & (vy <= 0.6)]
    centers = x[np.abs(x - 4) <= 12.0]
    dx = _blur(x, centers, 2.4) - _blur(x, centers, 0.69)
    dy = _blur(y, [-14.0, -9.0, -4.0], 1.32)
    # Crop to the nonzero kernel support before projecting.
    cx = np.any(dx != 0, axis=0)
    cy = np.any(dy != 0, axis=0)
    u, t = np.meshgrid(x[cx], y[cy])
    p = np.stack((u, t, surface(u, t)), 2).astype("f")
    if not np.isfinite(p).all():
        raise ValueError("Incomplete forehead surface")
    scores = []
    for i in ids:
        w, k = cap.W[i], cap.K[i]
        uv = (p @ w[:3, :3].T + w[:3, 3]) @ k.T
        uv = uv[:, :, :2] / uv[:, :, 2:]
        frame = cap.sequence.image(i)
        extent = np.array(frame.shape[1::-1]) - 1
        if not np.isfinite(uv).all() or uv.min() <= 1.0 or (uv >= extent).any():
            raise ValueError(f"Glabella out of view in donor {i}")
        row_col = np.moveaxis(uv[:, :, ::-1] - 0.5, -1, 0)
        rgb = np.stack(
            [
                map_coordinates(frame[:, :, j], row_col, output=np.float32, order=1)
                for j in range(3)
            ],
            axis=2,
        )
        lum = rgb @ np.array([0.299, 0.587, 0.114], "f")
        contrast = dy[:, cy] @ lum @ dx[:, cx].T
        scores.append(contrast.max())
    return np.array(scores)


class _Commands(VolumetricController):
    """Use the same semantic driver as playback before packaging the actions archive."""

    def __init__(self, actions):
        self.d = {
            k: v for k, v in actions.items() if k not in ("lift_peak", "pressure_codes")
        }
        self.xr = self.d["xr"]
        self.both = self.xr[:-1] + self.xr[1:]
        self.names = self.d["names"].tolist()
        self.zero = np.zeros(383, "f")
        self.muscles = True


def _transport_region(rig):
    def smooth(x):
        x = x.clamp(0.0, 1.0)
        return x.square() * (3.0 - 2.0 * x)

    x, y, z = rig.V_rest.unbind(1)
    w = (
        smooth((16.0 - (x - 4.0).abs()) / 8.0)
        * smooth((y + 23.0) / 10.0)
        * smooth((5.0 - y) / 8.0)
        * smooth((-z - 63.0) / 10.0)
    )
    for upper, lower in rig.eye_rim_tensors:
        w[upper] = 0.0
        w[lower] = 0.0
    ids = torch.where(w > 0.001)[0]
    if not len(ids):
        raise ValueError("Missing glabella support in fitted head")
    return ids, w[ids, None]


def _measured_pressures(evidence, rig, actions):
    """Match visible furrows to measured brow motion, keeping the two sides distinct."""
    ev = evidence
    lowered = np.minimum(ev.brow[:, 0], ev.brow[:, 1])
    candidates = ev.select("pressure_candidates", lowered + .12 * ev.gap,
                           (abs(ev.turn) < .32) & (lowered < 0) & (ev.gap < .08), 96)
    contrast = _pressure(ev, rig, candidates)
    good = candidates[contrast > 14.]
    ev.receipt["pressure_peak_contrast"] = float(contrast.max())
    # A missing one-sided furrow is not evidence for a bilateral fold. In
    # that case use the GNM hemiface for the unobserved side. Never borrow a
    # smile, pucker or raised brow to force a high-frequency response.
    columns = []
    for j, (left, right) in enumerate(_BROWS[:4]):
        target = np.array([left, right])
        signed = np.where(target < 0, -.032, .055 * target)
        err = np.linalg.norm(ev.brow[good] - signed, axis=1)
        active = np.where(target < 0, ev.brow[good] < -.009,
                          np.where(target > 0, ev.brow[good] > .015, abs(ev.brow[good]) < .013))
        valid = np.flatnonzero(active.all(1))
        rows = good[valid[np.argsort(err[valid])[:6]]]
        if len(rows) >= 2:
            ev.record(f"pressure_{j}", rows)
            columns.append(ev.e[rows, :200].mean(0))
        elif j == 0:
            ev.receipt["pressure_0"] = "GNM and measured brow descent, no resolved bilateral crease"
            columns.append(actions["down"][:200])
        else:
            ev.receipt[f"pressure_{j}"] = "GNM hemifaces of the calibrated signed brow"
            columns.append(np.concatenate([
                (columns[0] if value < 0 else actions["up"] if value > 0 else np.zeros(200))[i*100:i*100+100]
                for i, value in enumerate(target)
            ]))
    e = np.zeros((5, 383), "f")
    e[:4, :200] = np.stack(columns)
    e[4, :200] = ev.mean("lift")[:200]
    return SimpleNamespace(e=e, g=np.zeros((5, 2), "f")), [[j] for j in range(4)], [4]


@torch.no_grad()
def pressure_controls(ctx, cap, actions, net, *, evidence=None):
    """Return calibrated action additions, leaving the model and incoming driver unchanged.

    All measured poses and images are from explicitly selected training windows.
    The mid-face chart is fingerprinted so another checkpoint cannot reuse
    this actor's pressure codes.
    """
    A = net.A
    r = A.r
    if A.x.device.type != "cpu":
        raise ValueError("Calibrate pressure on a CPU model")
    if cap.e.shape[1] != 383 or cap.g.shape != (len(cap.e), 2):
        raise ValueError(
            "Expected fitted 383-channel expressions and two gaze components"
        )
    if getattr(r, "ctx", ctx).rest_mesh != ctx.rest_mesh:
        raise ValueError("Pressure calibration needs the actor's own fitted skin")
    part = net.parts[2]
    driver = _Commands(actions)
    if evidence is not None:
        cap, groups, lift = _measured_pressures(evidence, r, actions)
    else:
        rows = [_interval(cap.sequence, *window) for window in _COMMANDS]
        lift = _interval(cap.sequence, *_LIFT)
        scores = _pressure(cap, r, np.concatenate(rows))
        # Reprojection changes slightly with each subject fit. Retain only measured
        # furrows exceeding the native contrast floor in that exact command interval.
        groups = []
        for ids, contrast in zip(
            rows,
            np.split(scores, np.cumsum([len(group) for group in rows])[:-1]),
            strict=True,
        ):
            donors = ids[contrast > 14.0]
            if not len(donors):
                raise ValueError(
                    f"No glabella contrast above 14 in training window {ids[0]}..{ids[-1]}"
                )
            groups.append(donors)
    peak = np.mean(cap.e[lift, :200], 0).clip(-3.5, 3.5).astype("f")

    def pose(i):
        return torch.as_tensor(cap.e[i], dtype=A.x.dtype), torch.as_tensor(
            cap.g[i], dtype=A.x.dtype
        )

    def encode(i):
        e, g = pose(i)
        return part.mapper(net.codes(A.geometry(e, g), e)[2])[0]

    codes = torch.stack(
        [torch.stack([encode(i) for i in ids]).mean(0) for ids in groups]
    )
    brow = A.x.new_zeros(2)
    vertices, weight = _transport_region(r)

    def corrected(e, g):
        net.tissue.effort = e[383:583] if len(e) >= 583 else e[:200]
        return net.correct(A.geometry(e[:383], g), e[:383])[0][vertices]

    # Use the signed chart during the manual comparison, exactly as in playback.
    handle = part.register_forward_hook(MidPressure(net, codes, brow))
    sentinel = object()
    old = getattr(net.tissue, "effort", sentinel)
    try:
        reference = [
            torch.stack([corrected(*pose(i)) for i in ids]).mean(0) for ids in groups
        ]
        steps = []
        for (left, right), donor, gain in zip(
            _BROWS, (0, 1, 2, 3, 2), (0.5, 1.0, 0.8, 1.0, 0.5), strict=True
        ):
            brow.copy_(brow.new_tensor([left, right]))
            e, g = driver(brow_l=left, brow_r=right)
            v = corrected(torch.from_numpy(e), torch.from_numpy(g))
            d = weight * (reference[donor] - v)
            steps.append(
                gain * (d / (1.0 + d.square().sum(-1, keepdim=True) / 2.25**2).sqrt())
            )
    finally:
        handle.remove()
        if old is sentinel:
            if hasattr(net.tissue, "effort"):
                del net.tissue.effort
        else:
            net.tissue.effort = old
    shift = torch.stack(steps)
    if not np.isfinite(peak).all() or not shift.isfinite().all():
        raise ValueError("Nonfinite signed pressure calibration")
    return {
        "pressure_hash": np.asarray(part_fingerprint(part)),
        "pressure_codes": codes.numpy(),
        "pressure_vertices": vertices.numpy(),
        "pressure_step": shift.numpy(),
        "lift_peak": peak,
    }

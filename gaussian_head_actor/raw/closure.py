"""Calibrate the closed-eye hold against visible lid contact before binding Gaussians.

The v4 landmark correspondences are distributed across the lid tissue. Even a
good fit to those points need not be a closed eye. Fit the physical margins
left after skinning and corneal clearance. Use the photographed seam from
admitted cameras and keep all other GNM control groups, including gaze, fixed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from ..volumetric.base_rig import OfficialGNMRig
from ..volumetric.context import AssetContext, file_sha256
from .aperture import moving_margin
from .eyelids_fit import solved
from .parent_pose import motion_sources, predicted_poses


def _tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def _robust(x, scale):
    return ((x / scale).square() + 1).sqrt() - 1


def measurements(views):
    """Independent contact curves and calibrated cameras of the admitted rows."""
    check = views["check"]
    if check.dtype != np.bool_ or check.ndim != 1:
        raise ValueError("Expected boolean split for the held blink")
    use = ~check
    confidence = views["seam_conf"][use]
    if confidence.shape != (int(use.sum()), 2) or np.min((confidence > 0.4).sum(0)) < 5:
        raise ValueError("Expected supported closed lid curves on both sides")
    lines = _tensor(views["seam_xy"][use])
    camera = _tensor(views["K"] @ views["camera"][use, :3, :])
    if (lines.ndim != 4 or lines.shape[:2] != confidence.shape or lines.shape[2] < 3
            or lines.shape[-1] != 2 or camera.shape != (len(lines), 3, 4)
            or not np.isfinite(confidence).all() or not torch.isfinite(lines).all()
            or not torch.isfinite(camera).all() or not torch.all(lines[..., 0].diff(dim=-1) > 0)):
        raise ValueError("Invalid lid curves or cameras")
    spans = lines[:, :, -1, 0] - lines[:, :, 0, 0]
    weight = _tensor(confidence) * (spans / spans.amax(0)).square()
    step = (spans / (lines.shape[-2] - 1)).clamp_min(0.4)
    return camera, lines, step, weight


def _distance(points, camera, line, step, weight, offset):
    p = points @ camera[:, :, :3].transpose(1, 2) + camera[:, None, :, 3]
    uv = p[:, :, :2] / p[:, :, 2:]
    d = (uv[:, :, 0, None] - line[:, None, :, 0]) / step[:, None, None]
    kernel = torch.softmax(-d.square() * (0.5 / 0.73**2), -1)
    measured = (kernel * line[:, None, :, 1]).sum(2)
    # Outside the observed x extent of a foreshortened eye the measurement
    # no longer constrains the margin. Do not encourage vertices to escape.
    excess = (d.abs().amin(-1).detach() - 0.7).relu()
    w = weight[:, None] * torch.exp(-0.5 * (excess / 1.2).square())
    dy = uv[:, :, 1] - measured
    return (_robust(dy + offset, 1.35) * w).sum() / w.sum().clamp_min(1.0)


def _gap(upper, lower):
    # The two ordered polylines have different sample counts. Compare them
    # at shared anatomical x, away from the canthi. All lengths here are mm.
    left = torch.maximum(upper[:, 0].min(), lower[:, 0].min())
    right = torch.minimum(upper[:, 0].max(), lower[:, 0].max())
    axis = (left + (right - left) * torch.linspace(0.15, 0.85, 21, device=upper.device, dtype=upper.dtype)).detach()

    def sample(points):
        delta = points[:, 0, None] - axis
        weights = torch.softmax(-0.5 * (delta / 0.65).square(), dim=0)
        return (points[:, 1, None] * weights).sum(0)

    return sample(lower) - sample(upper)


def closed_margin(rig, views, e, g):
    """Refine a GNM Prediction expression inside the deployed coefficient limits."""
    camera, lines, step, weight = measurements(views)
    start, gaze = _tensor(e), _tensor(g)
    anchor = rig.forward(start, gaze)[0].detach()
    _, _, z = anchor.T
    groups = rig.G
    skin = torch.as_tensor(groups["skin_exterior"])
    moving = torch.as_tensor(groups["eyelid_keepabove"] | groups["eye_sockets"])
    brow = torch.as_tensor(groups["left_brow_region"] | groups["middle_brow_region"] | groups["right_brow_region"])
    keep = skin & ~moving & (z < -35)
    lids = [[torch.as_tensor(ids[2:-2], dtype=torch.long) for ids in pair] for pair in rig.eye_rims]
    if len(lids) != 2 or not keep.any() or not brow.any() or any(len(i) < 5 for pair in lids for i in pair):
        raise ValueError("Missing eyelid margins, brow or attached tissue")

    def objective(q):
        p = _tensor(q).requires_grad_(True)
        v = rig.forward(torch.cat([p, start[200:]]), gaze)[0]
        diff = v - anchor
        loss = 0.28 * (p - start[:200]).square().mean()
        loss = loss + 0.4 * diff[keep].square().mean() + 0.9 * diff[brow].square().mean()
        for side, pair in enumerate(lids):
            upper, lower = [v[i] for i in pair]
            # The dark line includes the upper lash root. Keep a small gap
            # between carrier centres, inside their optical footprints.
            for points, offset in ((upper, 0.65), (lower, -0.35)):
                loss = loss + 0.25 * _distance(
                    points, camera, lines[:, side], step[:, side], weight[:, side], offset
                )
            loss = loss + 0.5 * _robust(_gap(upper, lower) - 0.14, 0.32).mean()
        loss.backward()
        return float(loss.detach()), p.grad.detach().numpy().astype(float)

    trial = minimize(
        objective,
        np.asarray(e[:200], float),
        jac=True,
        bounds=[(-3.5, 3.5)] * 200,
        method="L-BFGS-B",
        options={"maxiter": 170, "maxls": 26, "ftol": 1e-8, "gtol": 1e-5, "maxcor": 20},
    )
    candidate = e.copy()
    candidate[:200] = solved(trial).numpy()
    return candidate


def run(actor: Path, capture: Path):
    ctx = AssetContext.from_json(actor)
    rig = OfficialGNMRig(ctx, device="cpu")
    source = capture / "tracks/stereo1.npz"
    obs = capture / "measure/held1.npz"
    target = capture / "tracks/closure.npz"
    if target.exists():
        raise FileExistsError(target)
    with np.load(source) as prediction, np.load(obs) as views:
        e, g = prediction["e"], prediction["g"]
        if e.shape != (1, 383) or g.shape != (1, 2) or not np.isfinite(e).all() or not np.isfinite(g).all():
            raise ValueError("Invalid predicted held blink")
        corrected = closed_margin(rig, views, e[0], g[0])
        print("Measured contact in", (~views["check"]).sum(), "training views", flush=True)
    performance, _ = predicted_poses(capture)
    with np.load(capture / "measure/observations.npz") as views, np.load(capture / "glr729_landmarks.npz") as glr:
        rows, moving = moving_margin(rig, performance[:, :383], views, glr)
        print("Measured aperture in", len(rows), "moving rows", flush=True)
    temporary = target.with_suffix(".next.npz")
    np.savez(
        temporary, upper=corrected[:200], source=file_sha256(source), observation=file_sha256(obs),
        frames=rows, moving=moving, motion_sources=motion_sources(capture),
    )
    temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.actor, args.capture)

"""Stage 5: Split-deconfounded temporal inverse rig registration in capture coordinates (mm).

Jointly optimizes GNM v4 expression coefficients, gaze angles, and pinhole camera twists
against 729-point landmarks, iris centers, eyelid arcs, sticky lip loops, and bidirectional
optical flow while strictly zeroing rendered-vs-source photometric residuals on held-out blocks.
"""

from __future__ import annotations

from gaussian_head_actor.limits import FACE_LIMIT
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...raw.prediction import landmark_offsets, resting_frames
from ..base_rig import OfficialGNMRig, rodrigues, upper_basis
from ..context import AssetContext
from ..raster import T as _to_tensor
from .data import CaptureSequence, read_flow_grids, read_motion


def _rho(x: torch.Tensor, t: float = 1.0) -> torch.Tensor:
    return torch.sqrt(x.square() + t * t) - t


def _sample_flow(flow: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    y = F.grid_sample(
        flow.permute(0, 3, 1, 2),
        ((uv - 2.0) / 358.0 - 1.0).unsqueeze(2),
        mode="bilinear",
        align_corners=True,
    )
    return y.squeeze(-1).transpose(1, 2)


def sensor_support(seq, xy, border=0):
    """Exclude padding in a portrait's 720px tracking proxy, including flow."""
    left = xy.new_full((len(xy), 1), float(border))
    for group in seq.portraits:
        left[seq.kind == group] += 90
    x, y = xy.unbind(-1)
    return (x > left) & (x < 720 - left) & (y > border) & (y < 720 - border)


def register_temporal_tracks(
    ctx: AssetContext,
    seq: CaptureSequence,
    init_driver_npz: str | Path,
    flow_npy: str | Path,
    timing_npy: str | Path,
    seed_e: np.ndarray,
    seed_g: np.ndarray,
    out_dir: str | Path,
    *,
    steps: int = 280,
    photo_weight: float = 0.74,
    reg_weight: float = 0.13,
    center_weight: float = 0.0,
    margin_rows: np.ndarray | None = None,
    device: str = "cuda",
    seed: int = 551,
) -> Path:
    """Solve temporal GNM v4 poses and cameras on a multi-take + held-view capture sequence."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    T = lambda a: _to_tensor(a, device=dev)

    r = OfficialGNMRig(ctx, device=dev)
    r.B_exp = upper_basis(r, ctx.resolve_subject())
    B = r.B_exp.reshape(383, -1, 3)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prev = np.load(init_driver_npz)
    se, sg = seed_e.copy(), seed_g.copy()
    N = len(se)
    p = seq.pts
    G = r.G

    stable = np.flatnonzero((r.V_rest_np[:, 2] < -30) & (r.V_rest_np[:, 1] < -26) & G["skin_exterior"])
    candidates = np.concatenate([p, stable[::4]])
    eyes = np.stack([t[np.rint(np.linspace(3, len(t) - 4, 14)).astype(int)] for pair in r.eye_rims for t in pair])
    lips = np.stack(
        [
            r.sticky_up.cpu().numpy().reshape(5, 19)[2, 1:-1],
            r.sticky_lo.cpu().numpy().reshape(5, 19)[2, ::-1][1:-1],
        ]
    )
    idx = np.r_[candidates, eyes.reshape(-1), lips.reshape(-1)]
    A_cnt = len(candidates)
    B0 = B[:, idx].reshape(383, -1).contiguous()
    V = r.V_rest[idx]

    # The detector and the mesh place a landmark differently, which must not bend the face.
    fitted, cuts = np.asarray(seq.raw["e"]), [(k, a, b) for k, (a, b) in enumerate(seq.split.segments)]
    points = r.V_rest_np[p] + np.einsum("nk,kva->nva", fitted, B[:, p].cpu().numpy())
    n = len(fitted)
    offsets = landmark_offsets(points, seq.wpi[:n], seq.kpi[:n], seq.xy[:n], seq.sigma[:n],
                               resting_frames(fitted, B.cpu().numpy()), cuts)
    takes = np.full(N, len(cuts))
    for k, a, b in cuts:
        takes[a:b] = k
    landmark_rest = T(offsets[takes])

    g0 = sg.copy()
    m = seq.observed
    clean = lambda x: T(np.nan_to_num(x))
    cpx = T(seq.kpi[:, 0, 0] / (seq.wpi[:, 2, 3] - 90.0))

    seen = np.nan_to_num(m["iris_conf"]) * np.isfinite(m["iris_xy"][:, :, 0]) * (~m["eye_closed"])
    for start, stop in seq.ranges:
        ii = np.arange(start, stop)
        v = np.flatnonzero((seen[ii] > 0.4).any(1)) + start
        if len(v) > 0:
            for j in range(2):
                g0[ii, j] = np.interp(ii, v, g0[v, j])
        else:
            g0[ii] = 0.0

    W0 = T(seq.wpi)
    K = T(seq.kpi)
    initialW = T(prev["W"])
    unit_t = T([[1.0, 1.0, 7.0]])

    def camera(params: torch.Tensor) -> torch.Tensor:
        T3 = rodrigues(params[:, :3] * 0.01)
        Q = W0[:, :3, :3] @ T3
        dt = params[:, 3:] * unit_t
        return torch.cat([Q, W0[:, :3, 3:] + dt[:, :, None]], dim=2)

    def proj(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        t = X @ W[:, :3, :3].transpose(1, 2) + W[:, :3, 3].unsqueeze(1)
        u = t @ K.transpose(1, 2)
        return u[:, :, :2] / u[:, :, 2:]

    def eval_points(E: torch.Tensor) -> torch.Tensor:
        return V[None] + (E @ B0).reshape(N, -1, 3)

    centers = r.J_rest[[3, 2]]
    axis = r.V_rest[[17689, 17303]] - centers

    def cornea(g: torch.Tensor) -> torch.Tensor:
        return centers[None] + axis[None] @ rodrigues(torch.stack((g[:, 1], -g[:, 0], g[:, 1] * 0), dim=1) * (torch.pi / 180.0)).transpose(1, 2)

    sg0 = T(g0).clamp(-42.97, 42.97)
    seed_t = T(se)
    fs = clean(seq.xy)
    scale = T([FACE_LIMIT] * 350 + [12.0] * 32 + [3.5])
    base_e = T(prev["e"]).clamp(-scale, scale)
    init_uv = proj(eval_points(base_e), initialW)

    # Each entry is a rendered-to-source residual for one camera, including held views.
    # Unlike timing flow there can be no missing final entry.
    flow = T(read_flow_grids(Path(flow_npy), N).astype("f"))
    pairs = _sample_flow(flow, init_uv[:, :A_cnt])
    del flow
    support = T((G["skin_exterior"] | G["ears"])[candidates].astype("f"))
    valid = sensor_support(seq, init_uv[:, :A_cnt], border=10)
    track = init_uv[:, :A_cnt] + pairs[:, :, :2]
    err = pairs[:, :, :2].norm(dim=-1)
    quality = pairs[:, :, 2].square() * valid * support[None] / (1.0 + (err / 18.0) ** 2)
    # Split-deconfounded guard: zero rendered-vs-source residual on held-out intervals
    quality[torch.as_tensor(seq.check, device=dev)] = 0.0

    dyn_n = seq.dyn_size
    valid_links = T(np.ones((dyn_n - 1,), dtype="f"))
    for _, end in seq.split.segments[:-1]:
        valid_links[end - 1] = 0.0

    timing = T(read_motion(Path(timing_npy), dyn_n).astype("f"))
    optical = _sample_flow(timing, fs[: dyn_n - 1])
    del timing
    motion = optical[:, :, :2]
    link = optical[:, :, 2].square() * valid_links[:, None] * support[None, : len(p)]

    lw = np.full(len(p), 0.5, dtype="f")
    for grp, coef in [
        ("eyelid_keepabove", 1.45), ("upper_lip", 2.0), ("lower_lip", 2.0),
        ("left_brow_region", 1.35), ("right_brow_region", 1.35), ("middle_brow_region", 1.35),
        ("eyes", 0.0), ("ears", 0.14), ("teeth", 0.24), ("tongue", 0.17),
    ]:
        if grp in G:
            lw[G[grp][p]] = coef
    wglr = T(lw).unsqueeze(0) * (2.8 / clean(seq.sigma).clamp(1.4, 14.0)).clamp(0.15, 2.0)
    wglr *= sensor_support(seq, fs).float()

    expected = clean(m["iris_xy"])
    good_iris = T(seen)
    xy = clean(m["eye_xy"]).reshape(N, 4, 19, 2)
    wc = clean(m["eye_conf"])
    closed = clean(m["eye_closed"])
    if len(seq.ranges) > 5 and "seam_xy" in seq.meas[1]:
        a, b = seq.ranges[5]
        seam = clean(seq.meas[1]["seam_xy"])
        xy[a:b] = seam[:, [0, 0, 1, 1]]
        wc[a:b] = clean(seq.meas[1]["seam_conf"])
        closed[a:b] = 1.0

    yaw = T(np.abs(seq.wpi[:, 0, 2]))
    confidence = (1.0 - yaw**1.7).clamp_min(0.20)
    arc_w = wc.repeat_interleave(2, dim=1)[:, :, None] * confidence[:, None, None]
    calibrated = margin_rows is not None and len(margin_rows) > 0
    if calibrated:
        # A photographed slit is not a binary seal. Its signed width and
        # position were solved in 3D before binding. Do not also impose
        # the generic closed-eye clearance in pixel space on those rows.
        rows = torch.as_tensor(margin_rows, device=dev, dtype=torch.long)
        margin = slice(A_cnt, A_cnt + eyes.size)
        reference_lids = eval_points(seed_t)[rows, margin].detach()
        arc_w[rows] = 0
    lip_xy = clean(m["lip_xy"])
    lip_w = clean(m["lip_conf"])[:, None, None] * confidence[:, None, None]
    lip_closed = clean(m["lip_closed"])

    def arc(aligned, detector):
        px = aligned[:, :, :, 0].detach()
        dx = px[:, :, :, None] - detector[:, :, None, :, 0]
        spacing = (detector[:, :, -1, 0] - detector[:, :, 0, 0]).abs() / (detector.shape[2] - 1)
        sig = spacing.clamp_min(1.7)[:, :, None, None] * 0.78
        w = F.softmax(-0.5 * (dx / sig).square(), -1)
        obs = (w * detector[:, :, None, :, 1]).sum(-1)
        vis = dx.abs().amin(-1) < 2 * spacing[:, :, None]
        return (aligned[:, :, :, 1] - obs) / cpx[:, None, None], vis

    eye_bias = T([-0.35, 0.45, -0.35, 0.45])[None, :, None] - closed.repeat_interleave(2, dim=1)[:, :, None] * 1.30
    lip_bias = T([-0.55, 0.55])[None, :, None]

    de = torch.zeros_like(seed_t, requires_grad=True)
    dg = torch.zeros_like(sg0, requires_grad=True)
    twist = torch.zeros((N, 6), device=dev, requires_grad=True)
    spread = T([1.0] * 350 + [3.0] * 32 + [0.15])
    opt = torch.optim.Adam([{"params": de, "lr": 0.065}, {"params": dg, "lr": 0.42}, {"params": twist, "lr": 0.09}], fused=(dev.type == "cuda"))
    time_reg = valid_links[1:] * valid_links[:-1]

    def objective():
        E = (seed_t + de * spread).clamp(-scale, scale)
        g = (sg0 + dg).clamp(-42.97, 42.97)
        W = camera(twist)
        V3 = eval_points(E)
        pix = proj(V3, W)
        iris = proj(cornea(g), W)
        lid = pix[:, A_cnt : A_cnt + eyes.size].reshape(N, 4, -1, 2)
        lip = pix[:, A_cnt + eyes.size :].reshape(N, 2, -1, 2)
        d = (proj(V3[:, : len(p)] + landmark_rest, W) - fs) / cpx[:, None, None]
        tmpl = (pix[:, :A_cnt] - track) / cpx[:, None, None]
        photo = (_rho(tmpl, 0.6) * quality[:, :, None]).sum() / quality.sum().clamp_min(1.0)
        lm = (_rho(d, 0.6) * wglr[:, :, None]).sum() / wglr.sum()
        iris_error = (_rho((iris - expected) / cpx[:, None, None], 0.6) * good_iris[:, :, None]).sum() / good_iris.sum()
        yd, vl = arc(lid, xy)
        lid_error = (_rho(yd - eye_bias, 0.42) * arc_w * vl).mean()
        eyegap = yd[:, 1::2] - yd[:, 0::2]
        lid_contact = (_rho(eyegap - 0.85, 0.35) * closed[:, :, None] * arc_w[:, 0::2]).mean()
        if calibrated:
            # The other registration terms average over the full sequence.
            residual = V3[rows, margin] - reference_lids
            lid_contact = lid_contact + (3.0 * len(margin_rows) / N) * _rho(residual, 0.22).mean()
        yd, vl = arc(lip, lip_xy)
        lip_error = (_rho(yd - lip_bias, 0.65) * lip_w * vl).mean()
        open_interior = yd[:, 1] - yd[:, 0]
        seal = (_rho(open_interior - 1.05, 0.6) * lip_closed[:, None] * lip_w[:, 0]).mean()
        vel = pix[1:dyn_n, : len(p)] - pix[: dyn_n - 1, : len(p)]
        flow_error = (_rho((vel - motion) / cpx[: dyn_n - 1, None, None], 0.35) * link[:, :, None]).sum() / link.sum()
        ep = E[:dyn_n]

        def acc(xv):
            return (_rho(xv[2:] + xv[:-2] - 2 * xv[1:-1], 0.09) * time_reg[:, None]).mean()

        prior = reg_weight * de.square().mean() + 0.017 * (dg / 4.0).square().mean() + 0.005 * twist.square().mean()
        if center_weight:
            prior = prior + center_weight * E[:, :350].square().mean()
        prior = prior + 0.10 * acc(twist[:dyn_n]) + 0.37 * acc(ep / spread) + 0.06 * acc(g[:dyn_n] / 4.0)
        held = prior.new_zeros(())
        for a, b in seq.ranges[5:8]:
            hh = E[a:b] / spread
            held = held + 1.1 * (hh - hh.mean(0)).square().mean()
        loss = (
            lm + photo_weight * photo + 0.94 * iris_error + 0.85 * lid_error
            + 0.67 * lid_contact + 0.51 * lip_error + 0.32 * seal + 0.66 * flow_error + prior + held
        )
        return loss, (E, g, W, iris, lid, lip)

    details = None
    for step in range(steps + 1):
        scale0 = 0.02 + 0.98 * (1.0 + np.cos(step * np.pi / steps)) * 0.5
        for group, rate in zip(opt.param_groups, [0.062, 0.4, 0.09]):
            group["lr"] = scale0 * rate
        opt.zero_grad(set_to_none=True)
        loss, details = objective()
        if step == steps:
            break
        loss.backward()
        opt.step()

    assert details is not None
    with torch.no_grad():
        e, g, W, eye, lid, lip = details
        w_out = W0.clone()
        w_out[:, :3] = W
        assert all(t.isfinite().all() for t in details)
        out_file = out / "tracks.npz"
        np.savez(
            out_file,
            e=e.detach().cpu().numpy(),
            g=g.detach().cpu().numpy(),
            W=w_out.detach().cpu().numpy(),
            K=K.detach().cpu().numpy(),
            eye=eye.detach().cpu().numpy(),
            lid=lid.detach().cpu().numpy(),
            lip=lip.detach().cpu().numpy(),
        )
    return out_file
